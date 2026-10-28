#!/usr/bin/env python
"""CAMELYON16/17 slide-level evaluation of every materialised WSI representation vs Full (CPU only).

Registry: wsi_eval_camelyon_conch15_titan / <variant> / seed_42 (configs/experiments/registry.toml). Variants:
  c16_metastasis     C16 tumour vs normal, official split (train 270 -> test 129). One fit (lbfgs is deterministic).
  c17_slide          C17 500 labelled slides, patient-grouped stratified 5-fold CV x seeds 42..46 (repeated CV):
                     binary negative vs any metastasis (AUROC) and 4-class negative/itc/micro/macro (macro-AUROC OvR).
  c16_to_c17_binary  train on all 399 C16 slides, test on the 500 labelled C17 slides (site shift).
Lesion-size strata: every binary task is also scored per stratum (positives of one lesion class vs all negatives) on the
SAME out-of-fold scores.

Head: Patho-Bench linear probe, LogisticRegression(C=0.5, class_weight="balanced", max_iter=10000), raw embeddings
(docs/wsi_baselines.md "Linear probe"). Delta = arm - Full with a patient-clustered percentile bootstrap (2000, seed 42),
shared draw for all probe seeds (repeated_cv_bootstrap.paired_delta_repeated_cv_patient_clustered); non-inferiority
pass iff the lower 95% bound > -0.02 (sensitivity -0.01), docs/paper_plan.md.

Arms = every complete representation dir under caches/wsi_eaf/<key>/ (titan = Full reference; src01_keep15 = EAF final;
bl__* = wsi_baselines_v1 arms). An arm is evaluated only if it covers >= --min-coverage of the task's slides; the
comparison with Full is then paired on the intersection.

  python scripts/evaluation/evaluate_camelyon.py --variant-id c16_metastasis
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.wsi_pipeline import camelyon as cam  # noqa: E402

EXPERIMENT = "wsi_eval_camelyon_conch15_titan"
SEEDS = (42, 43, 44, 45, 46)
FULL = "titan"
ARM_LABEL = {"titan": "Full (CONCH v1.5 + TITAN)", "src01_keep15": "EAF final (Tile-EAF src02_keep15 + WSI-EAF src01_keep15)",
             "bl__random_k__r1.00_s0__tile__titan": "Tile-EAF only (EF: Tile-EAF + Full TITAN)"}


def probe():
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=0.5, class_weight="balanced", max_iter=10000)


def load_arm(cache_dir: Path, slide_ids) -> dict[str, np.ndarray]:
    from src.wsi_pipeline.pathobench_panel import load_slide_embedding

    out = {}
    for s in slide_ids:
        e = load_slide_embedding(cache_dir, s)
        if e is not None and np.isfinite(e).all():
            out[s] = e
    return out


def discover_arms(root: Path, key: str) -> list[str]:
    d = root / "caches/wsi_eaf" / key
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.iterdir() if p.is_dir() and not p.name.endswith("__selection") and any(p.glob("*.npyd")))


def fit_predict(Xtr, ytr, Xte, multiclass=False):
    m = probe().fit(Xtr, ytr)
    p = m.predict_proba(Xte)
    return p if multiclass else p[:, list(m.classes_).index(1)]


def oof_scores(X, y, folds_by_seed, multiclass=False, n_classes=None):
    """(S, n) binary positive-class scores or (S, n, C) class probabilities, out of fold."""
    S = len(folds_by_seed)
    out = np.zeros((S, len(y), n_classes)) if multiclass else np.zeros((S, len(y)))
    for s, folds in enumerate(folds_by_seed):
        for k in np.unique(folds):
            te, tr = folds == k, folds != k
            p = fit_predict(X[tr], y[tr], X[te], multiclass)
            if multiclass:
                full = np.zeros((te.sum(), n_classes))
                classes = np.unique(y[tr])
                full[:, classes] = p
                out[s, te] = full
            else:
                out[s, te] = p
    return out


def delta_rows(task, arm, y, patients, sa, sb, strata=None, margin=0.02):
    from src.wsi_pipeline.repeated_cv_bootstrap import paired_delta_repeated_cv_patient_clustered

    rows = []
    groups = [("all", np.ones(len(y), bool))]
    for name, mask in (strata or {}).items():
        groups.append((name, mask))
    for gname, m in groups:
        if len(np.unique(y[m])) < 2:
            continue
        res = paired_delta_repeated_cv_patient_clustered(y[m], np.asarray(patients)[m], sa[:, m], sb[:, m])
        for metric, r in res.items():
            rows.append({"task": task, "stratum": gname, "arm": arm, "metric": metric, "n_slides": int(m.sum()),
                         "n_pos": int(y[m].sum()), "n_patients": len(set(np.asarray(patients)[m])), "n_seeds": r.n_seeds,
                         "value_full": r.mean_a, "value_arm": r.mean_b, "delta": r.delta_mean, "ci_low": r.ci_low,
                         "ci_high": r.ci_high, "sd_delta_seeds": r.sd_delta_across_seeds, "n_boot_valid": r.n_valid,
                         "ni_0.02": cam.non_inferiority(r.ci_low, 0.02), "ni_0.01": cam.non_inferiority(r.ci_low, 0.01)})
    return rows


def strata_masks(lesion: np.ndarray) -> dict[str, np.ndarray]:
    neg = lesion == "negative"
    return {f"{c}_vs_negative": neg | (lesion == c) for c in ("macro", "micro", "itc") if (lesion == c).any()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant-id", required=True, choices=("c16_metastasis", "c17_slide", "c16_to_c17_binary"))
    ap.add_argument("--experiment-id", default=EXPERIMENT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    ap.add_argument("--arms", nargs="*", default=None, help="default: all complete arms present for the key(s)")
    ap.add_argument("--min-coverage", type=float, default=0.98)
    ap.add_argument("--out-dir", type=Path, default=None, help="debug only; default = canonical registry result dir")
    a = ap.parse_args(argv)
    if a.out_dir is None:
        from src.wsi_pipeline.experiment_registry import prepare_experiment_run

        run = prepare_experiment_run(a, family="wsi_eaf", stage="evaluation")
        out = run.result_dir
    else:
        out = a.out_dir
        out.mkdir(parents=True, exist_ok=True)
    root = a.data_root
    man = root / "manifests"
    t0 = time.time()

    if a.variant_id == "c16_metastasis":
        lab = pd.read_csv(man / "camelyon16_v1/labels.csv")
        keys_tr, keys_te = "camelyon16_v1", "camelyon16_v1"
        tr, te = lab[lab.split == "train"], lab[lab.split == "test"]
    elif a.variant_id == "c16_to_c17_binary":
        tr = pd.read_csv(man / "camelyon16_v1/labels.csv")
        te = pd.read_csv(man / "camelyon17_v1/labels.csv")
        te = te[te.lesion.fillna("") != ""]
        keys_tr, keys_te = "camelyon16_v1", "camelyon17_v1"
    else:
        lab = pd.read_csv(man / "camelyon17_v1/labels.csv")
        lab = lab[lab.lesion.fillna("") != ""].reset_index(drop=True)
        keys_tr = keys_te = "camelyon17_v1"
        tr = te = lab
    arms = a.arms or sorted(set(discover_arms(root, keys_tr)) & set(discover_arms(root, keys_te)))
    if FULL not in arms:
        raise SystemExit(f"Full reference '{FULL}' cache missing for {keys_tr}/{keys_te}")
    emb = {}
    for arm in arms:
        e = load_arm(root / "caches/wsi_eaf" / keys_tr / arm, tr.slide_id)
        if keys_te != keys_tr or a.variant_id == "c16_metastasis":
            e.update(load_arm(root / "caches/wsi_eaf" / keys_te / arm, te.slide_id))
        emb[arm] = e
    need = set(tr.slide_id) | set(te.slide_id)
    coverage = {arm: len(set(emb[arm]) & need) / len(need) for arm in arms}

    rows, metric_rows, preds = [], [], []
    for arm in arms:
        if arm == FULL or coverage[arm] < a.min_coverage:
            continue
        ok = set(emb[arm]) & set(emb[FULL])
        trm, tem = tr[tr.slide_id.isin(ok)], te[te.slide_id.isin(ok)]
        X = {r: (np.stack([emb[r][s] for s in trm.slide_id]), np.stack([emb[r][s] for s in tem.slide_id])) for r in (FULL, arm)}
        if a.variant_id in ("c16_metastasis", "c16_to_c17_binary"):
            y_tr, y_te = trm.binary.astype(int).to_numpy(), tem.binary.astype(int).to_numpy()
            sc = {r: fit_predict(X[r][0], y_tr, X[r][1])[None] for r in (FULL, arm)}
            task = a.variant_id
            rows += delta_rows(task, arm, y_te, tem.patient_id.to_numpy(), sc[FULL], sc[arm], strata_masks(tem.lesion.to_numpy()))
            preds.append(pd.DataFrame({"task": task, "arm": arm, "slide_id": tem.slide_id, "y": y_te,
                                       "score_full": sc[FULL][0], "score_arm": sc[arm][0]}))
        else:
            folds = [tem[f"fold_s{s}"].astype(int).to_numpy() for s in SEEDS]
            yb = tem.binary.astype(int).to_numpy()
            y4 = tem.lesion_idx.astype(int).to_numpy()
            pats = tem.patient_id.to_numpy()
            sb = {r: oof_scores(X[r][1], yb, folds) for r in (FULL, arm)}
            rows += delta_rows("c17_binary", arm, yb, pats, sb[FULL], sb[arm], strata_masks(tem.lesion.to_numpy()))
            p4 = {r: oof_scores(X[r][1], y4, folds, multiclass=True, n_classes=4) for r in (FULL, arm)}
            r4 = cam.paired_delta_multiclass_patient_clustered(y4, pats, p4[FULL], p4[arm])
            rows.append({"task": "c17_4class", "stratum": "all", "arm": arm, "metric": r4["metric"], "n_slides": len(y4),
                         "n_pos": int((y4 > 0).sum()), "n_patients": len(set(pats)), "n_seeds": r4["n_seeds"],
                         "value_full": r4["value_a"], "value_arm": r4["value_b"], "delta": r4["delta"],
                         "ci_low": r4["ci_low"], "ci_high": r4["ci_high"], "sd_delta_seeds": float("nan"),
                         "n_boot_valid": r4["n_valid"], "ni_0.02": cam.non_inferiority(r4["ci_low"], 0.02),
                         "ni_0.01": cam.non_inferiority(r4["ci_low"], 0.01)})
            preds.append(pd.DataFrame({"task": "c17_binary", "arm": arm, "slide_id": tem.slide_id, "y": yb,
                                       "score_full": sb[FULL].mean(0), "score_arm": sb[arm].mean(0)}))
        print(f"{arm}: done ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    if len(df):
        df.insert(3, "arm_label", df.arm.map(lambda x: ARM_LABEL.get(x, x)))
    df.to_csv(out / "delta_vs_full.csv", index=False)
    if preds:
        pd.concat(preds).to_csv(out / "predictions.csv.gz", index=False)
    prim = df[(df.stratum == "all") & (df.metric.isin(["auroc", "macro_auroc_ovr"]))] if len(df) else df
    prim.to_csv(out / "summary_primary.csv", index=False)
    (out / "evaluation_provenance.json").write_text(json.dumps({
        "variant": a.variant_id, "arms": arms, "coverage": coverage, "min_coverage": a.min_coverage,
        "skipped_arms": sorted(r for r in arms if r != FULL and coverage[r] < a.min_coverage),
        "probe": "LogisticRegression(C=0.5, class_weight='balanced', max_iter=10000)", "cv_seeds": list(SEEDS),
        "bootstrap": {"n": 2000, "seed": 42, "unit": "patient"}, "ni_margin": 0.02, "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))
    print(prim.to_string(index=False) if len(prim) else "no arms evaluated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
