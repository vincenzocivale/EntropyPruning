#!/usr/bin/env python
"""EAGLE reproduction vs Neidlinger et al. (Nat Commun 2026; arXiv:2502.13027) + per-patient fusion.

Roadmap item 3.1. CPU-only (CUDA hidden), single process. New file; reads existing caches/results.

Parts
  A  (no training) slide-level and patient-level (mean of slide scores) AUROC of the EXISTING
     external_v1_paper runs (EAGLE k25/k100/k400 original, Full TITAN, EAF keep15), seed-averaged
     5-fold MLP ensemble, patient-bootstrap 95% CI, vs the paper's reported CPTAC AUROCs.
  B  (CPU training) PATIENT-level protocol: per-patient late fusion (mean of slide embeddings per
     patient, TCGA and CPTAC), then the SAME head/protocol as evaluate_tcga_cptac_external.py
     (patient-grouped 5-fold MLP on TCGA, fold-train scaler, TCGA-val early stopping, 5-model
     ensemble on CPTAC, seeds 42-46).  One row per patient.
  C  (no training) feasibility of faithful EAGLE early fusion (patient top-k across slides): from the
     CHIEF score caches, how many patients' top-k spans >1 slide (for those, the embedding needs
     Virchow2 tiles that are not cached -> GPU re-encoding).
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path("/data2/home/vcivale/projects/imaging/EAF")
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts" / "evaluation"))
ROOT = Path(os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI"))
EXT = ROOT / "results/wsi_evaluation/tcga_cptac_external/external_v1_paper"
OUT = ROOT / "results/analysis/eagle_reproduction"
CW = Path("/data2/home/vcivale/projects/imaging/data/WSI/caches/wsi_eaf")
CT = Path("/data2/home/vcivale/projects/imaging/data/WSI/caches/tile_eaf")
SEEDS = [42, 43, 44, 45, 46]
NBOOT = 1000

# Paper values: Fig. 2c (exact, mean +- SD over 5 folds) for EAGLE SE 2MPP / TITAN SE 0.5MPP / Virchow2 STAMP 2MPP
PAPER = {
    "external_tcga_cptac_crc_msi":     ("CPTAC CRC MSI",     0.937, 0.01, 0.854, 0.921),
    "external_tcga_cptac_luad_tp53":   ("CPTAC LUAD TP53",   0.777, 0.01, 0.783, 0.771),
    "external_tcga_cptac_luad_stk11":  ("CPTAC LUAD STK11",  0.814, 0.03, 0.852, 0.726),
    "external_tcga_cptac_luad_egfr":   ("CPTAC LUAD EGFR",   0.743, 0.02, 0.811, 0.721),
    "external_tcga_cptac_brca_pik3ca": ("CPTAC BRCA PIK3CA", 0.675, 0.04, 0.736, 0.615),
    "external_tcga_cptac_crc_kras":    ("CPTAC CRC KRAS",    0.655, 0.15, 0.647, 0.669),
}
# Paper CPTAC tasks with no counterpart in external_v1 (Fig. 2c / ED Fig. 2; morphology/prognosis read off ED Fig. 2a, approx.)
PAPER_UNMATCHED = [("CPTAC BRCA ESR1", 0.896), ("CPTAC BRCA PGR", 0.837), ("CPTAC BRCA ERBB2", 0.727),
                   ("CPTAC CRC BRAF", 0.820), ("CPTAC CRC PIK3CA", 0.666), ("CPTAC LUAD KRAS", 0.569),
                   ("CPTAC NSCLC subtyping (approx.)", 0.985), ("CPTAC CRC sidedness (approx.)", 0.62),
                   ("CPTAC CRC N status (approx.)", 0.61)]

ARMS = {  # arm -> (run dir, rep name in predictions, cache subdir or None for default rep)
    "EAGLE_k25":  ("20261014T152903Z__full_vs_eaf_keep15", "eaf_keep15", "bl__eagle__k25_virchow2__none__meanpool"),
    "EAGLE_k100": ("20261014T152934Z__full_vs_eaf_keep15", "eaf_keep15", "bl__eagle__k100_virchow2__none__meanpool"),
    "EAGLE_k400": ("20261013T204938Z__full_vs_eaf_keep15", "eaf_keep15", "bl__eagle__k400_virchow2__none__meanpool"),
    "EAF":        ("20261010T092920Z__full_vs_eaf_keep15", "eaf_keep15", None),
    "Full":       ("20261010T092920Z__full_vs_eaf_keep15", "full", None),
}
TCGA_COH = ["TCGA-BRCA", "TCGA-COAD", "TCGA-LUAD", "TCGA-READ"]
CPTAC_COH = ["CPTAC-BRCA", "CPTAC-COAD", "CPTAC-LUAD"]


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan


def boot_ci(df, unit_col, rng):
    """patient-clustered bootstrap of AUROC over rows of df (y,s,patient)."""
    pats = df["patient_id"].unique()
    idx = {p: np.where(df["patient_id"].values == p)[0] for p in pats}
    y, s = df["y"].values, df["s"].values
    vals = []
    for _ in range(NBOOT):
        pick = rng.choice(pats, len(pats), replace=True)
        ii = np.concatenate([idx[p] for p in pick])
        vals.append(auroc(y[ii], s[ii]))
    v = np.array(vals); v = v[~np.isnan(v)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def part_a(rng):
    rows = []
    for arm, (rd, rep, _) in ARMS.items():
        p = pd.read_csv(EXT / rd / "predictions.csv")
        p = p[(p.classifier == "mlp") & (p.fold_or_ensemble.astype(str) == "ensemble") & (p.representation == rep)]
        for tid, g in p.groupby("task_id"):
            per_seed_sl, per_seed_pt = [], []
            for sd, gs in g.groupby("seed"):
                per_seed_sl.append(auroc(gs.y_true.values, gs.y_score.values))
                gp = gs.groupby("patient_id").agg(y=("y_true", "first"), s=("y_score", "mean"))
                per_seed_pt.append(auroc(gp.y.values, gp.s.values))
            sl = g.groupby(["slide_id", "patient_id"], as_index=False).agg(y=("y_true", "first"), s=("y_score", "mean"))
            pt = sl.groupby("patient_id", as_index=False).agg(y=("y", "first"), s=("s", "mean"))
            ci_sl = boot_ci(sl, "patient_id", rng); ci_pt = boot_ci(pt, "patient_id", rng)
            rows.append(dict(task_id=tid, arm=arm, protocol="slide_level_existing", unit="slide",
                             auroc_mean_over_seeds=np.mean(per_seed_sl), auroc_sd_seeds=np.std(per_seed_sl),
                             auroc_seed_avg_scores=auroc(sl.y.values, sl.s.values), ci_low=ci_sl[0], ci_high=ci_sl[1],
                             n_units=len(sl), n_patients=len(pt)))
            rows.append(dict(task_id=tid, arm=arm, protocol="slide_trained_patient_scoremean", unit="patient",
                             auroc_mean_over_seeds=np.mean(per_seed_pt), auroc_sd_seeds=np.std(per_seed_pt),
                             auroc_seed_avg_scores=auroc(pt.y.values, pt.s.values), ci_low=ci_pt[0], ci_high=ci_pt[1],
                             n_units=len(pt), n_patients=len(pt)))
    return pd.DataFrame(rows)


def part_b(rng):
    import torch; torch.set_num_threads(2)
    import evaluate_tcga_cptac_external as ete
    from src.wsi_pipeline import external_benchmark as eb, tcga_benchmark as tb
    head_fit = eb.default_head_fit("cpu")
    plans_by_arm = {}
    for arm, (_, rep, sub) in ARMS.items():
        argv = ["--representation", "eaf_keep15", "--tcga-label-source", "cptac_harmonized", "--device", "cpu"]
        if sub:
            for c in TCGA_COH: argv += ["--cache-override-eaf", f"{c}={CW}/tcga_v1/{sub}/{c}"]
            for c in CPTAC_COH: argv += ["--cache-override-eaf", f"{c}={CW}/cptac_v1/{sub}/{c}"]
        args = ete.build_parser().parse_args(argv)
        cfg = eb.apply_label_source(eb.load_config(None), "cptac_harmonized")
        plans, ra, rb = ete.build_plans(args, cfg, ROOT)
        plans_by_arm[arm] = ({p.task.task_id: p for p in plans if p.eligible}, ra if rep == "full" else rb)
    tasks = sorted(set.intersection(*[set(v[0]) for v in plans_by_arm.values()]))
    rows, preds = [], []
    for tid in tasks:
        # common patient sets across arms (train and test)
        def pset(side): return set.intersection(*[set(getattr(v[0][tid], side).patients.tolist()) for v in plans_by_arm.values()])
        ptr, pte = pset("train"), pset("test")
        for arm, (plans, res) in plans_by_arm.items():
            t0 = time.time(); plan = plans[tid]
            def fuse(side, keep):
                df = {}
                for (coh, sid), y, pid in zip(side.keys, side.y, side.patients):
                    if pid not in keep: continue
                    e = tb.load_slide_embedding(res(coh), sid)
                    if e is None: raise RuntimeError(f"missing {arm} {coh}/{sid}")
                    df.setdefault(pid, [y, []])[1].append(e)
                pids = sorted(df)
                return (np.stack([np.mean(df[p][1], 0) for p in pids]), np.array([df[p][0] for p in pids]),
                        np.array(pids, dtype=object), np.array([len(df[p][1]) for p in pids]))
            Xtr, ytr, gtr, _ = fuse(plan.train, ptr)
            Xte, yte, gte, nsl = fuse(plan.test, pte)
            ens_all = []
            per_seed = []
            for sd in SEEDS:
                folds = eb.make_folds(ytr, gtr, n_folds=5, seed=sd)
                _, ens, _ = eb.run_mlp_seed(Xtr, ytr, gtr, Xte, folds, seed=sd, head_fit=head_fit)
                ens_all.append(ens); per_seed.append(auroc(yte, ens))
                for p_, y_, s_ in zip(gte, yte, ens):
                    preds.append(dict(task_id=tid, arm=arm, seed=sd, patient_id=p_, y_true=int(y_), y_score=float(s_)))
            s = np.mean(ens_all, 0)
            pt = pd.DataFrame(dict(patient_id=gte, y=yte, s=s))
            ci = boot_ci(pt, "patient_id", rng)
            rows.append(dict(task_id=tid, arm=arm, protocol="patient_late_fusion_trained", unit="patient",
                             auroc_mean_over_seeds=np.mean(per_seed), auroc_sd_seeds=np.std(per_seed),
                             auroc_seed_avg_scores=auroc(yte, s), ci_low=ci[0], ci_high=ci[1], n_units=len(yte),
                             n_patients=len(yte), n_train_patients=len(ytr), mean_slides_per_test_patient=nsl.mean()))
            print(f"[B] {tid} {arm}: patient AUROC {np.mean(per_seed):.3f} ({time.time()-t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(preds)


def part_c(pa):
    """For CPTAC test patients and TCGA train patients of the matched tasks: does the patient-level top-k
    (over all slides' CHIEF scores) equal one slide's top-k?  Count tiles that would need Virchow2 re-encoding."""
    p = pd.read_csv(EXT / ARMS["EAGLE_k25"][0] / "predictions.csv",
                    usecols=["slide_id", "patient_id", "classifier", "seed", "fold_or_ensemble", "representation"])
    p = p.drop_duplicates(["slide_id", "patient_id"])
    sl_cptac = p.groupby("patient_id").slide_id.apply(list).to_dict()
    sel = pd.read_csv(CW / "tcga_v1/bl__eagle__k25_virchow2__none__meanpool/selection.csv")
    tc = {}
    for _, r in sel.iterrows():
        tc.setdefault(r.slide_id[:12], []).append((r.cohort, r.slide_id))
    rows = []
    def score(cache, coh, sid):
        f = glob.glob(f"{CT}/{cache}/eagle_scores@2mpp/{sid}.npyd/selection_scores.npy")
        return np.load(f[0]) if f else None
    for side, groups in (("CPTAC", {k: [(None, s) for s in v] for k, v in sl_cptac.items()}), ("TCGA", tc)):
        cache = "cptac_v1" if side == "CPTAC" else "tcga_v1"
        for pid, slides in groups.items():
            sc = [score(cache, c, s) for c, s in slides]
            if any(x is None for x in sc): continue
            for k in (25, 100, 400):
                src = np.concatenate([np.full(len(x), i) for i, x in enumerate(sc)])
                allsc = np.concatenate(sc)
                top = np.argsort(-allsc, kind="stable")[:min(k, len(allsc))]
                used = np.bincount(src[top], minlength=len(sc))
                n_used = int((used > 0).sum())
                # exact from caches iff single slide contributes and it equals that slide's own top-k (always true then)
                exact = len(sc) == 1 or (n_used == 1 and used.max() == min(k, len(sc[int(np.argmax(used))])))
                rows.append(dict(side=side, patient_id=pid, k=k, n_slides=len(sc), n_slides_used=n_used,
                                 n_tiles_selected=int(len(top)), exact_from_cache=bool(exact),
                                 tiles_to_reencode=0 if exact else int(len(top))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", default="ACB"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    if "A" in a.parts:
        A = part_a(rng); A.to_csv(OUT / "partA_existing_runs.csv", index=False); print(A.to_string())
    if "C" in a.parts:
        C = part_c(None); C.to_csv(OUT / "partC_early_fusion_feasibility.csv", index=False)
        print(C.groupby(["side", "k"]).agg(patients=("patient_id", "size"), multi=("n_slides", lambda x: (x > 1).sum()),
                                           exact=("exact_from_cache", "mean"), tiles=("tiles_to_reencode", "sum")).to_string())
    if "B" in a.parts:
        B, P = part_b(rng); B.to_csv(OUT / "partB_patient_late_fusion.csv", index=False)
        P.to_csv(OUT / "partB_predictions.csv", index=False); print(B.to_string())
    pd.DataFrame([dict(task_id=k, paper_task=v[0], paper_eagle_auroc=v[1], paper_eagle_sd_folds=v[2],
                       paper_titan_auroc=v[3], paper_virchow2_stamp_auroc=v[4]) for k, v in PAPER.items()]
                 ).to_csv(OUT / "paper_reported.csv", index=False)
    pd.DataFrame(PAPER_UNMATCHED, columns=["paper_task", "paper_eagle_auroc"]).to_csv(OUT / "paper_unmatched.csv", index=False)


if __name__ == "__main__":
    main()
