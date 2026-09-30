#!/usr/bin/env python
"""CPU-only, descriptive class-conditioned geometry of Full vs EAF slide embeddings on the OFFICIAL test samples of the
six frozen pathobench_panel_v1 tasks that were run. Nothing is fitted for classification, nothing feeds back into any
benchmark; the source panel run is read-only (sha256 verified before/after).

Writes NEW files under $EAF_WSI_ROOT/results/analysis/task_geometry/<UTC-ts>/ (mkdir exist_ok=False):
task_geometry.csv, task_geometry_deltas.csv, per_fold_geometry.csv, direction_projections.csv (binary tasks),
task_geometry_summary.json, run_provenance.json, RUN_COMPLETE.json (or RUN_ABORTED.json).
Definitions: src/wsi_pipeline/task_geometry.py.

Usage: python scripts/analysis/analyze_task_geometry.py [--panel-run <run_dir>] [--out-base <dir>]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import assert_no_cuda_initialised, cuda_initialised, enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

from src.wsi_pipeline import pathobench_panel as pp  # noqa: E402
from src.wsi_pipeline import task_geometry as tg  # noqa: E402
from src.wsi_pipeline.repr_analysis_io import EAF_SUBDIR, FULL_SUBDIR, _stems, load_paired_embeddings  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = "results/wsi_evaluation/pathobench_panel/pathobench_panel_v1/20260930T082408Z__full_vs_eaf_keep15"
DEFAULT_OUT = "results/analysis/task_geometry"
FROZEN_TASKS = ("bracs/slidelevel_coarse", "bracs/slidelevel_fine", "mut_het_rcc/BAP1_mutation", "mut_het_rcc/PBRM1_mutation",
                "mut_het_rcc/SETD2_mutation", "ucla_lung/progression_regression")
AUROC_METRICS = ("auroc", "macro_auroc_ovr")
LONG_FIELDS = ("task", "family", "task_type", "n_classes", "n_samples", "n_cases", "class_counts", "representation", "scope",
               "n_folds", "quantity", "value")
DELTA_FIELDS = ("task", "scope", "quantity", "value_full", "value_eaf", "delta", "delta_rel", "ci_low", "ci_high", "ci_rel_low",
                "ci_rel_high", "n_bootstrap_valid", "n_bootstrap_invalid", "invalid_reasons", "headline_flag", "paired_metric",
                "delta_auroc", "sign_delta_quantity", "sign_delta_auroc", "sign_agrees_with_delta_auroc")
FOLD_FIELDS = ("task", "fold", "n_train", "n_test", "class_counts", "quantity", "value_full", "value_eaf", "delta")


def tree_sha256(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in Path(d).rglob("*") if x.is_file()):
        h.update(str(p.relative_to(d)).encode())
        h.update(pp.file_sha256(p).encode())
    return h.hexdigest()


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _sign(x: float) -> str:
    return "n/a" if not np.isfinite(x) else ("+" if x > 0 else ("-" if x < 0 else "0"))


def _num(v) -> float:
    return float(v) if v is not None else float("nan")


def _write_csv(path: Path, fields, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_task_embeddings(root: Path, cfg, task, cache: dict) -> tuple:
    key = pp.cache_key_of(cfg, task.dataset)
    if key not in cache:
        base = Path(root) / "caches" / "wsi_eaf" / key
        ids = sorted(set(_stems(base / FULL_SUBDIR)) & set(_stems(base / EAF_SUBDIR)))
        cache[key] = load_paired_embeddings(key, root, slide_ids=ids)
    return key, cache[key]


def analyze_task(root: Path, cfg, task, cache: dict, panel: dict, *, n_bootstrap: int, seed: int) -> dict:
    key, paired = load_task_embeddings(root, cfg, task, cache)
    avail = set(paired.slide_ids)
    plan = pp.plan_task(task, cfg, Path(root), probe=lambda rep, ds, sid: sid in avail)
    if not plan.ready:
        raise RuntimeError(f"{task.task_id}: plan not ready ({plan.blocker}: {plan.detail})")
    tbl, split = plan.table, plan.split
    pos = paired.index_of()
    Xs = {}
    for rep, mat in (("full", paired.full), ("eaf", paired.eaf)):
        Xs[rep] = np.stack([np.mean([mat[pos[s]] for s in slides], axis=0) for slides in tbl.slide_ids]).astype(np.float64)
    classes = pp.sort_classes(tbl.labels)
    K = len(classes)
    y = np.array([classes.index(l) for l in tbl.labels])
    folds = []
    for fi, fname in enumerate(tbl.fold_columns):
        tr = np.flatnonzero(tbl.folds[:, fi] == "train")
        te = np.flatnonzero(tbl.folds[:, fi] == "test")
        if len(te) == 0 or len(set(y[tr].tolist())) < 2:          # same skip rule as pp.run_representation
            if split.semantics == "k_fold":
                raise RuntimeError(f"{task.task_id} {fname}: k-fold fold cannot be used")
            continue
        folds.append(tg.FoldSpec(fname, tr, te))
    tested = (tbl.folds == "test").sum(1)
    if split.semantics == "k_fold" and not (tested == 1).all():
        raise RuntimeError(f"{task.task_id}: k-fold split does not test each sample exactly once")
    pooled_idx = np.unique(np.concatenate([f.te for f in folds]))
    tg.verify_samples_match_panel(task.task_id, tbl.sample_ids, tbl.case_ids, tbl.labels, folds, panel["predictions"], panel["split_audit"],
                                  task.dataset, task.split_task, ("full", "eaf_keep15"))
    dir_ent = {rep: {f.name: tg.fold_direction_entries(f.name, Xs[rep], y, f.tr, f.te, K) for f in folds} for rep in Xs}
    n = tbl.n
    W1 = np.zeros((1, n))
    W1[0, pooled_idx] = 1.0
    scopes = ("pooled", "fold_mean")
    pts = {rep: tg.scope_quantities(Xs[rep], y, K, classes, pooled_idx, folds, dir_ent[rep], W1, scopes) for rep in Xs}
    frows = {rep: tg.fold_rows(Xs[rep], y, K, classes, folds, dir_ent[rep]) for rep in Xs}
    boot, digest = tg.paired_case_bootstrap(Xs["full"], Xs["eaf"], y, K, classes, pooled_idx, folds, tbl.case_ids, dir_ent["full"], dir_ent["eaf"],
                                            n_bootstrap=n_bootstrap, seed=seed, task_id=task.task_id, scopes=scopes)
    counts = {c: int(((y == i) & np.isin(np.arange(n), pooled_idx)).sum()) for i, c in enumerate(classes)}
    return dict(task=task, plan=plan, key=key, paired=paired, classes=classes, y=y, folds=folds, pooled_idx=pooled_idx, pts=pts, frows=frows,
                boot=boot, digest=digest, dir_ent=dir_ent, counts=counts, tbl=tbl, n_cases=len({tbl.case_ids[i] for i in pooled_idx}),
                headline_scope="pooled" if split.semantics == "k_fold" else "fold_mean")


def auroc_lookup(rows) -> dict:
    out = {}
    for r in rows:
        if r["metric"] in AUROC_METRICS:
            out[f"{r['dataset']}/{r['task']}"] = (r["metric"], float(r["delta"]))
    return out


def build_tables(results: list[dict], auroc: dict):
    long_rows, delta_rows, fold_rows_out, proj_rows = [], [], [], []
    summary = {}
    for R in results:
        t = R["task"]
        tid = t.task_id
        base = dict(task=tid, family=t.family, task_type=R["plan"].task_type, n_classes=len(R["classes"]), n_samples=int(len(R["pooled_idx"])),
                    n_cases=R["n_cases"], class_counts=json.dumps(R["counts"]))
        metric, dauc = auroc.get(tid, ("", float("nan")))
        summ = {}
        for (scope, q), va in R["pts"]["full"].items():
            if q.startswith("_"):
                continue
            vb = R["pts"]["eaf"][(scope, q)]
            nf = len(R["folds"]) if scope == "fold_mean" else 1
            for rep, v in (("full", va), ("eaf", vb)):
                long_rows.append({**base, "representation": rep, "scope": scope, "n_folds": nf, "quantity": q, "value": float(v[0])})
            f, e = float(va[0]), float(vb[0])
            delta = e - f
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = delta / f if f != 0 else float("nan")
            b = R["boot"].get((scope, q))
            lo, hi = tg.percentile_ci(b.delta_reps) if b else (float("nan"), float("nan"))
            rlo, rhi = tg.percentile_ci(b.rel_reps) if b else (float("nan"), float("nan"))
            headline = q in tg.HEADLINE_QUANTITIES and scope == (R["headline_scope"] if q != tg.DIRECTION else "fold_mean")
            row = {"task": tid, "scope": scope, "quantity": q, "value_full": f, "value_eaf": e, "delta": delta, "delta_rel": rel, "ci_low": lo,
                   "ci_high": hi, "ci_rel_low": rlo, "ci_rel_high": rhi, "n_bootstrap_valid": b.n_valid if b else 0,
                   "n_bootstrap_invalid": b.n_invalid if b else 0, "invalid_reasons": json.dumps(b.invalid_reasons if b else {}, sort_keys=True),
                   "headline_flag": bool(headline), "paired_metric": "", "delta_auroc": "", "sign_delta_quantity": "", "sign_delta_auroc": "",
                   "sign_agrees_with_delta_auroc": ""}
            if q in tg.CROSSREF_QUANTITIES:
                sq, sa = _sign(delta), _sign(dauc)
                row.update(paired_metric=metric, delta_auroc=dauc, sign_delta_quantity=sq, sign_delta_auroc=sa,
                           sign_agrees_with_delta_auroc=("n/a" if "n/a" in (sq, sa) else ("yes" if sq == sa else "no")))
            delta_rows.append(row)
            if headline:
                summ[q] = {k: row[k] for k in ("scope", "value_full", "value_eaf", "delta", "delta_rel", "ci_low", "ci_high", "n_bootstrap_valid",
                                               "n_bootstrap_invalid", "sign_agrees_with_delta_auroc")}
        summary[tid] = {"family": t.family, "task_type": R["plan"].task_type, "n_samples": base["n_samples"], "n_cases": base["n_cases"],
                        "class_counts": R["counts"], "headline_scope": R["headline_scope"], "n_folds": len(R["folds"]),
                        "delta_auroc": dauc if np.isfinite(dauc) else None, "paired_metric": metric, "headline": summ}
        ff, fe = R["frows"]["full"], R["frows"]["eaf"]
        for a, b in zip(ff, fe):
            for q in a["values"]:
                va, vb = a["values"][q], b["values"].get(q, float("nan"))
                fold_rows_out.append({"task": tid, "fold": a["fold"], "n_train": a["n_train"], "n_test": a["n_test"],
                                      "class_counts": json.dumps(a["class_counts"]), "quantity": q, "value_full": va, "value_eaf": vb, "delta": vb - va})
        if len(R["classes"]) == 2:
            for rep in ("full", "eaf"):
                for fname, ents in R["dir_ent"][rep].items():
                    for e in ents:
                        for i, p in zip(e.cols, e.proj):
                            proj_rows.append({"task": tid, "representation": rep, "fold": fname, "sample_id": R["tbl"].sample_ids[i],
                                              "case_id": R["tbl"].case_ids[i], "label": R["tbl"].labels[i], "projection": float(p)})
    return long_rows, delta_rows, fold_rows_out, proj_rows, summary


def run(root: Path, run_dir: Path, out_base: Path, *, cfg_path: Path | None = None, task_ids=None, n_bootstrap: int | None = None,
        seed: int | None = None, stamp: str | None = None) -> Path:
    t0 = time.time()
    root, run_dir, out_base = Path(root), Path(run_dir), Path(out_base)
    out = out_base / (stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=False)
    try:
        return _run(root, run_dir, out, cfg_path, task_ids, n_bootstrap, seed, t0)
    except BaseException as exc:  # noqa: BLE001
        (out / "RUN_ABORTED.json").write_text(json.dumps({"status": "aborted", "aborted_utc": datetime.now(timezone.utc).isoformat(),
                                                          "error_type": type(exc).__name__, "error": str(exc),
                                                          "traceback": traceback.format_exc()}, indent=2))
        raise


def _run(root, run_dir, out, cfg_path, task_ids, n_bootstrap, seed, t0):
    cfg = pp.load_panel_config(cfg_path)
    n_bootstrap = int(n_bootstrap or cfg.n_bootstrap)
    seed = int(cfg.bootstrap_seed if seed is None else seed)
    wanted = list(task_ids or FROZEN_TASKS)
    by_id = {t.task_id: t for t in cfg.tasks}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        raise ValueError(f"tasks not in panel config: {missing}")
    sha_before = tree_sha256(run_dir)
    panel = {"predictions": tg.read_csv_rows(run_dir / "predictions.csv"), "split_audit": tg.read_csv_rows(run_dir / "split_audit.csv")}
    auroc = auroc_lookup(tg.read_csv_rows(run_dir / "paired_deltas.csv"))
    src_prov = json.loads((run_dir / "run_provenance.json").read_text())
    cache: dict = {}
    results = [analyze_task(root, cfg, by_id[w], cache, panel, n_bootstrap=n_bootstrap, seed=seed) for w in wanted]
    long_rows, delta_rows, fold_rows_out, proj_rows, summary = build_tables(results, auroc)
    _write_csv(out / "task_geometry.csv", LONG_FIELDS, long_rows)
    _write_csv(out / "task_geometry_deltas.csv", DELTA_FIELDS, delta_rows)
    _write_csv(out / "per_fold_geometry.csv", FOLD_FIELDS, fold_rows_out)
    _write_csv(out / "direction_projections.csv", ("task", "representation", "fold", "sample_id", "case_id", "label", "projection"), proj_rows)
    (out / "task_geometry_summary.json").write_text(json.dumps(
        {"definition": "see src/wsi_pipeline/task_geometry.py; delta = EAF - Full; descriptive only; CI = 95% percentile of a case-clustered "
                       "shared-draw bootstrap", "n_bootstrap": n_bootstrap, "seed": seed, "tasks": summary}, indent=2, default=float))
    emb_prov = {k: {"provenance": v.provenance, "sha256_full": hashlib.sha256(np.ascontiguousarray(v.full).tobytes()).hexdigest(),
                    "sha256_eaf": hashlib.sha256(np.ascontiguousarray(v.eaf).tobytes()).hexdigest(),
                    "sha256_slide_ids": hashlib.sha256("\n".join(v.slide_ids).encode()).hexdigest(), "n_slides": len(v.slide_ids)}
                for k, v in cache.items()}
    prov = {"schema": "eaf.task_geometry_run.v1", "git_sha": _git_sha(), "command": " ".join(sys.argv), "source_run_dir": str(run_dir),
            "source_run_git_sha": src_prov.get("git_sha"), "source_run_tree_sha256": sha_before, "panel_config": cfg.path,
            "panel_config_sha256": cfg.config_sha256, "splits_sha256": {r["task"].task_id: r["plan"].split.sha256 for r in results},
            "split_paths": {r["task"].task_id: str(r["plan"].split_path) for r in results}, "embedding_caches": emb_prov,
            "seeds": {"bootstrap_seed": seed, "n_bootstrap": n_bootstrap, "seed_sequence": "SeedSequence([seed, crc32(task_id)]) as in the panel evaluator"},
            "bootstrap_draw_digest": {r["task"].task_id: r["digest"] for r in results},
            "tasks": {r["task"].task_id: {"classes": r["classes"], "n_folds_used": len(r["folds"]), "semantics": r["plan"].split.semantics,
                                          "headline_scope": r["headline_scope"], "class_counts": r["counts"]} for r in results},
            "numpy": np.__version__, "runtime_s": round(time.time() - t0, 1), "utc": datetime.now(timezone.utc).isoformat()}
    (out / "run_provenance.json").write_text(json.dumps(prov, indent=2))
    assert_no_cuda_initialised()
    sha_after = tree_sha256(run_dir)
    if sha_after != sha_before:
        raise RuntimeError("source panel run changed during the analysis")
    (out / "RUN_COMPLETE.json").write_text(json.dumps({
        "status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(), "cpu_only": True, "gpu_used": bool(cuda_initialised()),
        "source_run_unchanged": sha_after == sha_before, "source_run_sha256_before": sha_before, "source_run_sha256_after": sha_after,
        "samples_match_panel": True, "runtime_s": round(time.time() - t0, 1)}, indent=2))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT", ""))
    ap.add_argument("--panel-run", default=None)
    ap.add_argument("--out-base", default=None)
    ap.add_argument("--panel-config", default=None)
    ap.add_argument("--n-bootstrap", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--stamp", default=None)
    a = ap.parse_args(argv)
    if not a.root:
        ap.error("--root or EAF_WSI_ROOT required")
    root = Path(a.root)
    out = run(root, Path(a.panel_run) if a.panel_run else root / DEFAULT_RUN, Path(a.out_base) if a.out_base else root / DEFAULT_OUT,
              cfg_path=Path(a.panel_config) if a.panel_config else None, n_bootstrap=a.n_bootstrap, seed=a.seed, stamp=a.stamp)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
