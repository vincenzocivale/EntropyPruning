#!/usr/bin/env python
"""TCGA patient-level survival benchmark `tcga_survival_v1`: Full (TITAN) vs EAF keep15, paired.

Downstream EVALUATION ONLY -- TCGA is never used for EAF training or selection.
The whole analysis plan is frozen in ``configs/registry/tcga_survival.toml``
(and documented in ``src/wsi_pipeline/tcga_survival_protocol.py``); no rule
depends on performance.

Inputs
  * clinical table (TCGA-CDR original columns bcr_patient_barcode,type,OS,OS.time,DSS,DSS.time,PFI,PFI.time):
    $EAF_WSI_ROOT/datasets/downstream/wsi_level/tcga_v1_clinical/tcga_cdr_survival.csv (--clinical-file overrides)
  * slide embeddings ($EAF_WSI_ROOT/caches/wsi_eaf/tcga_v1/{titan,src01_keep15}/TCGA-<COHORT>/<slide>.npyd)

Output (new dir, never overwritten):
  $EAF_WSI_ROOT/results/wsi_evaluation/tcga_survival/tcga_survival_v1/<UTC-ts>__full_vs_eaf_keep15/
    survival_audit.csv task_results.csv paired_deltas.csv exclusions.csv split_audit.csv predictions.csv
    metrics_per_fold.csv run_provenance.json  RUN_COMPLETE.json (LAST, only on success) | RUN_ABORTED.json

Example:
  python scripts/evaluation/evaluate_tcga_survival.py --dry-run
  python scripts/evaluation/evaluate_tcga_survival.py --metrics-validated-report \\
      $EAF_WSI_ROOT/results/audits/tcga_survival/metric_validation.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time as time_mod
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import tcga_survival as ts_metrics  # noqa: E402
from src.wsi_pipeline import tcga_survival_protocol as sp  # noqa: E402

RESULTS_SUBPATH = Path("results") / "wsi_evaluation" / "tcga_survival" / "tcga_survival_v1"


def default_load_embedding(cohort_dir: Path, slide_id: str) -> np.ndarray | None:
    """Slide embedding of one slide (.npyd preferred, .h5 fallback); torch-free."""
    from src.wsi_pipeline.numpy_store import preferred_path, read_array

    path = preferred_path(Path(cohort_dir) / f"{slide_id}.h5")
    if not path.exists():
        return None
    try:
        return np.asarray(read_array(path, "slide_embedding"), dtype=np.float32).reshape(-1)
    except Exception:  # noqa: BLE001  (caller treats None as a hard pairing error)
        return None


def write_csv(path: Path, fields, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None, help="default configs/registry/tcga_survival.toml")
    p.add_argument("--data-root", type=Path, default=None, help="default $EAF_WSI_ROOT")
    p.add_argument("--clinical-file", type=Path, default=None)
    p.add_argument("--cohorts", nargs="+", default=None, help="BRCA COAD READ STAD LUAD LUSC and/or CRC (= COAD+READ, secondary)")
    p.add_argument("--no-crc", action="store_true", help="drop the secondary CRC(COAD+READ) analysis from the default cohort list")
    p.add_argument("--endpoints", nargs="+", default=None, help="default PFI OS DSS")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--n-bootstrap", type=int, default=None)
    p.add_argument("--out-root", type=Path, default=None, help=f"parent of the run dir; default <data-root>/{RESULTS_SUBPATH}")
    p.add_argument("--metrics-backend", choices=("auto", "numpy", "sksurv"), default="auto")
    p.add_argument("--metrics-validated-report", type=Path, default=None,
                   help="metric_validation.json of the sksurv reference tests; survival_metrics_validated is true only if all_within_tolerance is true")
    p.add_argument("--dry-run", action="store_true", help="print eligibility per cohort x endpoint from real data; train nothing, write nothing")
    p.add_argument("--eaf-subdir", default=None, help="override [representations].eaf_subdir (e.g. a wsi_baselines_v1 bl__* dir); frozen toml untouched")
    p.add_argument("--eaf-name", default=None, help="override [representations].eaf_name (run-dir/report label)")
    return p


def _fmt(v) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def plan(args, cfg, root: Path, clinical: Path):
    cache_root = root / "caches" / "wsi_eaf" / cfg.cache_key
    rows, fields = sp.read_clinical(clinical)
    labels = list(args.cohorts) if args.cohorts else list(cfg.cohorts) + ([sp.CRC_LABEL] if cfg.include_crc and not args.no_crc else [])
    endpoints = list(args.endpoints) if args.endpoints else list(cfg.endpoints)
    audits, plans, exclusions = [], [], []
    for lab in labels:
        label = sp.cohort_label(lab)
        inv = sp.build_inventory(label, cache_root, cfg)
        for ep in endpoints:
            d = sp.prepare_endpoint(label, ep, inv, rows, fields, cfg)
            audits.append(d.audit)
            if d.runnable:
                plans.append((d, inv))
            else:
                exclusions.append({"cohort": label, "endpoint": ep, "reason": d.reason})
    return audits, plans, exclusions


def print_audit(audits) -> None:
    cols = ("cohort", "endpoint", "endpoint_tier", "n_patients_cdr", "n_with_full", "n_with_eaf", "n_valid", "n_events", "event_rate",
            "median_followup", "n_patients_multi_wsi", "eligibility", "reason")
    print("\t".join(cols))
    for a in audits:
        print("\t".join(_fmt(a.get(c, "")) for c in cols))


def evaluate(args, *, load_embedding=default_load_embedding) -> int:
    cfg = sp.load_survival_config(args.config)
    if args.seeds:
        cfg = cfg.replace(seeds=tuple(args.seeds))
    if args.n_bootstrap is not None:
        cfg = cfg.replace(n_bootstrap=int(args.n_bootstrap))
    if args.eaf_subdir or args.eaf_name:
        cfg = cfg.replace(eaf_subdir=args.eaf_subdir or cfg.eaf_subdir, eaf_name=args.eaf_name or args.eaf_subdir or cfg.eaf_name)
    root = Path(args.data_root or os.environ.get("EAF_WSI_ROOT", ""))
    if not str(root):
        raise SystemExit("set --data-root or $EAF_WSI_ROOT")
    clinical = Path(args.clinical_file) if args.clinical_file else root / cfg.clinical_relpath
    if not clinical.is_file():
        raise SystemExit(f"clinical file not found: {clinical} (produce it with scripts/data/import_tcga_cdr.py or pass --clinical-file)")
    prov_ok, prov_info = sp.check_clinical_provenance(clinical, cfg.provenance_name)
    valid_ok, valid_info = sp.read_metrics_validation(args.metrics_validated_report)
    backend = sp.resolve_backend(args.metrics_backend)

    audits, plans, exclusions = plan(args, cfg, root, clinical)
    print(f"benchmark={cfg.benchmark_id} full={cfg.baseline_subdir} eaf={cfg.eaf_subdir} seeds={list(cfg.seeds)} folds={cfg.n_folds} "
          f"n_bootstrap={cfg.n_bootstrap} backend={backend.label} metrics_convention={ts_metrics.DEFAULT_CONVENTION}")
    for dev in ts_metrics.DOCUMENTED_DEVIATIONS:
        print(f"documented deviation from sksurv: {dev}")
    print(f"clinical={clinical} provenance_ok={prov_ok} metrics_validated={valid_ok}")
    print_audit(audits)
    n_by = {k: sum(1 for d, _ in plans if d.eligibility == k) for k in ("primary", "secondary_low_power")}
    if args.dry_run:
        print(f"dry-run: {len(plans)} cohort x endpoint would run (primary={n_by['primary']}, secondary_low_power={n_by['secondary_low_power']}), "
              f"{len(exclusions)} excluded. Nothing written.")
        return 0
    if not plans:
        print("error: no runnable cohort x endpoint (see reasons above)", file=sys.stderr)
        return 2

    ts_utc = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = Path(args.out_root) if args.out_root else root / RESULTS_SUBPATH
    out_dir = base / f"{ts_utc}__{cfg.baseline_name}_vs_{cfg.eaf_name}"
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        _run(args, cfg, root, clinical, prov_ok, prov_info, valid_ok, valid_info, backend, audits, plans, exclusions, out_dir, load_embedding)
    except BaseException as exc:  # incl. SystemExit; RUN_COMPLETE.json is never written on failure
        (out_dir / "RUN_ABORTED.json").write_text(json.dumps(
            {"status": "aborted", "reason": f"{type(exc).__name__}: {exc}", "utc": datetime.now(timezone.utc).isoformat()}, indent=2))
        raise
    return 0


def _run(args, cfg, root, clinical, prov_ok, prov_info, valid_ok, valid_info, backend, audits, plans, exclusions, out_dir, load_embedding) -> None:
    t0 = time_mod.time()
    task_rows, delta_rows, pred_rows, fold_rows, split_rows = [], [], [], [], []
    n_run = 0
    memo: dict = {}

    def cached_loader(cohort_dir, sid):
        key = (str(cohort_dir), sid)
        if key not in memo:
            memo[key] = load_embedding(cohort_dir, sid)
        return memo[key]

    last_cohort = None
    for data, inv in plans:
        if data.cohort != last_cohort:
            memo.clear()
            last_cohort = data.cohort
        X_full, X_eaf = sp.build_features(data, inv, cached_loader)
        out = sp.evaluate_paired_endpoint(data.cohort, data.endpoint, data.patient_ids, data.time, data.event, X_full, X_eaf, cfg,
                                          backend=backend)
        pred_rows += out.predictions
        fold_rows += out.fold_metrics
        split_rows += out.split_audit
        if out.bootstrap is None:
            exclusions.append({"cohort": data.cohort, "endpoint": data.endpoint,
                               "reason": "no_valid_seed: " + "; ".join(f"{s}: {r}" for s, r in out.seeds_skipped.items())})
            continue
        tr, dr = sp.outcome_rows(data, out, cfg)
        task_rows += tr
        delta_rows += dr
        n_run += 1
        u = next(r for r in dr if r["metric"] == "uno_c")
        print(f"  done {data.cohort} {data.endpoint} [{data.eligibility}] n={data.audit['n_valid']} events={data.audit['n_events']} "
              f"dUnoC={u['delta_mean']:+.4f} CI[{u['ci_low']:+.4f},{u['ci_high']:+.4f}] ({time_mod.time() - t0:.0f}s)", flush=True)

    audit_ok = sp.split_audit_ok(split_rows)
    write_csv(out_dir / "split_audit.csv", sp.SPLIT_FIELDS, split_rows)
    write_csv(out_dir / "predictions.csv", sp.PRED_FIELDS, pred_rows)
    if not audit_ok:
        raise sp.SurvivalProtocolError("split audit failed: Full/EAF splits differ, patients overlap, or a train-only flag is false (see split_audit.csv)")
    write_csv(out_dir / "survival_audit.csv", sp.AUDIT_FIELDS, audits)
    write_csv(out_dir / "task_results.csv", sp.TASK_FIELDS, task_rows)
    write_csv(out_dir / "paired_deltas.csv", sp.DELTA_FIELDS, delta_rows)
    write_csv(out_dir / "exclusions.csv", sp.EXCLUSION_FIELDS, exclusions)
    write_csv(out_dir / "metrics_per_fold.csv", sp.FOLD_METRIC_FIELDS, fold_rows)

    cfg_path = Path(args.config) if args.config else sp.DEFAULT_CONFIG_PATH
    cache_root = root / "caches" / "wsi_eaf" / cfg.cache_key
    (out_dir / "run_provenance.json").write_text(json.dumps({
        "schema": "eaf.tcga_survival_run.v1", "benchmark_id": cfg.benchmark_id, "git_sha": sp.git_sha(REPO_ROOT), "command": " ".join(sys.argv),
        "seeds": list(cfg.seeds), "n_folds": cfg.n_folds, "n_bootstrap": cfg.n_bootstrap, "bootstrap_seed": cfg.bootstrap_seed,
        "bootstrap": "patient-level, one shared draw per replicate across Full/EAF and seeds, delta averaged over seeds; per-fold train censoring model/tau fixed (not re-estimated)",
        "config_path": str(cfg_path), "config_sha256": sp.file_sha256(cfg_path), "clinical_file": str(clinical), "clinical_sha256": sp.file_sha256(clinical),
        "clinical_provenance_ok": prov_ok, "clinical_provenance": prov_info,
        "cache_roots": {cfg.baseline_name: str(cache_root / cfg.baseline_subdir), cfg.eaf_name: str(cache_root / cfg.eaf_subdir)},
        "metrics_backend": {"per_fold": backend.label, "pooled_and_bootstrap": "numpy (src/wsi_pipeline/tcga_survival.py)",
                            "sksurv_crosscheck_max_abs_diff": backend.max_abs_diff if backend.name == "sksurv" else None,
                            "sksurv_folds_checked": backend.n_checked, "sksurv_fallbacks": backend.fallbacks[:20], "n_sksurv_fallbacks": len(backend.fallbacks)},
        "metrics_convention": ts_metrics.DEFAULT_CONVENTION, "documented_deviations": list(ts_metrics.DOCUMENTED_DEVIATIONS),
        "metrics_validation": valid_info, "tcga_used_for_training": False,
        "protocol": {"tau_quantile": cfg.tau_quantile, "g_floor": cfg.g_floor, "alpha_grid": list(cfg.alpha_grid), "inner_folds": cfg.inner_folds,
                     "ibs_n_points": cfg.ibs_n_points, "ibs_lo_quantile": cfg.ibs_lo_quantile, "min_events_excluded": cfg.min_events_excluded,
                     "min_events_primary": cfg.min_events_primary},
        "timing_s": round(time_mod.time() - t0, 1), "utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2, default=str))

    # written LAST, only on full success
    (out_dir / "RUN_COMPLETE.json").write_text(json.dumps({
        "status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(), "audit_ok": audit_ok,
        "patient_pairing_ok": bool(all(r["full_eaf_same_patients"] is True for r in split_rows)),
        "survival_metrics_validated": bool(valid_ok), "clinical_provenance_ok": bool(prov_ok), "n_cohort_endpoints_run": n_run,
        "n_excluded": len(exclusions), "seeds": list(cfg.seeds), "representation": cfg.eaf_name, "metrics_backend": backend.label,
        "metrics_convention": ts_metrics.DEFAULT_CONVENTION, "documented_deviations": list(ts_metrics.DOCUMENTED_DEVIATIONS)}, indent=2))
    print(f"wrote {out_dir}")


def main(argv: list[str] | None = None) -> int:
    return evaluate(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
