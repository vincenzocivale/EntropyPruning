#!/usr/bin/env python
"""TCGA patient-level survival evaluation (OS / PFI): Full vs EAF, paired.

Downstream EVALUATION ONLY -- TCGA is never used for EAF training or selection.

Inputs
------
* Slide embeddings: ``$EAF_WSI_ROOT/caches/wsi_eaf/<cache_key>/<cache_subdir>/<cohort>/<slide_id>.{npyd,h5}``
  with representation -> cache_subdir resolved from ``configs/registry/tcga_benchmark.toml``
  (``[representations.*]``; built-in defaults identical to that file are used if it is absent):
  full=titan, eaf_keep20=src01_keep20, eaf_keep15=src01_keep15, eaf_keep10=src01_keep10.
* Clinical survival table (REAL data only, never synthesised), first match wins:
  1. ``--clinical-file`` (CSV/TSV; TCGA-CDR style: ``bcr_patient_barcode,type,OS,OS.time,PFI,PFI.time``,
     or ``patient_id,OS_time,OS_event,PFI_time,PFI_event``; ``type`` column filters the cohort);
  2. ``<labels-root>/<cohort>/labels/survival.csv`` (same columns).
  Times are in days; event 1 = event observed, 0 = censored.

Outputs (new directory ``$EAF_WSI_ROOT/results/wsi_evaluation/tcga_survival_v1/<run_id>/``)
  predictions.csv, metrics_long.csv, paired_deltas.csv, skipped.csv, run.json.

Use ``--dry-run`` to print data availability / would-be skips without fitting or writing.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time as time_mod
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline import tcga_survival as ts  # noqa: E402

BENCHMARK_ID = "tcga_survival_v1"
DEFAULT_COHORTS = ("TCGA-BRCA", "TCGA-COAD", "TCGA-READ", "TCGA-STAD", "TCGA-LUAD", "TCGA-LUSC")
DEFAULT_REPRESENTATIONS = ("full", "eaf_keep20", "eaf_keep15", "eaf_keep10")
# Identical to configs/registry/tcga_benchmark.toml [representations.*]; used only if that file is unreadable.
BUILTIN_REPRESENTATIONS = {"full": "titan", "eaf_keep20": "src01_keep20", "eaf_keep15": "src01_keep15", "eaf_keep10": "src01_keep10"}
BUILTIN_CACHE_KEY = "tcga_v1"


def load_representation_map(config: Path) -> tuple[dict[str, str], str]:
    try:
        try:
            import tomllib
        except ModuleNotFoundError:  # py<3.11
            import tomli as tomllib  # type: ignore
        data = tomllib.loads(config.read_text(encoding="utf-8"))
        reps = {name: spec["cache_subdir"] for name, spec in data["representations"].items()}
        return reps, str(data.get("benchmark", {}).get("cache_key", BUILTIN_CACHE_KEY))
    except Exception:
        return dict(BUILTIN_REPRESENTATIONS), BUILTIN_CACHE_KEY


def list_cache_slides(cohort_dir: Path) -> list[str]:
    if not cohort_dir.is_dir():
        return []
    ids = {p.name.removesuffix(".npyd").removesuffix(".h5") for p in cohort_dir.iterdir()
           if p.name.endswith((".npyd", ".h5")) and p.name.startswith("TCGA-")}
    return sorted(s for s in ids if ts.is_tumour_slide(s))


def load_embedding(cohort_dir: Path, slide_id: str) -> np.ndarray | None:
    from src.wsi_pipeline.io import read_wsi_output_record
    from src.wsi_pipeline.numpy_store import preferred_path

    path = preferred_path(cohort_dir / f"{slide_id}.h5")
    if not path.exists():
        return None
    return np.asarray(read_wsi_output_record(path).slide_embedding, dtype=np.float32).reshape(-1)


def find_clinical(cohort: str, clinical_file: Path | None, labels_root: Path) -> Path | None:
    if clinical_file is not None:
        return clinical_file if clinical_file.is_file() else None
    cand = labels_root / cohort / "labels" / "survival.csv"
    return cand if cand.is_file() else None


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


SKIPPED_FIELDS = ["cohort", "endpoint", "representation", "scope", "reason", "detail"]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True).strip()
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=None, help="Defaults to $EAF_WSI_ROOT")
    p.add_argument("--labels-root", type=Path, default=None, help="Default <data-root>/datasets/downstream/wsi_level")
    p.add_argument("--benchmark-config", type=Path, default=Path(__file__).resolve().parents[2] / "configs/registry/tcga_benchmark.toml")
    p.add_argument("--clinical-file", type=Path, default=None, help="TCGA-CDR-style CSV/TSV (see module doc)")
    p.add_argument("--cohorts", nargs="+", default=list(DEFAULT_COHORTS))
    p.add_argument("--endpoints", nargs="+", default=list(ts.ENDPOINTS), choices=list(ts.ENDPOINTS))
    p.add_argument("--representations", nargs="+", default=list(DEFAULT_REPRESENTATIONS))
    p.add_argument("--baseline", default="full")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--min-events", type=int, default=ts.MIN_EVENTS_DEFAULT)
    p.add_argument("--min-usable-folds", type=int, default=ts.MIN_USABLE_FOLDS_DEFAULT)
    p.add_argument("--alpha", type=float, default=None, help="Fixed Cox L2 penalty; default: inner-CV selection on the training fold")
    p.add_argument("--alpha-grid", type=float, nargs="+", default=list(ts.ALPHA_GRID_DEFAULT))
    p.add_argument("--tau", type=float, default=None, help="Uno/IBS horizon in days (default: --tau-quantile of observed follow-up per cohort/endpoint)")
    p.add_argument("--tau-quantile", type=float, default=ts.TAU_QUANTILE_DEFAULT)
    p.add_argument("--output-dir", type=Path, default=None, help="Default <data-root>/results/wsi_evaluation/tcga_survival_v1/<run-id>")
    p.add_argument("--run-id", default=None)
    p.add_argument("--dry-run", action="store_true", help="Report availability and would-be skips; fit nothing, write nothing")
    args = p.parse_args(argv)

    root = args.data_root or (Path(os.environ["EAF_WSI_ROOT"]) if os.environ.get("EAF_WSI_ROOT") else None)
    if root is None:
        raise SystemExit("Pass --data-root or set EAF_WSI_ROOT")
    root = Path(root).expanduser().resolve()
    labels_root = args.labels_root or root / "datasets" / "downstream" / "wsi_level"
    rep_map, cache_key = load_representation_map(args.benchmark_config)
    unknown = [r for r in args.representations if r not in rep_map]
    if unknown:
        raise SystemExit(f"unknown representation(s) {unknown}; available: {sorted(rep_map)}")
    if args.baseline not in args.representations:
        raise SystemExit("--baseline must be one of --representations")
    cache_root = root / "caches" / "wsi_eaf" / cache_key

    all_pred: list[dict] = []
    all_metrics: list[dict] = []
    all_deltas: list[dict] = []
    all_skipped: list[dict] = []
    availability: list[dict] = []

    for cohort in args.cohorts:
        clinical_path = find_clinical(cohort, args.clinical_file, labels_root)
        rows = fieldnames = None
        if clinical_path is not None:
            rows, fieldnames = ts.read_clinical_table(clinical_path, cohort=cohort)
        # slide inventory per representation (directory listing only)
        slides = {rep: list_cache_slides(cache_root / rep_map[rep] / cohort) for rep in args.representations}
        present = [r for r in args.representations if slides[r]]
        common = sorted(set.intersection(*(set(slides[r]) for r in present))) if present else []
        patients_slides: dict[str, list[str]] = {}
        for sid in common:
            patients_slides.setdefault(ts.tcga_patient_id(sid), []).append(sid)

        for endpoint in args.endpoints:
            def skip(reason, detail="", representation="", scope="cohort_endpoint"):
                all_skipped.append({"cohort": cohort, "endpoint": endpoint, "representation": representation, "scope": scope, "reason": reason, "detail": detail})

            info = {"cohort": cohort, "endpoint": endpoint, "clinical_file": str(clinical_path) if clinical_path else "",
                    "reps_with_embeddings": present, "n_common_slides": len(common), "n_patients_embedded": len(patients_slides),
                    "n_patients_labeled": 0, "n_patients_evaluable": 0, "n_events": 0, "status": "", "reason": ""}
            for rep in args.representations:
                if rep not in present:
                    skip(ts.SKIP_EMBEDDINGS_MISSING, f"no slide embeddings under {cache_root / rep_map[rep] / cohort}", rep, "representation")
            eaf_present = [r for r in present if r != args.baseline]
            if clinical_path is None:
                skip(ts.SKIP_CLINICAL_MISSING, f"no clinical survival table (looked for --clinical-file / {labels_root / cohort / 'labels' / 'survival.csv'})")
                info.update(status="skipped", reason=ts.SKIP_CLINICAL_MISSING)
                availability.append(info)
                continue
            clean, why = ts.load_endpoint_from_rows(rows, fieldnames, endpoint)
            if clean is None:
                skip(why, f"file={clinical_path} columns={fieldnames}")
                info.update(status="skipped", reason=why)
                availability.append(info)
                continue
            info["n_patients_labeled"] = len(clean.patient_ids)
            info["dropped"] = clean.dropped
            if args.baseline not in present or not eaf_present:
                skip(ts.SKIP_EMBEDDINGS_MISSING, f"need baseline {args.baseline!r} and >=1 EAF representation; present={present}")
                info.update(status="skipped", reason=ts.SKIP_EMBEDDINGS_MISSING)
                availability.append(info)
                continue
            keep = [i for i, pid in enumerate(clean.patient_ids) if pid in patients_slides]
            if not keep:
                skip(ts.SKIP_NO_COMMON_PATIENTS, "no labeled patient has embeddings in every available representation")
                info.update(status="skipped", reason=ts.SKIP_NO_COMMON_PATIENTS)
                availability.append(info)
                continue
            pids = [clean.patient_ids[i] for i in keep]
            time_arr, event_arr = clean.time[keep], clean.event[keep]
            info.update(n_patients_evaluable=len(pids), n_events=int(event_arr.sum()))
            folds = ts.make_patient_folds(pids, event_arr, n_folds=args.folds, seed=args.seed)
            reason, detail = ts.precheck_endpoint(event_arr, folds, args.folds, min_events=args.min_events, min_usable_folds=args.min_usable_folds)
            if reason:
                skip(reason, detail)
                info.update(status="skipped", reason=reason)
                availability.append(info)
                continue
            info.update(status="dry_run_ok" if args.dry_run else "ok")
            availability.append(info)
            if args.dry_run:
                continue

            features = {}
            n_slides = {pid: len(patients_slides[pid]) for pid in pids}
            for rep in present:
                cdir = cache_root / rep_map[rep] / cohort
                sids = [s for pid in pids for s in patients_slides[pid]]
                emb = np.stack([load_embedding(cdir, s) for s in sids])
                pid_order, X, _ = ts.aggregate_patient_embeddings(sids, emb)
                assert pid_order == pids
                features[rep] = X
            res = ts.evaluate_endpoint(
                cohort, endpoint, pids, time_arr, event_arr, features, baseline=args.baseline, n_slides=n_slides,
                n_folds=args.folds, seed=args.seed, n_bootstrap=args.n_bootstrap, min_events=args.min_events,
                min_usable_folds=args.min_usable_folds, alpha=args.alpha, alpha_grid=args.alpha_grid, tau=args.tau, tau_quantile=args.tau_quantile,
            )
            all_pred += res.predictions
            all_metrics += res.metrics
            all_deltas += res.deltas
            all_skipped += res.skipped
            print(f"[{cohort} {endpoint}] patients={len(pids)} events={int(event_arr.sum())} deltas={len(res.deltas)}", flush=True)

    print(json.dumps(availability, indent=1, default=str))
    if args.dry_run:
        print(f"dry-run: {sum(a['status'] == 'dry_run_ok' for a in availability)} cohort/endpoint(s) runnable, "
              f"{len(all_skipped)} skip record(s); nothing written")
        return 0

    run_id = args.run_id or time_mod.strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or root / "results" / "wsi_evaluation" / BENCHMARK_ID / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(out_dir / "predictions.csv", all_pred)
    write_csv(out_dir / "metrics_long.csv", all_metrics)
    write_csv(out_dir / "paired_deltas.csv", all_deltas)
    write_csv(out_dir / "skipped.csv", all_skipped, SKIPPED_FIELDS)
    (out_dir / "run.json").write_text(json.dumps({
        "benchmark_id": BENCHMARK_ID, "git_commit": git_commit(), "args": {k: str(v) for k, v in vars(args).items()},
        "thresholds": {"min_events": args.min_events, "min_usable_folds": args.min_usable_folds, "min_train_events_fold": ts.MIN_TRAIN_EVENTS_FOLD,
                       "min_test_events_fold": ts.MIN_TEST_EVENTS_FOLD, "g_floor": ts.G_FLOOR, "tau_quantile": args.tau_quantile},
        "representations": {r: rep_map[r] for r in args.representations}, "availability": availability,
    }, indent=1, default=str))
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
