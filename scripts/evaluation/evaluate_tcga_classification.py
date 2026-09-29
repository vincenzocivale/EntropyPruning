#!/usr/bin/env python
"""TCGA classification benchmark `tcga_wsi_v1`: Full (baseline TITAN) vs an EAF representation.

Patient-disjoint grouped CV on the SAME slides (intersection of slides having
embeddings under both representations) and SAME folds. TCGA is downstream
evaluation only -- this script trains nothing but the linear probe on frozen
slide embeddings and never selects EAF configs.

Outputs (new dir, never overwritten):
  $EAF_WSI_ROOT/results/wsi_evaluation/tcga_classification/tcga_wsi_v1/<ts>__<full>_vs_<rep>/
    predictions.csv, metrics_long.csv, paired_deltas.csv, family_summary.csv,
    coverage.csv, skipped_tasks.csv, run_provenance.json

Example:
  python scripts/evaluation/evaluate_tcga_classification.py --representation eaf_keep15 --dry-run
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import tcga_benchmark as tb  # noqa: E402


def _parse_overrides(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        key, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected COHORT=PATH (or *=BASE_DIR), got {item!r}")
        out[key] = Path(path)
    return out


def evaluate(args: argparse.Namespace, *, load_embedding=tb.load_slide_embedding) -> int:
    config = tb.load_tcga_benchmark(args.config)
    data_root = Path(args.data_root or os.environ.get("EAF_WSI_ROOT", ""))
    if not str(data_root):
        raise SystemExit("set --data-root or $EAF_WSI_ROOT")
    labels_root = data_root / config.labels_subdir
    n_folds = args.folds or int(config.defaults["n_folds"])
    seeds = args.seeds or list(config.defaults["seeds"])
    min_pp = int(config.defaults["min_patients_per_class"])
    min_slides = int(config.defaults["min_slides"])
    rep_a, rep_b = args.baseline, args.representation
    if rep_a == rep_b:
        raise SystemExit("--representation must differ from --baseline")

    res_a = tb.resolve_representation_dirs(config, rep_a, data_root / "caches", _parse_overrides(args.cache_override_a))
    res_b = tb.resolve_representation_dirs(config, rep_b, data_root / "caches", _parse_overrides(args.cache_override_b))

    tasks, excluded = tb.split_task_availability(config, labels_root, args.task)
    if args.family:
        excluded = [e for e in excluded if e.family in args.family]
        tasks = [t for t in tasks if t.family in args.family]

    print(f"benchmark={config.benchmark_id} baseline={rep_a} eaf={rep_b} folds={n_folds} seeds={seeds}")
    print(f"tasks discoverable: {len(tasks)}; excluded: {len(excluded)}")
    for e in excluded:
        print(f"  EXCLUDED {e.task_id} [{e.family}]: {e.reason}")

    plans = []
    skipped: list[dict] = [{"task_id": e.task_id, "family": e.family, "status": "excluded", "reason": e.reason} for e in excluded]
    coverage: list[dict] = []
    for t in tasks:
        labeled = tb.read_task_labels(t, labels_root)
        paired = tb.pair_slides(
            labeled,
            lambda c, s: tb.slide_available(res_a(c), s),
            lambda c, s: tb.slide_available(res_b(c), s),
        )
        reason = None
        if paired.n_with_a == 0 or paired.n_with_b == 0:
            missing = rep_a if paired.n_with_a == 0 else rep_b
            reason = f"representation_cache_missing: no embeddings for {missing} ({[str(res_a(c) if missing == rep_a else res_b(c)) for c in t.cohorts]})"
        else:
            reason = tb.check_class_counts(paired.labels, paired.patients, min_patients_per_class=min_pp,
                                           min_slides=min_slides, n_folds=n_folds)
        cov = {"task_id": t.task_id, "family": t.family, "representation_a": rep_a, "representation_b": rep_b,
               "n_labeled": paired.n_labeled, "n_with_a": paired.n_with_a, "n_with_b": paired.n_with_b,
               "n_paired": len(paired.labels), "n_dropped_a_only": len(paired.dropped_a_only),
               "n_dropped_b_only": len(paired.dropped_b_only), "n_patients": len(set(paired.patients)),
               "status": "skipped" if reason else "ready", "reason": reason or ""}
        coverage.append(cov)
        if reason:
            skipped.append({"task_id": t.task_id, "family": t.family, "status": "skipped", "reason": reason})
        else:
            plans.append((t, paired))
        print(f"  {'SKIP ' if reason else 'READY'} {t.task_id:28s} [{t.family}] labeled={paired.n_labeled} "
              f"{rep_a}={paired.n_with_a} {rep_b}={paired.n_with_b} paired={len(paired.labels)} "
              f"patients={len(set(paired.patients))} pos={int(paired.labels.sum())}"
              f"{'  -> ' + reason if reason else ''}")

    if args.dry_run:
        print(f"dry-run: {len(plans)} task(s) would run, {len(skipped)} excluded/skipped. Nothing written.")
        return 0
    if not plans:
        print("error: no runnable task (see reasons above)", file=sys.stderr)
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = tb.new_result_dir(data_root, config.benchmark_id, f"{rep_a}_vs_{rep_b}", ts)

    pred_rows: list[dict] = []
    for t, paired in plans:
        X = {}
        for name, res in ((rep_a, res_a), (rep_b, res_b)):
            embs = [load_embedding(res(c), s) for c, s in paired.slide_keys]
            if any(e is None for e in embs):
                raise SystemExit(f"{t.task_id}: embedding for {name} vanished/corrupt after pairing")
            X[name] = np.stack(embs)
        for seed in seeds:
            # one split per (task, seed), shared by both representations
            folds = tb.make_group_folds(paired.labels, paired.patients, n_folds=n_folds, seed=seed)
            for name in (rep_a, rep_b):
                scores, fold_ix = tb.cross_validated_scores(X[name], paired.labels, folds, seed=seed)
                pred_rows += tb.prediction_rows(t, name, seed, paired, scores, fold_ix)
        print(f"  done {t.task_id}")

    metrics = tb.metric_rows_from_predictions(pred_rows)
    deltas = tb.paired_delta_rows(pred_rows, rep_a, rep_b, n_bootstrap=args.n_bootstrap)
    family = tb.family_summary_rows(deltas, config.families, skipped)

    tb.write_csv(out_dir / "predictions.csv", tb.PREDICTION_FIELDS, pred_rows)
    tb.write_csv(out_dir / "metrics_long.csv", tb.METRIC_FIELDS, metrics)
    tb.write_csv(out_dir / "paired_deltas.csv", tb.DELTA_FIELDS, deltas)
    tb.write_csv(out_dir / "family_summary.csv", tb.FAMILY_FIELDS, family)
    tb.write_csv(out_dir / "coverage.csv", tb.COVERAGE_FIELDS, coverage)
    tb.write_csv(out_dir / "skipped_tasks.csv", ("task_id", "family", "status", "reason"), skipped)

    from src.wsi_pipeline.result_schema import RunProvenance

    RunProvenance.build_minimal(
        repo_root=REPO_ROOT, benchmark_id=config.benchmark_id, task_id="*", representation_id=f"{rep_a}_vs_{rep_b}",
        evaluator="tcga_classification_grouped_cv", classifier_spec={"name": config.defaults["classifier"]},
        command=" ".join(sys.argv),
        config={"n_folds": n_folds, "seeds": seeds, "n_bootstrap": args.n_bootstrap, "bootstrap_unit": "patient",
                "tcga_used_for_training": False, "n_tasks_run": len(plans), "n_tasks_skipped_or_excluded": len(skipped)},
    ).write(out_dir)
    print(f"wrote {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--representation", required=True, help="EAF representation: eaf_keep20|eaf_keep15|eaf_keep10 (see tcga_benchmark.toml)")
    p.add_argument("--baseline", default="full")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--task", action="append", help="task name or task_id; repeatable")
    p.add_argument("--family", action="append", choices=("morphology", "molecular", "clinicopathological"))
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--cache-override-a", action="append", default=[], metavar="COHORT=PATH", help="baseline cache dir override ('*=BASE' = base with per-cohort subdirs)")
    p.add_argument("--cache-override-b", action="append", default=[], metavar="COHORT=PATH", help="EAF cache dir override")
    p.add_argument("--dry-run", action="store_true", help="discover tasks/slides, print plan, train nothing, write nothing")
    return p


def main(argv: list[str] | None = None) -> int:
    return evaluate(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
