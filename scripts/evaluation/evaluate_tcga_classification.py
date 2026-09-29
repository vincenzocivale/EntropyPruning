#!/usr/bin/env python
"""TCGA classification benchmark `tcga_wsi_v1`: Full (baseline TITAN) vs an EAF representation.

Patient-disjoint grouped CV on the SAME slides (intersection of slides having
embeddings under both representations) and SAME folds. TCGA is downstream
evaluation only -- this script trains nothing but the linear probe on frozen
slide embeddings and never selects EAF configs.

Outputs (new dir, never overwritten):
  $EAF_WSI_ROOT/results/wsi_evaluation/tcga_classification/tcga_wsi_v1/<ts>__<full>_vs_<rep>/
    task_results.csv, paired_deltas.csv, family_summary.csv, exclusions.csv, split_audit.csv,
    predictions.csv, metrics_long.csv, coverage.csv, run_provenance.json,
    RUN_COMPLETE.json (last, only on success) or RUN_ABORTED.json

Example:
  python scripts/evaluation/evaluate_tcga_classification.py --representation eaf_keep15 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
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


def _cohorts_str(cohorts) -> str:
    return "+".join(cohorts)


def evaluate(args: argparse.Namespace, *, load_embedding=tb.load_slide_embedding) -> int:
    config = tb.load_tcga_benchmark(args.config)
    data_root = Path(args.data_root or os.environ.get("EAF_WSI_ROOT", ""))
    if not str(data_root):
        raise SystemExit("set --data-root or $EAF_WSI_ROOT")
    labels_root = data_root / config.labels_subdir
    n_folds = args.folds or int(config.defaults["n_folds"])
    seeds = args.seeds or list(config.defaults["seeds"])
    n_bootstrap = args.n_bootstrap or int(config.defaults.get("n_bootstrap", 2000))
    rep_a, rep_b = args.baseline, args.representation
    if rep_a == rep_b:
        raise SystemExit("--representation must differ from --baseline")

    res_a = tb.resolve_representation_dirs(config, rep_a, data_root / "caches", _parse_overrides(args.cache_override_a))
    res_b = tb.resolve_representation_dirs(config, rep_b, data_root / "caches", _parse_overrides(args.cache_override_b))

    tasks, excluded = tb.split_task_availability(config, labels_root, args.task)
    if args.family:
        excluded = [e for e in excluded if e.family in args.family]
        tasks = [t for t in tasks if t.family in args.family]

    print(f"benchmark={config.benchmark_id} baseline={rep_a} eaf={rep_b} folds={n_folds} seeds={seeds} n_bootstrap={n_bootstrap}")
    print(f"tasks discoverable: {len(tasks)}; excluded: {len(excluded)}")
    exclusions: list[dict] = []
    for e in excluded:
        print(f"  EXCLUDED {e.task_id} [{e.family}]: {e.reason}")
        exclusions.append({"task_id": e.task_id, "family": e.family, "cohorts": _cohorts_str(e.cohorts), "n_patients": "",
                           "n_minority_patients": "", "reason": e.reason})

    plans = []   # (task, paired, eligibility)
    coverage: list[dict] = []
    for t in tasks:
        labeled = tb.read_task_labels(t, labels_root)
        paired = tb.pair_slides(
            labeled,
            lambda c, s: tb.slide_available(res_a(c), s),
            lambda c, s: tb.slide_available(res_b(c), s),
        )
        elig = None
        reason = None
        if paired.n_with_a == 0 or paired.n_with_b == 0:
            missing = rep_a if paired.n_with_a == 0 else rep_b
            reason = f"representation_cache_missing: no embeddings for {missing} ({[str(res_a(c) if missing == rep_a else res_b(c)) for c in t.cohorts]})"
            n_pat = len(set(paired.patients.tolist()))
            n_min = ""
        else:
            elig = tb.classify_eligibility(paired.labels, paired.patients)
            n_pat, n_min = elig.n_patients, elig.n_minority_patients
            if elig.status == "excluded":
                reason = elig.reason
        cov = {"task_id": t.task_id, "family": t.family, "representation_a": rep_a, "representation_b": rep_b,
               "n_labeled": paired.n_labeled, "n_with_a": paired.n_with_a, "n_with_b": paired.n_with_b,
               "n_paired": len(paired.labels), "n_dropped_a_only": len(paired.dropped_a_only),
               "n_dropped_b_only": len(paired.dropped_b_only), "n_patients": n_pat,
               "status": "excluded" if reason else "ready", "reason": reason or ""}
        coverage.append(cov)
        if reason:
            exclusions.append({"task_id": t.task_id, "family": t.family, "cohorts": _cohorts_str(t.cohorts),
                               "n_patients": n_pat, "n_minority_patients": n_min, "reason": reason})
        else:
            plans.append((t, paired, elig))
        cls = "SKIP " if reason else "READY"
        print(f"  {cls} {t.task_id:24s} [{t.family}] class={elig.status if elig else 'n/a':19s} labeled={paired.n_labeled} "
              f"{rep_a}={paired.n_with_a} {rep_b}={paired.n_with_b} paired={len(paired.labels)} "
              f"patients={n_pat} minority_patients={n_min} pos_slides={int(paired.labels.sum())}"
              f"{'  -> ' + reason if reason else ''}")

    n_primary = sum(1 for _, _, e in plans if e.status == "primary")
    n_low = len(plans) - n_primary
    if args.dry_run:
        print(f"dry-run: {len(plans)} task(s) would run (primary={n_primary}, secondary_low_power={n_low}), "
              f"{len(exclusions)} excluded. Nothing written.")
        return 0
    if not plans:
        print("error: no runnable task (see reasons above)", file=sys.stderr)
        return 2

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = tb.new_result_dir(data_root, config.benchmark_id, f"{rep_a}_vs_{rep_b}", ts)
    try:
        _run(args, config, plans, coverage, exclusions, out_dir, data_root, res_a, res_b, rep_a, rep_b, n_folds, seeds,
             n_bootstrap, load_embedding)
    except BaseException as exc:  # incl. SystemExit; RUN_COMPLETE.json is never written on failure
        (out_dir / "RUN_ABORTED.json").write_text(json.dumps(
            {"status": "aborted", "reason": f"{type(exc).__name__}: {exc}",
             "utc": datetime.now(timezone.utc).isoformat()}, indent=2))
        raise
    return 0


def _run(args, config, plans, coverage, exclusions, out_dir, data_root, res_a, res_b, rep_a, rep_b, n_folds, seeds,
         n_bootstrap, load_embedding) -> None:
    t_start = time.time()
    pred_rows: list[dict] = []
    audit_rows: list[dict] = []
    for t, paired, _ in plans:
        X = {}
        for name, res in ((rep_a, res_a), (rep_b, res_b)):
            embs = [load_embedding(res(c), s) for c, s in paired.slide_keys]
            if any(e is None for e in embs):
                raise SystemExit(f"{t.task_id}: embedding for {name} vanished/corrupt after pairing")
            X[name] = np.stack(embs)
        keys = {rep_a: list(paired.slide_keys), rep_b: list(paired.slide_keys)}
        for seed in seeds:
            # one split per (task, seed), shared by both representations
            folds = tb.make_group_folds(paired.labels, paired.patients, n_folds=n_folds, seed=seed)
            used = {}
            for name in (rep_a, rep_b):
                used[name] = []
                scores, fold_ix = tb.cross_validated_scores(X[name], paired.labels, folds, seed=seed, used=used[name])
                pred_rows += tb.prediction_rows(t, name, seed, paired, scores, fold_ix)
            audit_rows += tb.split_audit_rows(t.task_id, seed, used[rep_a], used[rep_b], keys[rep_a], keys[rep_b])
        print(f"  done {t.task_id} ({time.time() - t_start:.0f}s elapsed)", flush=True)
    train_s = time.time() - t_start

    ok = tb.audit_ok(audit_rows)
    tb.write_csv(out_dir / "split_audit.csv", tb.SPLIT_AUDIT_FIELDS, audit_rows)
    tb.write_csv(out_dir / "predictions.csv", tb.PREDICTION_FIELDS, pred_rows)
    if not ok:
        raise tb.TcgaBenchmarkError("split audit failed: Full/EAF splits differ or patients overlap (see split_audit.csv)")

    meta = {t.task_id: {"family": t.family, "cohorts": _cohorts_str(t.cohorts), "eligibility": e.status} for t, _, e in plans}
    t0 = time.time()
    task_rows, delta_rows, long_rows = tb.repeated_cv_result_rows(pred_rows, rep_a, rep_b, meta, n_bootstrap=n_bootstrap)
    boot_s = time.time() - t0
    family = tb.family_macro_summary_rows(delta_rows)

    tb.write_csv(out_dir / "task_results.csv", tb.TASK_RESULT_FIELDS, task_rows)
    tb.write_csv(out_dir / "paired_deltas.csv", tb.PAIRED_DELTA_FIELDS, delta_rows)
    tb.write_csv(out_dir / "family_summary.csv", tb.FAMILY_SUMMARY_FIELDS, family)
    tb.write_csv(out_dir / "exclusions.csv", tb.EXCLUSION_FIELDS, exclusions)
    tb.write_csv(out_dir / "metrics_long.csv", tb.METRIC_FIELDS, long_rows)
    tb.write_csv(out_dir / "coverage.csv", tb.COVERAGE_FIELDS, coverage)

    cache_roots = {rep: {c: str(res(c)) for t, _, _ in plans for c in t.cohorts} for rep, res in ((rep_a, res_a), (rep_b, res_b))}
    hashes = {rep: tb.registry_checkpoint_hashes(config, rep) for rep in (rep_a, rep_b)}
    (out_dir / "run_provenance.json").write_text(json.dumps({
        "schema": "eaf.tcga_benchmark_run.v2", "benchmark_id": config.benchmark_id, "representation_a": rep_a,
        "representation_b": rep_b, "seeds": seeds, "n_folds": n_folds, "n_bootstrap": n_bootstrap,
        "bootstrap": "patient-clustered, one shared draw per replicate across seeds, delta averaged over seeds",
        "git_sha": tb.git_sha(REPO_ROOT), "command": " ".join(sys.argv), "cache_roots": cache_roots,
        "checkpoint_sha256": hashes, "tcga_used_for_training": False, "n_tasks_run": len(plans),
        "n_tasks_excluded": len(exclusions), "timing_s": {"train_and_predict": round(train_s, 1), "bootstrap": round(boot_s, 1)},
        "utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2))
    print(f"bootstrap {boot_s:.1f}s for {len(plans)} tasks x {len(seeds)} seeds x {n_bootstrap} replicates")

    # written LAST, only on full success
    (out_dir / "RUN_COMPLETE.json").write_text(json.dumps({
        "status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(), "n_tasks_run": len(plans),
        "n_tasks_excluded": len(exclusions), "seeds": seeds, "audit_ok": ok, "representation": rep_b}, indent=2))
    print(f"wrote {out_dir}")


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
    p.add_argument("--n-bootstrap", type=int, default=None, help="default from config (2000)")
    p.add_argument("--cache-override-a", action="append", default=[], metavar="COHORT=PATH", help="baseline cache dir override ('*=BASE' = base with per-cohort subdirs)")
    p.add_argument("--cache-override-b", action="append", default=[], metavar="COHORT=PATH", help="EAF cache dir override")
    p.add_argument("--dry-run", action="store_true", help="discover tasks/slides, print plan, train nothing, write nothing")
    return p


def main(argv: list[str] | None = None) -> int:
    return evaluate(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
