#!/usr/bin/env python
"""External validation benchmark `external_v1_paper`: TCGA train ONLY -> CPTAC test ONLY, Full vs EAF.

Primary: EAGLE-style 5-fold MLP ensemble trained on TCGA (fold-train scaler, TCGA-val early stopping),
CPTAC used only at inference, probabilities averaged over the 5 models, one metric on CPTAC, repeated
over head seeds. Secondary: strict logistic regression. Patient(case)-clustered paired bootstrap with one
shared CPTAC resample per replicate. No CPTAC-based tuning, selection or task inclusion, ever.

Outputs (new dir, never overwritten):
  $EAF_WSI_ROOT/results/wsi_evaluation/tcga_cptac_external/external_v1_paper/<UTC-ts>__full_vs_<rep>/
    predictions.csv task_results.csv paired_deltas.csv macro_summary.csv exclusions.csv coverage.csv
    external_split_audit.csv run_provenance.json  RUN_COMPLETE.json (LAST, success only) | RUN_ABORTED.json

Examples:
  python scripts/evaluation/evaluate_tcga_cptac_external.py --dry-run
  python scripts/evaluation/evaluate_tcga_cptac_external.py --representation eaf_keep15 --device cuda
  # no training: re-derive macro_summary.csv with the joint cohort-patient bootstrap from a COMPLETE run
  python scripts/evaluation/evaluate_tcga_cptac_external.py --recompute-summary <RUN_DIR> --out-run-dir <NEW_DIR>

Macro / biological-group CIs use a JOINT cohort-patient bootstrap (one patient resample per CPTAC cohort per
replicate, shared by all tasks of the cohort, Full/EAF, seeds and classifiers). Task-level paired CIs are unchanged.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import external_benchmark as eb  # noqa: E402
from src.wsi_pipeline import tcga_benchmark as tb  # noqa: E402


def _parse_overrides(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        key, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected COHORT=PATH (or *=BASE_DIR), got {item!r}")
        out[key] = Path(path)
    return out


def build_plans(args, cfg, data_root: Path):
    cfg = eb.apply_label_source(cfg, getattr(args, "tcga_label_source", None))
    rep_a, rep_b = args.baseline, args.representation
    res_a = eb.resolve_cache_dirs(cfg, rep_a, data_root / "caches", _parse_overrides(args.cache_override_a))
    res_b = eb.resolve_cache_dirs(cfg, rep_b, data_root / "caches", _parse_overrides(args.cache_override_b))
    labels_root = data_root / cfg.labels_subdir
    harmonized_root = data_root / cfg.harmonized_labels_subdir
    manifest_dir = data_root / cfg.cptac_manifest_subdir
    tasks = list(cfg.tasks)
    if args.tasks:
        unknown = set(args.tasks) - {t.task_id for t in tasks}
        if unknown:
            raise SystemExit(f"unknown task id(s): {sorted(unknown)}")
        tasks = [t for t in tasks if t.task_id in set(args.tasks)]
    plans = [eb.plan_task(t, cfg, labels_root=labels_root, manifest_dir=manifest_dir,
                          has_a=lambda c, s: eb.slide_file_exists(res_a(c), s),
                          has_b=lambda c, s: eb.slide_file_exists(res_b(c), s),
                          allow_unverified_labels=args.allow_unverified_labels,
                          harmonized_root=harmonized_root) for t in tasks]
    return plans, res_a, res_b


def _print_plan(plan: eb.TaskPlan, rep_a: str, rep_b: str) -> None:
    t = plan.task
    print(f"{t.task_id}  [{t.biological_group}] train={t.train_cohorts_str} test={t.test_cohort} "
          f"status={t.status} label_equivalence={t.label_equivalence} tcga_label_source={t.tcga_label_source}")
    for name, s in (("train", plan.train), ("test ", plan.test)):
        pat = len(set(s.patients.tolist()))
        neg, pos = s.patient_class_counts()
        fneg, fpos = s.patient_class_counts(s.labeled_a_y, s.labeled_a_patients)
        print(f"   {name}: labeled_slides={s.n_labeled} labeled_patients={s.n_labeled_patients} | "
              f"{rep_a}_slides={s.n_with_a} (patients neg/pos={fneg}/{fpos}) {rep_b}_slides={s.n_with_b} | "
              f"PAIRED slides={len(s.keys)} patients={pat} class_patients neg/pos={neg}/{pos} "
              f"class_slides neg/pos={int((s.y == 0).sum())}/{int((s.y == 1).sum())}")
    print(f"   -> {'ELIGIBLE' if plan.eligible else 'EXCLUDED: ' + plan.reason}")


def _tri(v: str | None):
    return None if v is None else v.strip().lower() in ("1", "true", "yes")


def recompute(args: argparse.Namespace) -> int:
    if not args.out_run_dir:
        raise SystemExit("--recompute-summary requires --out-run-dir")
    cfg = eb.load_config(args.config)
    try:
        done = eb.recompute_summary(
            args.recompute_summary, args.out_run_dir, cfg, reason=args.recompute_reason or eb.DEFAULT_RECOMPUTE_REASON,
            label_equivalence_ok=_tri(args.label_equivalence_ok), command=" ".join(sys.argv), n_bootstrap=args.n_bootstrap)
    except eb.ExternalBenchmarkError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {args.out_run_dir} joint_bootstrap_ok={done['joint_bootstrap_ok']} "
          f"label_equivalence_ok={done['label_equivalence_ok']}")
    return 0


def evaluate(args: argparse.Namespace, *, load_embedding=tb.load_slide_embedding, head_fit=None) -> int:
    if getattr(args, "recompute_summary", None):
        return recompute(args)
    cfg = eb.apply_label_source(eb.load_config(args.config), args.tcga_label_source)
    data_root = Path(args.data_root or os.environ.get("EAF_WSI_ROOT", ""))
    if not str(data_root):
        raise SystemExit("set --data-root or $EAF_WSI_ROOT")
    if args.baseline == args.representation:
        raise SystemExit("--representation must differ from --baseline")
    seeds = list(args.seeds or cfg.seeds)
    n_boot = args.n_bootstrap or cfg.n_bootstrap
    classifiers = list(args.classifiers or cfg.classifiers)
    plans, res_a, res_b = build_plans(args, cfg, data_root)
    rep_a, rep_b = args.baseline, args.representation
    print(f"benchmark={cfg.benchmark_id} baseline={rep_a} eaf={rep_b} seeds={seeds} n_bootstrap={n_boot} "
          f"classifiers={classifiers} config_sha256={cfg.config_sha256[:16]}")
    for p in plans:
        _print_plan(p, rep_a, rep_b)
    exclusions = [{"task_id": p.task.task_id, "reason": p.reason, "label_equivalence": p.task.label_equivalence,
                   "equivalence_caveat": p.task.equivalence_caveat, "tcga_label_source": p.task.tcga_label_source} for p in plans if not p.eligible]
    coverage = [r for p in plans for r in eb.coverage_rows(p, rep_a, rep_b)]
    runnable = [p for p in plans if p.eligible]
    if args.dry_run:
        print(f"dry-run: {len(runnable)} task(s) would run, {len(exclusions)} excluded. Nothing written.")
        return 0
    if not runnable:
        print("error: no runnable task (see reasons above)", file=sys.stderr)
        return 2
    if "mlp" in classifiers and head_fit is None:
        head_fit = eb.default_head_fit(args.device)
    out_base = Path(args.out_root) if args.out_root else eb.default_out_base(data_root)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = eb.new_run_dir(out_base, cfg.benchmark_id, f"{rep_a}_vs_{rep_b}", ts)
    eb.execute_run(cfg, runnable, exclusions, coverage, out_dir=out_dir, rep_a=rep_a, rep_b=rep_b, classifiers=classifiers,
                   seeds=seeds, n_bootstrap=n_boot, res_a=res_a, res_b=res_b, load_embedding=load_embedding,
                   head_fit=head_fit, command=" ".join(sys.argv), allow_unverified_labels=args.allow_unverified_labels,
                   label_equivalence_ok=_tri(args.label_equivalence_ok), harmonized_root=data_root / cfg.harmonized_labels_subdir)
    print(f"wrote {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--representation", default="eaf_keep15", help="EAF representation (config [representations.*])")
    p.add_argument("--baseline", default="full")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--out-root", type=Path, default=None,
                   help="base dir replacing $EAF_WSI_ROOT/results/wsi_evaluation/tcga_cptac_external (smoke tests)")
    p.add_argument("--tasks", nargs="+", default=None, help="task_id(s) to restrict to")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--n-bootstrap", type=int, default=None)
    p.add_argument("--classifiers", nargs="+", choices=("mlp", "logreg"), default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true", help="print the per-task plan, write nothing")
    p.add_argument("--tcga-label-source", choices=eb.VALID_LABEL_SOURCES, default=None,
                   help="override the frozen per-task `tcga_label_source` of the config for ALL tasks: `standard` = existing TCGA "
                        "labels (old run reproducible), `cptac_harmonized` = CPTAC-definition labels under "
                        "datasets/downstream/wsi_level/tcga_v1_cptac_harmonized; default = value in the config")
    p.add_argument("--allow-unverified-labels", action="store_true",
                   help="SMOKE ONLY: run tasks whose label_equivalence is still pending_audit (recorded in provenance)")
    p.add_argument("--recompute-summary", type=Path, default=None, metavar="RUN_DIR",
                   help="NO training: recompute paired_deltas/macro_summary (joint bootstrap) from a COMPLETE run into --out-run-dir")
    p.add_argument("--out-run-dir", type=Path, default=None, help="new run dir for --recompute-summary (must not exist)")
    p.add_argument("--recompute-reason", default=None, help="text recorded in run_provenance.json (recompute mode)")
    p.add_argument("--label-equivalence-ok", default=None, choices=("true", "false"),
                   help="value supplied by the orchestrator, recorded in RUN_COMPLETE.json; never inferred (default null)")
    p.add_argument("--cache-override-a", "--cache-override-full", action="append", default=[], metavar="COHORT=PATH",
                   help="baseline (Full) cache dir override ('*=BASE' = base with per-cohort subdirs)")
    p.add_argument("--cache-override-b", "--cache-override-eaf", action="append", default=[], metavar="COHORT=PATH",
                   help="EAF cache dir override")
    return p


def main(argv: list[str] | None = None) -> int:
    return evaluate(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
