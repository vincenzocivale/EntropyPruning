#!/usr/bin/env python
"""Frozen PathoBench panel `pathobench_panel_v1`: Full vs EAF (keep15) on the OFFICIAL PathoBench splits.

Frozen panel (configs/registry/pathobench_panel.toml, fixed before any performance was seen):
  morphology            BRACS slidelevel_coarse, slidelevel_fine
  molecular             Mut-Het-RCC BAP1/PBRM1/SETD2, SURGEN braf/mmr/ras, Valentino msi / molecular_subtype
  progression_outcome   UCLA Lung progression_regression, SURGEN died_within_5_years
  survival              SURGEN OS   (delegated to src/wsi_pipeline/pathobench_survival.run_survival_task)
There is no grading task in the official split set. CPTAC / DHMC / PANDA are not part of this tranche.

Protocol: official k=all.tsv folds only; strict linear probe (train-only scaler, balanced logistic regression);
PRIMARY = pooled out-of-fold (k-fold) / per-case mean over held-out folds (Monte Carlo) scores per case; secondary =
mean over folds; case-clustered paired bootstrap with ONE shared case draw for Full and EAF; delta = EAF - Full.
A task whose EAF/Full cache covers < 98% of its split, or whose labels fail the frozen eligibility thresholds, is
written to exclusions.csv (Full-only results are NOT produced as panel results).

Outputs (new dir, never overwritten):
  $EAF_WSI_ROOT/results/wsi_evaluation/pathobench_panel/pathobench_panel_v1/<UTC-ts>__full_vs_eaf_keep15/
    panel_manifest.csv pathobench_audit.csv task_results.csv paired_deltas.csv family_summary.csv exclusions.csv
    split_audit.csv predictions.csv run_provenance.json  RUN_COMPLETE.json (LAST, success only) | RUN_ABORTED.json

Examples:
  python scripts/evaluation/evaluate_pathobench_panel.py --dry-run
  python scripts/evaluation/evaluate_pathobench_panel.py            # full frozen panel, 2000 bootstrap replicates
  python scripts/evaluation/evaluate_pathobench_panel.py --tasks bracs/slidelevel_coarse --n-bootstrap 200 --out-root /tmp/x
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import pathobench_panel as pp  # noqa: E402


def _parse_overrides(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        key, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected DATASET=PATH (or *=BASE_DIR with <cache_key> sub-dirs), got {item!r}")
        out[key] = Path(path)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--out-root", type=Path, default=None,
                   help="base dir replacing $EAF_WSI_ROOT/results/wsi_evaluation/pathobench_panel (tests / smoke runs)")
    p.add_argument("--tasks", nargs="+", default=None, help="task ids (<dataset>/<task>), split task names or registry ids")
    p.add_argument("--families", nargs="+", default=None, help="restrict to families (morphology molecular progression_outcome survival)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="seeds passed to the survival evaluator only")
    p.add_argument("--n-bootstrap", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="print the per-task plan (split semantics, counts, coverage, eligibility, readiness); write nothing")
    p.add_argument("--cache-override-full", action="append", default=[], metavar="DATASET=PATH", help="Full cache dir override ('*=BASE' = base with <cache_key> sub-dirs)")
    p.add_argument("--cache-override-eaf", action="append", default=[], metavar="DATASET=PATH", help="EAF cache dir override")
    return p


def main(argv: list[str] | None = None, *, survival_runner=None, load_embedding=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = pp.load_panel_config(args.config)
    data_root = Path(args.data_root or os.environ.get("EAF_WSI_ROOT", ""))
    if not str(data_root):
        raise SystemExit("set --data-root or $EAF_WSI_ROOT")
    try:
        tasks = pp.select_tasks(cfg, args.tasks, args.families)
    except pp.PanelError as exc:
        raise SystemExit(f"error: {exc}")
    a, b = cfg.rep_names
    res = pp.resolve_rep_dirs(cfg, data_root / "caches", {a: _parse_overrides(args.cache_override_full), b: _parse_overrides(args.cache_override_eaf)})
    seeds = list(args.seeds or cfg.survival_seeds)
    n_boot = args.n_bootstrap or cfg.n_bootstrap
    plans = pp.plan_all(cfg, tasks, data_root, res)
    print(f"panel={cfg.panel_id} baseline={a} eaf={b} seeds(survival)={seeds} n_bootstrap={n_boot} config_sha256={cfg.config_sha256[:16]}")
    print("note: no grading task exists in the official split set; CPTAC/DHMC/PANDA are not in this tranche")
    for pl in plans:
        print(pp.format_plan(pl, cfg))
    runner = survival_runner if survival_runner is not None else pp.load_survival_runner()
    n_ready = sum(1 for p in plans if p.ready and not (p.task.is_survival and runner is None))
    if args.dry_run:
        if any(p.task.is_survival for p in plans):
            print(f"survival evaluator available: {runner is not None}")
        print(f"dry-run: {n_ready} task(s) would run, {len(plans) - n_ready} excluded. Nothing written.")
        return 0
    if n_ready == 0:
        print("error: no runnable task (see reasons above); nothing written", file=sys.stderr)
        return 2
    out_base = Path(args.out_root) if args.out_root else pp.default_out_base(data_root)
    out_dir = pp.new_run_dir(out_base, cfg)
    kw = {"load_embedding": load_embedding} if load_embedding is not None else {}
    pp.execute_panel(cfg, plans, out_dir=out_dir, data_root=data_root, res=res, n_bootstrap=n_boot, seeds=seeds,
                     survival_runner=runner, command=" ".join(sys.argv), **kw)
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
