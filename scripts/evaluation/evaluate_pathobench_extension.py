#!/usr/bin/env python
"""Frozen PathoBench EXTENSION `pathobench_extension_v1`: Full vs EAF (keep15) on OFFICIAL PathoBench splits.

CPU-only evaluation of already-built caches (no GPU, no extraction). Same protocol as the closed
`pathobench_panel_v1`; different tasks, run one GROUP at a time:

  valentino_surv   OS_VALENTINO, PFS_VALENTINO              (survival; targets = *_event / *_days columns)
  surgen           braf / mmr / ras / died_within_5_years   (classification) + OS (survival, uncensored -> secondary_exploratory)
  valentino_braf   braf_grading / braf_mmr / braf_tils / braf_synapto / braf_lymphovas_invasion

A task whose Full or EAF cache covers < 98% of its labelled split slides is excluded (`representation_cache_incomplete`);
Full-only results are never produced. Output (new dir, never overwritten):
  $EAF_WSI_ROOT/results/wsi_evaluation/pathobench_extension/pathobench_extension_v1/<group>/<UTC-ts>__full_vs_eaf_keep15/

Examples:
  python scripts/evaluation/evaluate_pathobench_extension.py --group valentino_surv --dry-run
  python scripts/evaluation/evaluate_pathobench_extension.py --group surgen
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import os  # noqa: E402

from src.wsi_pipeline import pathobench_extension as pe  # noqa: E402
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
    p.add_argument("--group", required=True, help="valentino_surv | surgen | valentino_braf")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--out-root", type=Path, default=None, help="base dir replacing $EAF_WSI_ROOT/results/wsi_evaluation/pathobench_extension (tests)")
    p.add_argument("--tasks", nargs="+", default=None, help="task ids (<dataset>/<task>), split task names or registry ids within the group")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="seeds passed to the survival evaluator only")
    p.add_argument("--n-bootstrap", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="print the per-task plan; write nothing")
    p.add_argument("--cache-override-full", action="append", default=[], metavar="DATASET=PATH")
    p.add_argument("--cache-override-eaf", action="append", default=[], metavar="DATASET=PATH")
    return p


def main(argv: list[str] | None = None, *, survival_runner=None, load_embedding=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        ec = pe.load_extension_config(args.config)
        tasks = pe.select_group_tasks(ec, args.group, args.tasks)
    except pp.PanelError as exc:
        raise SystemExit(f"error: {exc}")
    cfg = ec.panel
    data_root = Path(args.data_root or os.environ.get("EAF_WSI_ROOT", ""))
    if not str(data_root):
        raise SystemExit("set --data-root or $EAF_WSI_ROOT")
    a, b = cfg.rep_names
    res = pp.resolve_rep_dirs(cfg, data_root / "caches", {a: _parse_overrides(args.cache_override_full), b: _parse_overrides(args.cache_override_eaf)})
    seeds = list(args.seeds or cfg.survival_seeds)
    n_boot = args.n_bootstrap or cfg.n_bootstrap
    plans = pe.plan_group(ec, tasks, args.group, data_root, res)
    print(f"benchmark={cfg.panel_id} group={args.group} baseline={a} eaf={b} seeds(survival)={seeds} n_bootstrap={n_boot} "
          f"config_sha256={cfg.config_sha256[:16]}")
    for pl in plans:
        print(pe.format_ext_plan(pl, ec))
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
    out_base = Path(args.out_root) if args.out_root else pe.default_out_base(data_root)
    out_dir = pe.new_run_dir(out_base, ec, args.group)
    kw = {"load_embedding": load_embedding} if load_embedding is not None else {}
    pe.run_group(ec, plans, group=args.group, out_dir=out_dir, data_root=data_root, res=res, n_bootstrap=n_boot, seeds=seeds,
                 survival_runner=runner, command=" ".join(sys.argv), **kw)
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
