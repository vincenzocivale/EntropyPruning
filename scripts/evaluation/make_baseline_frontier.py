#!/usr/bin/env python
"""wsi_baselines_v1 accuracy-vs-time frontier across all WSI benchmarks.

Collects every representation an evaluator has scored (``bl__*`` baselines and the dense
full / EF / EE pipelines) from complete runs under $EAF_WSI_ROOT/results/wsi_evaluation/,
joins the timing per_slide_metrics.csv of results/wsi_baselines_v1/timing/<run>/ and writes
results/wsi_baselines_v1/frontier/{frontier.csv, pareto.csv, frontier_<benchmark>.png, README.md}.

    python scripts/evaluation/make_baseline_frontier.py
    python scripts/evaluation/make_baseline_frontier.py --timing-runs RUN_A RUN_B --x-column s_compute_default

Metric per task: first primary-tier of auroc / macro_auroc_ovr / uno_c; per benchmark, the mean
over tasks with a 95% task-bootstrap CI; delta vs full is paired per task. For each
(benchmark, representation) the latest complete evaluator run that scored it is used.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import tcga_frontier as tf  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eaf-wsi-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    p.add_argument("--families", nargs="+", default=list(tf.BASELINE_EVAL_FAMILIES))
    p.add_argument("--timing-runs", nargs="*", default=None,
                   help="timing run names/dirs (default: every results/wsi_baselines_v1/timing/*/ ; non-smoke override smoke)")
    p.add_argument("--x-column", default="s_compute_opt", choices=tf.TIME_COLUMNS,
                   help="time axis for plot/pareto; falls back to s_compute_default per point when missing")
    p.add_argument("--out-dir", type=Path, default=None, help="default $EAF_WSI_ROOT/results/wsi_baselines_v1/frontier")
    a = p.parse_args(argv)
    if not str(a.eaf_wsi_root):
        p.error("--eaf-wsi-root or $EAF_WSI_ROOT must be set")
    root = a.eaf_wsi_root
    out = a.out_dir or root / "results/wsi_baselines_v1/frontier"
    timing_root = root / "results/wsi_baselines_v1/timing"
    if a.timing_runs is None:
        dirs = sorted(d for d in timing_root.glob("*") if (d / "per_slide_metrics.csv").is_file())
    else:
        dirs = [Path(r) if Path(r).is_absolute() else timing_root / r for r in a.timing_runs]
    smoke = lambda d: '"smoke": true' in (d / "provenance.json").read_text() if (d / "provenance.json").is_file() else False  # noqa: E731
    dirs.sort(key=lambda d: (not smoke(d), d.name))  # real runs last so they override smoke
    timing = tf.load_baseline_timing([d / "per_slide_metrics.csv" for d in dirs])
    runs = tf.discover_eval_runs(root / "results/wsi_evaluation", a.families)
    rows = tf.build_baseline_frontier(tf.collect_baseline_accuracy(runs), timing, x_column=a.x_column)

    out.mkdir(parents=True, exist_ok=True)
    tf.write_rows_csv(rows, out / "frontier.csv")
    tf.write_rows_csv([r for r in rows if r["pareto"]], out / "pareto.csv")
    plots = []
    for bench in sorted({r["benchmark"] for r in rows}):
        png = tf.plot_baseline_frontier(rows, bench, out / f"frontier_{bench.replace('/', '__')}.png")
        if png:
            plots.append(png.name)
    task_rows = tf.build_baseline_frontier(tf.collect_baseline_accuracy(runs, per_task=True), timing,
                                           x_column=a.x_column)
    tf.write_rows_csv(task_rows, out / "frontier_tasks.csv")
    (out / "tasks").mkdir(exist_ok=True)
    for bench in sorted({r["benchmark"] for r in task_rows}):
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in bench.replace("::", "__"))
        tf.plot_baseline_frontier(task_rows, bench, out / "tasks" / f"frontier_{safe}.png")
    n_timed = sum(r["x_seconds"] is not None for r in rows)
    (out / "README.md").write_text(f"""# wsi_baselines_v1 frontier

Generated {time.strftime('%FT%TZ', time.gmtime())} by `scripts/evaluation/make_baseline_frontier.py`.

- Evaluator runs scanned: {len(runs)} complete runs in {', '.join(a.families)}.
- Timing runs: {', '.join(d.name for d in dirs) or 'none'}{' (contains SMOKE timing: not valid numbers)' if any(map(smoke, dirs)) else ''}.
- Rows: {len(rows)} (benchmark x representation), {n_timed} with timing; plots: {', '.join(plots) or 'none'}.
- Per task: `frontier_tasks.csv` (benchmark = `<benchmark>::<task key>`, one task per row, so no CI) and
  `tasks/frontier_*.png`; pareto flags there are per task.
- Baseline runs reuse the evaluator's EAF slot (label `eaf_keep15` + `--cache-override-eaf`); their scores
  are attributed to the `bl__*` dir in `run_provenance.json` `cache_roots`, never to EAF.

Columns (frontier.csv):
- `method, knob, budget, eaf, readout`: parsed from the representation id
  (`bl__<method>__<knob>__<eaf>__<readout>`; `full__<eaf>__<readout>` = full/EF/EE).
- `s_{{compute,read}}_{{default,opt}}`: median over holdout slides of the per-slide median end-to-end
  seconds (selector + tile encoder on encoded tiles + slide encoder). `compute` = tiles pre-read in
  memory; `read` = includes WSI reading. `default` = production fp16 autocast; `opt` = bf16 + fused
  SDPA + merged LoRA + torch.compile (same optimizations for every arm). Seed suffixes are ignored
  when joining timing.
- `x_seconds/x_column`: time axis used for the plot and pareto (`{a.x_column}`, falls back to
  `s_compute_default`).
- `speedup_vs_full`: full default / arm default (compute). `speedup_vs_full_opt`: full opt / arm opt
  (`opt_vs_opt`), or / arm default when the arm has no opt timing (`default_arm_vs_full_opt`).
- `metric_mean, ci_low, ci_high`: mean over tasks of the per-task primary metric (auroc,
  macro_auroc_ovr or uno_c; mean over seeds/folds as reported by the evaluator), 95% bootstrap CI
  resampling tasks. `delta_vs_full*`: paired per task against `full`.
- `eval_run`: the latest complete evaluator run that scored the representation.
- `pareto`: not dominated (faster-or-equal and better-or-equal) within the benchmark.

Plot: one curve per method x eaf setting x readout; colour = method; dashed = original (eaf=none),
dash-dot = +Tile-EAF, solid = +Tile-EAF+WSI-EAF; marker o = TITAN readout, s = mean-pool, ^ = per-task MIL head (tc_ssa).
""")
    print(f"wrote {out} ({len(rows)} rows, {n_timed} timed, {len(plots)} plots)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
