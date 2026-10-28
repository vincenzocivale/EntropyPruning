#!/usr/bin/env python
"""TC-SSA (arXiv:2603.01143, "original only", per-task trained aggregator) on the frozen `pathobench_panel_v1` protocol.

Same official k=all.tsv folds, samples, primary aggregation, metrics, case-clustered paired bootstrap and result schema
as evaluate_pathobench_panel.py; the only change is the head of representation `bl__tc_ssa__slots32__none__mil`: instead
of a linear probe on a frozen slide embedding, TC-SSA (official model + MIL recipe, src/wsi_pipeline/tc_ssa.py) is
trained on each fold's train samples from the UNI v1 tile cache caches/tile_eaf/<key>/uni@0.5mpp (the official MIL
features; built by scripts/features/cache_lowres_tiles.py --encoder uni --target-mpp 0.5) and predicts the fold's test
samples. `full` (CONCH v1.5 + TITAN, strict linear probe) is scored in the same run for the paired delta.

Scope (user decision 2026-10-09): bracs, mut_het_rcc, ucla_lung (Valentino's tasks fail the panel eligibility rule);
classification only (TC-SSA has no survival head). TCGA and external_v1 (trains on TCGA) are skipped: no TCGA tiles.

Output: <out-root>/pathobench_panel_v1/<UTC-ts>__full_vs_bl__tc_ssa__slots32__none__mil/ (panel files + tc_ssa_provenance.json
+ tc_ssa_training.jsonl), default out-root $EAF_WSI_ROOT/results/wsi_evaluation/pathobench_panel.

  python scripts/evaluation/evaluate_tc_ssa.py --dry-run
  python scripts/ops/gpu_job.py --name tcssa --out-dir $EAF_WSI_ROOT/results/gpu_jobs/tcssa -- \\
      python scripts/evaluation/evaluate_tc_ssa.py --device cuda:0
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import baseline_external as bx  # noqa: E402
from src.wsi_pipeline import pathobench_panel as pp  # noqa: E402
from src.wsi_pipeline import tc_ssa as tc  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--out-root", type=Path, default=None, help="replaces $EAF_WSI_ROOT/results/wsi_evaluation/pathobench_panel")
    p.add_argument("--tasks", nargs="+", default=None, help="task ids (<dataset>/<task>); default all panel tasks of the TC-SSA datasets")
    p.add_argument("--device", default="cpu")
    p.add_argument("--n-bootstrap", type=int, default=None)
    p.add_argument("--max-epochs", type=int, default=None, help="SMOKE only: cap the official 100 epochs (recorded in provenance)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    data_root = Path(a.data_root or os.environ.get("EAF_WSI_ROOT", ""))
    if not str(data_root):
        p.error("set --data-root or $EAF_WSI_ROOT")
    cfg = pp.load_panel_config()
    cfg = dataclasses.replace(cfg, representation=tc.REP_ID, rep_subdir={**cfg.rep_subdir, tc.REP_ID: f"tile_eaf/<key>/{tc.TILE_SUBDIR}"})
    tasks = [t for t in pp.select_tasks(cfg, a.tasks, None) if t.dataset in tc.DATASETS and not t.is_survival]
    if not tasks:
        p.error(f"no classification task of {tc.DATASETS} selected")
    dirs = {ds: tc.tile_dir(data_root / "caches", pp.cache_key_of(cfg, ds)) for ds in sorted({t.dataset for t in tasks})}
    res = pp.resolve_rep_dirs(cfg, data_root / "caches", {tc.REP_ID: dirs})
    hp = {"num_epochs": a.max_epochs} if a.max_epochs else {}
    fitter = tc.TcSsaFitter(dirs, device=a.device, hp=hp)
    n_boot = a.n_bootstrap or cfg.n_bootstrap
    with tc.installed(fitter):
        plans = pp.plan_all(cfg, tasks, data_root, res)
        for pl in plans:
            print(pp.format_plan(pl, cfg))
        if a.dry_run:
            print(f"dry-run: {sum(pl.ready for pl in plans)} task(s) would run. Nothing written.")
            return 0
        out_dir = pp.new_run_dir(Path(a.out_root) if a.out_root else pp.default_out_base(data_root), cfg)
        fitter.log_path = out_dir / "tc_ssa_training.jsonl"
        (out_dir / "tc_ssa_provenance.json").write_text(json.dumps({
            "representation": tc.REP_ID, "upstream": tc.UPSTREAM, "hparams": {**tc.HPARAMS, **hp},
            "smoke": bool(a.max_epochs), "device": a.device, "tile_cache_dirs": {k: str(v) for k, v in dirs.items()},
            "features": tc.ENCODER, "encoder_reference": bx.REFERENCES["uni"],
            "bag": "sample = slide or case (panel sample_unit); a case bag concatenates the tiles of its slides",
            "validation": "inner StratifiedGroupKFold(5, shuffle, random_state=seed) fold 0 of the fold's TRAIN samples "
                          "(official tools/train.py validates on its test csv); test fold predicted once with the best-val-AUC model",
            "not_evaluated": {"tcga_wsi_v1/tcga_survival_v1/external_v1": "no TCGA per-tile cache (user decision 2026-10-09)",
                              "survival tasks": "TC-SSA has no survival head",
                              "surgen": "not in the user's original-arm dataset list (2026-10-09)"},
        }, indent=2))
        pp.execute_panel(cfg, plans, out_dir=out_dir, data_root=data_root, res=res, n_bootstrap=n_boot, seeds=list(cfg.survival_seeds),
                         load_embedding=tc.placeholder_embedding(dirs.values()), survival_runner=None, command=" ".join(sys.argv))
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
