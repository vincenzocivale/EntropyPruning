#!/usr/bin/env python
"""Prediction preservation of EAF vs Full on the frozen PathoBench tasks (CPU only, stored predictions only).

Writes to a NEW dir $EAF_WSI_ROOT/results/analysis/prediction_preservation/<UTC-ts>/ . The source run is read-only.
  python scripts/analysis/analyze_prediction_preservation.py --source-run <panel run dir>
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

from src.wsi_pipeline import prediction_preservation as pv  # noqa: E402

DEFAULT_SOURCE = "results/wsi_evaluation/pathobench_panel/pathobench_panel_v1/20260930T082408Z__full_vs_eaf_keep15"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-run", type=Path, default=None)
    ap.add_argument("--out-base", type=Path, default=None, help="base dir (default $EAF_WSI_ROOT/results/analysis/prediction_preservation)")
    ap.add_argument("--tasks", nargs="+", default=list(pv.FROZEN_TASKS))
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timestamp", default=None)
    a = ap.parse_args(argv)
    root = Path(os.environ["EAF_WSI_ROOT"]) if "EAF_WSI_ROOT" in os.environ else None
    src = a.source_run or (root / DEFAULT_SOURCE if root else None)
    out = a.out_base or (root / pv.RESULT_SUBPATH if root else None)
    if src is None or out is None:
        ap.error("set EAF_WSI_ROOT or pass --source-run and --out-base")
    d = pv.run(src, out, tasks=a.tasks, n_bootstrap=a.n_bootstrap, seed=a.seed, timestamp=a.timestamp)
    print(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
