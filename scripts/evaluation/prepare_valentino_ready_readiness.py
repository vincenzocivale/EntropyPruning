#!/usr/bin/env python
"""CPU-only readiness freeze for VALENTINO (crc_outcomes) + verification of BRACS / MUT-HET-RCC / UCLA-lung.

Writes the four contract CSVs + RUN_COMPLETE.json into a NEW directory
    $EAF_WSI_ROOT/results/audits/pathobench_readiness/valentino_ready/
and the frozen manifests into a NEW directory
    $EAF_WSI_ROOT/manifests/pathobench_readiness_v1/valentino_ready/
Never extracts features, never trains, never uses a GPU, never re-runs a benchmark, never touches caches/splits/results.

    export EAF_WSI_ROOT=<path-to-WSI-store> OMP_NUM_THREADS=8
    python scripts/evaluation/prepare_valentino_ready_readiness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()  # BEFORE anything that could import torch

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import tomllib  # noqa: E402

from src.wsi_pipeline import valentino_ready_readiness as vr  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--out-audit", default=None, help="NEW audit dir (default results/audits/pathobench_readiness/valentino_ready)")
    ap.add_argument("--out-manifest", default=None, help="NEW manifest dir (default manifests/pathobench_readiness_v1/valentino_ready)")
    args = ap.parse_args(argv)
    if not args.root:
        raise SystemExit("EAF_WSI_ROOT is not set")
    repo = Path(__file__).resolve().parents[2]
    with open(repo / "configs/registry/representations.toml", "rb") as fh:
        rep = tomllib.load(fh)["representations"]["src01_keep15"]
    res = vr.build_all(args.root, expected_wsi_sha=rep["wsi_eaf_checkpoint_sha256"], expected_tile_sha=rep["tile_eaf_checkpoint_sha256"],
                       out_audit=args.out_audit, out_manifest=args.out_manifest)
    print(json.dumps(res["complete"], indent=2))
    for r in res["task_rows"]:
        print(f"{r['dataset']:24s} {r['task']:34s} {r['readiness']:26s} cov={r['coverage']} {r['blocker'][:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
