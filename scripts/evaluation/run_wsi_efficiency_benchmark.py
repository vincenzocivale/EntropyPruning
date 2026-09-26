#!/usr/bin/env python
"""Entrypoint for the wsi_efficiency_v1 compute-efficiency benchmark.

Compares 3 representation arms (FF/full_tile__full_wsi, EF/tile_eaf__full_wsi,
EE/eaf_final) on the fixed, unlabeled HISTAI holdout manifest built by
``build_wsi_efficiency_holdout.py``, under $EAF_WSI_ROOT/results/efficiency/
wsi_efficiency_v1/ (structurally separate from results/wsi_evaluation/).

--dry-run (the only mode implemented/exercised so far): resolves and prints
the full benchmark configuration -- slide list, representation configs,
checkpoint paths (existence + hash verified), expected output paths -- WITHOUT
touching the GPU or running any inference. It also runs the GPU-collision
guard so operators immediately see whether the machine is currently safe for
a real run.

The real (non-dry-run) measurement loop is intentionally NOT implemented in
this pass -- see the report handed back alongside this script for exactly
what's stubbed vs implemented. Running with any flag other than --dry-run
currently raises NotImplementedError rather than silently doing nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.efficiency import (  # noqa: E402
    REPRESENTATION_IDS,
    TimingConfig,
    assert_gpu_is_free,
    GPUBusyError,
    collect_environment_info,
    detect_flop_estimation_support,
    list_gpu_compute_processes,
    resolve_representation_arm,
    verify_checkpoint,
)


def _load_holdout_slide_ids(manifest_path: Path) -> list[str]:
    import csv

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        return [row["slide_id"] for row in csv.DictReader(handle)]


def _git_commit() -> str | None:
    import subprocess

    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
        )
    except Exception:
        return None


def build_dry_run_report(*, eaf_wsi_root: Path, holdout_manifest: Path) -> dict:
    slide_ids = _load_holdout_slide_ids(holdout_manifest)

    arms = {}
    for representation_id in REPRESENTATION_IDS:
        arm = resolve_representation_arm(representation_id, eaf_wsi_root=eaf_wsi_root)
        arm_report: dict = {
            "condition": arm.condition,
            "tile_backbone": arm.tile_backbone,
            "wsi_backbone": arm.wsi_backbone,
            "tile_retention_fixed": arm.tile_retention_fixed,
            "wsi_retention_fixed": arm.wsi_retention_fixed,
        }
        for label, path_str, sha in (
            ("tile_eaf", arm.tile_eaf_checkpoint, arm.tile_eaf_checkpoint_sha256),
            ("wsi_eaf", arm.wsi_eaf_checkpoint, arm.wsi_eaf_checkpoint_sha256),
        ):
            if path_str is None:
                arm_report[f"{label}_checkpoint"] = None
                continue
            path = Path(path_str)
            try:
                verified_sha = verify_checkpoint(path, sha)
                arm_report[f"{label}_checkpoint"] = {
                    "path": str(path),
                    "exists": True,
                    "sha256_verified": True,
                    "sha256": verified_sha,
                }
            except (FileNotFoundError, ValueError) as exc:
                arm_report[f"{label}_checkpoint"] = {
                    "path": str(path),
                    "exists": path.is_file(),
                    "sha256_verified": False,
                    "error": str(exc),
                }
        arms[representation_id] = arm_report

    output_root = eaf_wsi_root / "results/efficiency/wsi_efficiency_v1"
    expected_outputs = [
        str(output_root / name)
        for name in (
            "per_slide_metrics.csv",
            "summary.csv",
            "environment.json",
            "provenance.json",
            "manifest.sha256",
            "latency_by_tiles.csv",
            "memory_by_tiles.csv",
        )
    ]

    gpu_processes = list_gpu_compute_processes()
    try:
        assert_gpu_is_free()
        gpu_status = "free"
        gpu_error = None
    except GPUBusyError as exc:
        gpu_status = "busy"
        gpu_error = str(exc)

    return {
        "benchmark_id": "wsi_efficiency_v1",
        "holdout_manifest": str(holdout_manifest),
        "n_slides": len(slide_ids),
        "slide_ids": slide_ids,
        "representation_arms": arms,
        "timing_config": vars(TimingConfig()),
        "flop_estimation": detect_flop_estimation_support(),
        "expected_output_paths": expected_outputs,
        "gpu_collision_guard": {
            "status": gpu_status,
            "detected_processes": gpu_processes,
            "error": gpu_error,
        },
        "git_commit": _git_commit(),
        "environment": collect_environment_info(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eaf-wsi-root",
        type=Path,
        default=Path(os.environ.get("EAF_WSI_ROOT", "")),
    )
    parser.add_argument(
        "--holdout-manifest",
        type=Path,
        default=REPO_ROOT / "configs/registry/efficiency/wsi_efficiency_v1_holdout.csv",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved benchmark configuration and exit. No GPU inference is run.",
    )
    args = parser.parse_args()

    if not str(args.eaf_wsi_root):
        parser.error("--eaf-wsi-root or $EAF_WSI_ROOT must be set")

    if not args.dry_run:
        raise NotImplementedError(
            "The real measurement loop is not implemented in this pass; only --dry-run is "
            "available. See the wsi_efficiency_v1 infrastructure report for what remains."
        )

    report = build_dry_run_report(
        eaf_wsi_root=args.eaf_wsi_root, holdout_manifest=args.holdout_manifest
    )
    print(json.dumps(report, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
