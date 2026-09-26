#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from src.wsi_pipeline.preprocess import TridentConfig, run_trident_preprocessing


def main() -> int:
    parser = argparse.ArgumentParser(description="Run resumable TRIDENT segmentation and coordinate extraction.")
    parser.add_argument("--trident-repo", type=Path, required=True)
    parser.add_argument("--wsi-dir", type=Path, required=True)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--stages", nargs="+", choices=("seg", "coords"), default=("seg", "coords"))
    parser.add_argument("--gpus", nargs="+", type=int, default=(0,))
    parser.add_argument("--segmenter", default="hest")
    parser.add_argument("--mag", type=int, default=20)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument("--custom-list-of-wsis", type=Path)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help=(
            "Cap on TRIDENT's worker pool. TRIDENT otherwise scales with "
            "os.cpu_count(), which on a large shared machine spawns hundreds "
            "of ephemeral processes per slide. Recommended on shared servers."
        ),
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        help=(
            "Temporary directory for TRIDENT/PyTorch workers. Defaults to <job-dir>/tmp "
            "when its path is short enough for Unix sockets, otherwise .eaf-tmp in the current directory."
        ),
    )
    parser.add_argument("--no-search-nested", action="store_true")
    parser.add_argument(
        "--clear-dead-locks",
        action="store_true",
        help="Pass through TRIDENT's --clear_dead_locks to release .lock files left by a crashed/killed prior run.",
    )
    parser.add_argument(
        "--dead-lock-max-age-hours",
        type=float,
        default=None,
        help="Passed through as TRIDENT's --dead_lock_max_age_hours (only used with --clear-dead-locks).",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--remove-artifacts", action="store_true")
    group.add_argument("--remove-penmarks", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-convert-numpy", action="store_true", help="Keep TRIDENT's native HDF5 only")
    args = parser.parse_args()
    config = TridentConfig(
        trident_repo=args.trident_repo,
        wsi_dir=args.wsi_dir,
        job_dir=args.job_dir,
        gpus=tuple(args.gpus),
        segmenter=args.segmenter,
        mag=args.mag,
        patch_size=args.patch_size,
        overlap=args.overlap,
        custom_list_of_wsis=args.custom_list_of_wsis,
        temp_dir=args.temp_dir,
        max_workers=args.max_workers,
        convert_numpy=not args.no_convert_numpy,
        search_nested=not args.no_search_nested,
        remove_artifacts=args.remove_artifacts,
        remove_penmarks=args.remove_penmarks,
        clear_dead_locks=args.clear_dead_locks,
        dead_lock_max_age_hours=args.dead_lock_max_age_hours,
    )
    run_trident_preprocessing(config, args.stages, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
