#!/usr/bin/env python
"""Build canonical raw-slide manifests for the frozen benchmarks (Phase 2A).

Filesystem metadata only -- never opens a WSI. Writes one CSV per dataset
under $EAF_WSI_ROOT/results/wsi_eaf/metadata_audit/raw_manifests/<dataset_id>.csv
(generated, machine-specific, not committed to git; distinct from raw WSI
storage).

Usage:
    python scripts/data/build_raw_slide_manifest.py --benchmark external_v1
    python scripts/data/build_raw_slide_manifest.py --benchmark pathobench_core_v1
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline.metadata_registry import load_and_validate  # noqa: E402
from src.wsi_pipeline.raw_manifest import build_raw_manifest  # noqa: E402

FIELDS = ["slide_uid", "dataset_id", "raw_slide_id", "case_id", "patient_id", "raw_path", "raw_format", "file_exists", "file_size", "source"]


def datasets_for_benchmark(benchmark_id: str, registry) -> list[str]:
    manifest = registry.benchmarks[benchmark_id]
    ds_ids: list[str] = []
    for task_id in manifest.tasks:
        task = registry.tasks[task_id]
        for d in (*task.train_datasets, *task.test_datasets):
            if d not in ds_ids:
                ds_ids.append(d)
    return ds_ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()

    registry = load_and_validate()
    if not registry.is_valid:
        print("registry validation FAILED:", file=sys.stderr)
        for err in registry.errors:
            print(f"  - {err}", file=sys.stderr)
        return 2
    if args.benchmark not in registry.benchmarks:
        print(f"unknown benchmark {args.benchmark!r}", file=sys.stderr)
        return 2

    layout = StoreLayout.from_root(args.data_root)
    out_dir = layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds_id in datasets_for_benchmark(args.benchmark, registry):
        dataset = registry.datasets[ds_id]
        records = build_raw_manifest(dataset, layout)
        out_path = out_dir / f"{ds_id}.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            for r in records:
                writer.writerow(asdict(r))
        n_exist = sum(1 for r in records if r.file_exists)
        n_patients = len({r.patient_id for r in records})
        print(f"{ds_id}: {len(records)} raw slides ({n_exist} exist on disk), {n_patients} patients -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
