#!/usr/bin/env python
"""Read-only global slide_uid / patient-overlap audit for a benchmark.

Builds a lightweight in-memory manifest from the labels/split files a
benchmark's tasks already declare (never opens a WSI), and checks:
slide_uid global uniqueness, duplicate labels for the same slide, TCGA-train
vs CPTAC-test patient disjointness, PathoBench fold-level patient
disjointness. Writes a JSON report under
$EAF_WSI_ROOT/results/wsi_eaf/metadata_audit/<benchmark_id>/identity_audit.json
(generated, machine-specific; not committed to git).

Usage:
    python scripts/evaluation/audit_slide_identity.py --benchmark external_v1
    python scripts/evaluation/audit_slide_identity.py --benchmark pathobench_core_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline.metadata_registry import load_and_validate  # noqa: E402
from src.wsi_pipeline.slide_identity import audit_benchmark_identity  # noqa: E402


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

    layout = StoreLayout.from_root(args.data_root)
    report = audit_benchmark_identity(args.benchmark, registry, layout)

    n_records = len(report.records)
    print(f"benchmark={report.benchmark_id} records={n_records} clean={report.is_clean}")
    print(f"duplicate_slide_uids: {len(report.duplicate_slide_uids)}")
    print(f"duplicate_labels: {len(report.duplicate_labels)}")
    for d in report.duplicate_labels[:10]:
        print(f"  - {d}")
    print(f"cross_dataset_slide_id_collisions: {len(report.cross_dataset_slide_id_collisions)}")
    print(f"slide_uid_reused_across_tasks (informational, expected cache reuse): {len(report.slide_uid_reused_across_tasks)}")
    print(f"train_test_patient_overlap: {report.train_test_patient_overlap or '{}'}")
    print(f"fold_patient_overlap: {report.fold_patient_overlap or '{}'}")
    if report.errors:
        print(f"errors: {report.errors}")

    out_dir = layout.results / "wsi_eaf" / "metadata_audit" / args.benchmark
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "identity_audit.json"
    payload = {
        "benchmark_id": report.benchmark_id,
        "n_records": n_records,
        "is_clean": report.is_clean,
        "duplicate_slide_uids": report.duplicate_slide_uids,
        "duplicate_labels": report.duplicate_labels,
        "cross_dataset_slide_id_collisions": report.cross_dataset_slide_id_collisions,
        "slide_uid_reused_across_tasks": report.slide_uid_reused_across_tasks,
        "train_test_patient_overlap": report.train_test_patient_overlap,
        "fold_patient_overlap": report.fold_patient_overlap,
        "errors": report.errors,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")

    return 0 if report.is_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
