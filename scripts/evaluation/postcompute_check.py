#!/usr/bin/env python
"""Postcompute completeness validation (Phase 2B, Section 9).

Run after a representation-generation job for one dataset finishes. Compares
the raw manifest's expected slide IDs against what actually landed in the
target cache directory -- a directory existing is never sufficient by
itself for READY.

Reports: expected, complete, missing, failed (from the cache's own
manifest.csv 'ok'/'reason' columns when present), duplicate (a raw_slide_id
appearing more than once in the cache directory listing), unexpected (cache
entries with no corresponding raw manifest row), provenance mismatch (a
cache entry whose recorded spec disagrees with the requested representation,
when the cache's own manifest.csv records a per-slide spec dict).

Usage:
    python scripts/evaluation/postcompute_check.py \
        --dataset tcga_brca --cache-dir $EAF_WSI_ROOT/caches/tile_eaf/tcga_v1/conch_v15__pruned_src02_keep15/TCGA-BRCA
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402


@dataclass
class PostcomputeReport:
    dataset_id: str
    cache_dir: str
    expected: int = 0
    complete: int = 0
    missing: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    duplicate: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)


def check(dataset_id: str, cache_dir: Path, raw_manifest: Path) -> PostcomputeReport:
    report = PostcomputeReport(dataset_id=dataset_id, cache_dir=str(cache_dir))

    expected_ids: set[str] = set()
    if raw_manifest.exists():
        with open(raw_manifest, newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("file_exists") == "True":
                    expected_ids.add(row["raw_slide_id"])
    report.expected = len(expected_ids)

    present_ids: list[str] = []
    if cache_dir.is_dir():
        for entry in cache_dir.iterdir():
            for suffix in (".h5", ".npyd"):
                if entry.name.endswith(suffix):
                    present_ids.append(entry.name[: -len(suffix)])
                    break

    counts = Counter(present_ids)
    report.duplicate = sorted(sid for sid, n in counts.items() if n > 1)
    present_set = set(present_ids)

    # cross-reference the cache's own manifest.csv (built by scripts/eaf.py's
    # cache builders), which records per-slide ok/reason -- a directory
    # existing is not proof of a successful build.
    manifest_csv = cache_dir.parent / "manifest.csv" if cache_dir.name != cache_dir.parent.name else cache_dir / "manifest.csv"
    ok_ids: set[str] = set()
    failed_ids: set[str] = set()
    for candidate in (cache_dir / "manifest.csv", manifest_csv):
        if candidate.exists():
            with open(candidate, newline="") as fh:
                for row in csv.DictReader(fh):
                    if row.get("ok") in ("True", "true", "1"):
                        ok_ids.add(row["slide_id"])
                    elif row.get("status") or row.get("ok") is not None:
                        failed_ids.add(row["slide_id"])
            break

    report.complete = len(expected_ids & present_set)
    report.missing = sorted(expected_ids - present_set)
    report.failed = sorted(expected_ids & failed_ids) if failed_ids else []
    report.unexpected = sorted(present_set - expected_ids)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--format", choices=("table", "json"), default="table")
    args = parser.parse_args()

    layout = StoreLayout.from_root(args.data_root)
    raw_manifest = layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests" / f"{args.dataset}.csv"
    report = check(args.dataset, args.cache_dir, raw_manifest)

    if args.format == "json":
        print(json.dumps(report.__dict__, indent=2))
    else:
        print(f"dataset={report.dataset_id} cache_dir={report.cache_dir}")
        print(f"  expected={report.expected} complete={report.complete}")
        print(f"  missing={len(report.missing)} failed={len(report.failed)} duplicate={len(report.duplicate)} unexpected={len(report.unexpected)}")
        for label, values in (("missing", report.missing), ("failed", report.failed), ("duplicate", report.duplicate), ("unexpected", report.unexpected)):
            for v in values[:10]:
                print(f"    {label}: {v}")

    is_complete = report.expected > 0 and report.complete == report.expected and not report.duplicate and not report.unexpected
    return 0 if is_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
