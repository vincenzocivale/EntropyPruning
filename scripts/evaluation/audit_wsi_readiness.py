#!/usr/bin/env python
"""Read-only readiness audit for a frozen benchmark manifest.

Reports, per task x representation, whether RAW/LABELS/SPLITS/TILE CACHE/WSI
REPRESENTATION inputs currently exist on disk -- never whether the model
would score well. Cache absence is reported as READY_AFTER_INFERENCE (or
READY_AFTER_PREPROCESSING for missing tile caches), not as a blocker: caches
are cheap-to-regenerate evidence, not scientific unusability.

This script NEVER writes, moves, or deletes anything.

Usage:
    python scripts/evaluation/audit_wsi_readiness.py --benchmark external_v1
    python scripts/evaluation/audit_wsi_readiness.py --benchmark pathobench_core_v1 \
        --representation full_tile__full_wsi --representation src00_keep15
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline.metadata_registry import (  # noqa: E402
    DatasetSpec,
    RepresentationSpec,
    TaskSpec,
    load_and_validate,
    resolve_legacy_teacher_cache_dir,
    resolve_legacy_tile_cache_dir,
)

STATUSES = (
    "READY",
    "READY_AFTER_INFERENCE",
    "READY_AFTER_PREPROCESSING",
    "READY_AFTER_LABEL_PREPARATION",
    "BLOCKED_RAW",
    "BLOCKED_LABELS",
    "BLOCKED_SPLITS",
    "BLOCKED_ID_JOIN",
    "BLOCKED_EVALUATOR",
    "UNSUPPORTED_FORMAT",
    "UNRESOLVED_MODEL",
)
# BLOCKED_EVALUATOR: raw/labels/splits/caches are all otherwise resolvable,
# but the repository has no implementation of the required evaluator (e.g.
# survival). This is an implementation gap, not a data blocker -- it must
# never be reported as BLOCKED_SPLITS, which would incorrectly imply the
# official split itself is the problem.


@dataclass
class CellReport:
    task_id: str
    representation_id: str
    raw: str
    labels: str
    splits: str
    tile_cache: str
    wsi_representation: str
    id_join: str
    status: str
    detail: str = ""


def _labels_file(layout: StoreLayout, dataset: DatasetSpec, column: str) -> Path | None:
    labels_dir = dataset.resolve_labels_path(layout)
    if labels_dir is None:
        return None
    candidate = labels_dir / f"{column}.csv"
    return candidate if candidate.exists() else None


def _count_rows(path: Path) -> int:
    try:
        with open(path, newline="") as fh:
            return sum(1 for _ in csv.reader(fh)) - 1
    except OSError:
        return 0


def _non_empty_cache_dir(path: Path | None) -> bool:
    if path is None or not path.is_dir():
        return False
    return any(path.iterdir())


def _slide_ids_from_labels(path: Path) -> set[str]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        col = "slide_id" if "slide_id" in (reader.fieldnames or []) else (reader.fieldnames or [None])[0]
        return {row[col] for row in reader if row.get(col)}


def _slide_ids_from_cache(path: Path | None) -> set[str]:
    if path is None or not path.is_dir():
        return set()
    ids = set()
    for entry in path.iterdir():
        name = entry.name
        for suffix in (".h5", ".npyd"):
            if name.endswith(suffix):
                ids.add(name[: -len(suffix)])
                break
    return ids


def audit_task(
    task: TaskSpec,
    representation: RepresentationSpec,
    datasets: dict[str, DatasetSpec],
    layout: StoreLayout,
) -> CellReport:
    all_dataset_ids = (*task.train_datasets, *task.test_datasets)
    missing_ds = [d for d in all_dataset_ids if d not in datasets]
    if missing_ds:
        return CellReport(
            task.task_id, representation.representation_id,
            raw="FAIL", labels="-", splits="-", tile_cache="-", wsi_representation="-", id_join="-",
            status="BLOCKED_RAW", detail=f"unknown dataset_id(s): {missing_ds}",
        )

    ds_specs = [datasets[d] for d in all_dataset_ids]

    # RAW
    raw_missing = [d.dataset_id for d in ds_specs if d.availability != "available" or not d.resolve_raw_path(layout).exists()]
    raw_ok = not raw_missing
    if any(d.raw_format in {"czi", "archive_zip", "dicom_sm"} and d.availability != "available" for d in ds_specs):
        pass  # format status folded into raw_missing / notes already

    # LABELS
    if task.task_type == "survival":
        labels_ok = task.split_source is not None and (layout.root / task.split_source).exists()
        label_detail = "survival: event/time via official split, not a per-task labels/*.csv"
    elif task.split_source:
        labels_ok = (layout.root / task.split_source).exists()
        label_detail = "pathobench official split"
    else:
        label_files = []
        for d in ds_specs:
            col = task.raw_target_columns.get(d.dataset_id)
            if col is None:
                labels_ok = False
                label_files.append(None)
                continue
            label_files.append(_labels_file(layout, d, col))
        labels_ok = all(f is not None for f in label_files)
        label_detail = "external labels/<task>.csv per cohort"

    # SPLITS -- data availability only. Whether an evaluator exists to
    # CONSUME those splits is checked separately below (`evaluator_ok`):
    # a valid official split with no implemented evaluator is
    # BLOCKED_EVALUATOR, never BLOCKED_SPLITS.
    if task.split_source:
        splits_ok = (layout.root / task.split_source).exists()
        split_detail = "official PathoBench k=all.tsv fold columns (event/time included for survival)" if task.task_type == "survival" else "official PathoBench k=all.tsv fold columns"
    elif task.benchmark_family == "external":
        splits_ok = labels_ok and len(task.train_datasets) >= 1 and len(task.test_datasets) >= 1
        split_detail = "deterministic train=TCGA/test=CPTAC cohort split (no fold file needed)"
    else:
        splits_ok = False
        split_detail = "no split source declared"

    # TILE CACHE / WSI REPRESENTATION
    unresolved_model = False
    if representation.condition == "FF":
        tile_cache_ok = True  # baseline: no tile-EAF cache required
        tile_detail = "n/a (full tile encoder, no cache dependency declared)"
    else:
        if not representation.tile_eaf_checkpoint or not (layout.root / representation.tile_eaf_checkpoint).exists():
            unresolved_model = True
        tile_dirs = [resolve_legacy_tile_cache_dir(layout, d, representation) for d in ds_specs]
        tile_cache_ok = all(_non_empty_cache_dir(p) for p in tile_dirs)
        tile_detail = "; ".join(f"{d.dataset_id}={'ok' if _non_empty_cache_dir(p) else 'missing'}" for d, p in zip(ds_specs, tile_dirs))

    if representation.condition != "FF" and (not representation.wsi_eaf_checkpoint or not (layout.root / representation.wsi_eaf_checkpoint).exists()):
        unresolved_model = True
    wsi_dirs = [resolve_legacy_teacher_cache_dir(layout, d, representation) for d in ds_specs]
    wsi_cache_ok = all(_non_empty_cache_dir(p) for p in wsi_dirs)
    wsi_detail = "; ".join(f"{d.dataset_id}={'cached' if _non_empty_cache_dir(p) else 'not-cached'}" for d, p in zip(ds_specs, wsi_dirs))

    # ID JOIN (only meaningful once labels + at least one cache side resolvable)
    id_join_ok = True
    id_join_detail = "not checked (labels or cache unavailable)"
    if labels_ok and not task.split_source and task.benchmark_family == "external":
        overlaps = []
        for d, wdir in zip(ds_specs, wsi_dirs):
            col = task.raw_target_columns.get(d.dataset_id)
            lf = _labels_file(layout, d, col) if col else None
            if lf is None or not _non_empty_cache_dir(wdir):
                continue
            label_ids = _slide_ids_from_labels(lf)
            cache_ids = _slide_ids_from_cache(wdir)
            if not cache_ids:
                continue
            overlap = len(label_ids & cache_ids)
            overlaps.append((d.dataset_id, overlap, len(label_ids)))
        if overlaps:
            id_join_detail = "; ".join(f"{d}:{o}/{n} labeled slides found in cache" for d, o, n in overlaps)
            id_join_ok = all(o > 0 for _, o, _ in overlaps)

    # EVALUATOR -- is there an implementation for task.evaluation_protocol at
    # all? Independent of whether the data/splits themselves are fine.
    evaluator_ok = task.evaluation_protocol != "survival_NOT_READY"

    # STATUS
    if not raw_ok:
        status = "BLOCKED_RAW"
        detail = f"missing/unavailable raw for: {raw_missing}"
    elif unresolved_model:
        status = "UNRESOLVED_MODEL"
        detail = "declared EAF checkpoint path does not exist on disk"
    elif not labels_ok:
        status = "BLOCKED_LABELS"
        detail = label_detail
    elif not splits_ok:
        status = "BLOCKED_SPLITS"
        detail = split_detail
    elif not evaluator_ok:
        status = "BLOCKED_EVALUATOR"
        detail = f"raw/labels/splits are all resolved, but no evaluator is implemented for evaluation_protocol={task.evaluation_protocol!r}"
    elif not id_join_ok:
        status = "BLOCKED_ID_JOIN"
        detail = id_join_detail
    elif not tile_cache_ok:
        status = "READY_AFTER_PREPROCESSING"
        detail = f"tile cache missing: {tile_detail}"
    elif not wsi_cache_ok:
        status = "READY_AFTER_INFERENCE"
        detail = f"WSI representation cache missing: {wsi_detail}"
    else:
        status = "READY"
        detail = "raw/labels/splits/caches all resolved"

    return CellReport(
        task_id=task.task_id,
        representation_id=representation.representation_id,
        raw="ok" if raw_ok else "missing",
        labels="ok" if labels_ok else "missing",
        splits="ok" if splits_ok else "missing",
        tile_cache="ok" if tile_cache_ok else "missing",
        wsi_representation="ok" if wsi_cache_ok else "missing",
        id_join="ok" if id_join_ok else "missing",
        status=status,
        detail=detail,
    )


# Statuses --strict treats as hard failures (exit 1). READY/READY_AFTER_* are
# never failures on their own -- a missing cache is expected work, not a
# metadata defect.
_STRICT_FAIL_STATUSES = {
    "BLOCKED_RAW", "BLOCKED_LABELS", "BLOCKED_SPLITS", "BLOCKED_ID_JOIN",
    "BLOCKED_EVALUATOR", "UNSUPPORTED_FORMAT", "UNRESOLVED_MODEL",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--representation", action="append", default=None, help="Repeatable; defaults to all declared representations")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--format", choices=("table", "json"), default="table")
    parser.add_argument(
        "--strict", action="store_true",
        help="Exit non-zero on any BLOCKED_*/UNRESOLVED_MODEL/UNSUPPORTED_FORMAT status, "
        "duplicate label rows, train/test patient leakage, fold leakage, or a "
        "representation/checkpoint tile-pairing mismatch. Missing caches "
        "(READY_AFTER_INFERENCE/READY_AFTER_PREPROCESSING) do not fail strict mode.",
    )
    args = parser.parse_args()

    registry = load_and_validate()
    if not registry.is_valid:
        print("registry validation FAILED:", file=sys.stderr)
        for err in registry.errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    if args.benchmark not in registry.benchmarks:
        print(f"unknown benchmark {args.benchmark!r}; declared={sorted(registry.benchmarks)}", file=sys.stderr)
        return 2
    manifest = registry.benchmarks[args.benchmark]

    layout = StoreLayout.from_root(args.data_root)
    rep_ids = args.representation or sorted(registry.representations)
    reports: list[CellReport] = []
    for task_id in manifest.tasks:
        task = registry.tasks[task_id]
        for requested_rep_id in rep_ids:
            rep_id = requested_rep_id
            if rep_id == "eaf_final":
                from src.wsi_pipeline.metadata_registry import resolve_eaf_final
                resolved = resolve_eaf_final(registry.representations)
                if resolved is None:
                    print(f"eaf_final is unresolved, skipping", file=sys.stderr)
                    continue
                rep_id = resolved
            if rep_id not in registry.representations:
                print(f"unknown representation {rep_id!r}, skipping", file=sys.stderr)
                continue
            rep = registry.representations[rep_id]
            report = audit_task(task, rep, registry.datasets, layout)
            if requested_rep_id == "eaf_final":
                report.representation_id = f"eaf_final->{rep_id}"
            reports.append(report)

    strict_failures: list[str] = []
    if args.strict:
        from src.wsi_pipeline.slide_identity import audit_benchmark_identity

        for r in reports:
            if r.status in _STRICT_FAIL_STATUSES:
                strict_failures.append(f"{r.task_id}/{r.representation_id}: status={r.status} ({r.detail})")
        identity = audit_benchmark_identity(args.benchmark, registry, layout)
        strict_failures += [f"duplicate label row: {d}" for d in identity.duplicate_labels]
        strict_failures += [f"train/test patient leakage: {task}={ps}" for task, ps in identity.train_test_patient_overlap.items()]
        strict_failures += [f"fold patient leakage: {fold}={ps}" for fold, ps in identity.fold_patient_overlap.items()]
        strict_failures += [f"registry validation: {e}" for e in registry.errors]

    if args.format == "json":
        print(json.dumps([asdict(r) for r in reports], indent=2))
        if args.strict:
            print(json.dumps({"strict_failures": strict_failures}, indent=2), file=sys.stderr)
        return 1 if strict_failures else 0

    header = f"{'task':40} {'representation':18} {'raw':8} {'labels':8} {'splits':8} {'tile':8} {'wsi':8} {'idjoin':8} {'status':28}"
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.task_id:40} {r.representation_id:18} {r.raw:8} {r.labels:8} {r.splits:8} "
            f"{r.tile_cache:8} {r.wsi_representation:8} {r.id_join:8} {r.status:28}"
        )
        if r.detail:
            print(f"    {r.detail}")

    counts: dict[str, int] = {}
    for r in reports:
        counts[r.status] = counts.get(r.status, 0) + 1
    print()
    print(f"summary for {args.benchmark}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if args.strict:
        print(f"\n--strict: {len(strict_failures)} failure(s)")
        for f in strict_failures:
            print(f"  - {f}")
    return 1 if strict_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
