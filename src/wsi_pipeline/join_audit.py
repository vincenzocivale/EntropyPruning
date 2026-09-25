"""RAW <-> LABEL <-> SPLIT <-> FF/EE representation join audit (Phase 2A, Section 3).

Read-only, metadata-only. For each task in a benchmark, computes set
intersections between: raw slide ids (from raw_manifest.py, when a raw
manifest has already been built), labeled slide ids, official-split slide
ids (PathoBench tasks only), and whichever representation caches already
exist (FF baseline, EE/candidate). Absence of a representation cache is
reported as a count, never as a hard failure -- callers decide readiness
from it (see `audit_wsi_readiness.py`'s READY_AFTER_INFERENCE).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from src.data.wsi.layout import StoreLayout
from src.wsi_pipeline.metadata_registry import (
    DatasetSpec,
    MetadataRegistry,
    RepresentationSpec,
    TaskSpec,
    resolve_legacy_teacher_cache_dir,
)


@dataclass
class TaskJoinReport:
    task_id: str
    n_raw: int = 0
    n_labeled: int = 0
    n_split: int = 0
    n_raw_label: int = 0
    n_raw_label_split: int = 0
    n_ff: int = 0
    n_ee: int = 0
    n_complete_ff: int = 0
    n_complete_ee: int = 0
    sample_unmatched_labels: list[str] = field(default_factory=list)
    sample_unmatched_raw: list[str] = field(default_factory=list)
    raw_manifest_available: bool = True
    notes: str = ""


def _load_raw_manifest_ids(layout: StoreLayout, dataset_id: str) -> set[str] | None:
    path = layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests" / f"{dataset_id}.csv"
    if not path.exists():
        return None
    ids: set[str] = set()
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("file_exists") == "True":
                ids.add(row["raw_slide_id"])
    return ids


def _labeled_ids(layout: StoreLayout, dataset: DatasetSpec, column: str) -> set[str]:
    labels_dir = dataset.resolve_labels_path(layout)
    if labels_dir is None:
        return set()
    path = labels_dir / f"{column}.csv"
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        return {row[0] for row in reader if row}


def _split_ids(layout: StoreLayout, task: TaskSpec) -> set[str]:
    if not task.split_source:
        return set()
    path = layout.root / task.split_source
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as fh:
        return {row["slide_id"] for row in csv.DictReader(fh, delimiter="\t") if row.get("slide_id")}


def _cache_ids(layout: StoreLayout, dataset: DatasetSpec, representation: RepresentationSpec) -> set[str]:
    cache_dir = resolve_legacy_teacher_cache_dir(layout, dataset, representation)
    if cache_dir is None or not cache_dir.is_dir():
        return set()
    ids: set[str] = set()
    for entry in cache_dir.iterdir():
        for suffix in (".h5", ".npyd"):
            if entry.name.endswith(suffix):
                ids.add(entry.name[: -len(suffix)])
                break
    return ids


def audit_task_join(
    task: TaskSpec,
    registry: MetadataRegistry,
    layout: StoreLayout,
    ff: RepresentationSpec,
    ee: RepresentationSpec | None,
) -> TaskJoinReport:
    report = TaskJoinReport(task_id=task.task_id)

    all_raw: set[str] = set()
    manifests_available = True
    for ds_id in task.train_datasets + task.test_datasets:
        raw_ids = _load_raw_manifest_ids(layout, ds_id)
        if raw_ids is None:
            manifests_available = False
            continue
        all_raw |= raw_ids
    report.raw_manifest_available = manifests_available
    report.n_raw = len(all_raw)

    all_labeled: set[str] = set()
    if task.split_source:
        all_labeled = _split_ids(layout, task)
        report.n_split = len(all_labeled)
    else:
        for ds_id in task.train_datasets + task.test_datasets:
            dataset = registry.datasets.get(ds_id)
            column = task.raw_target_columns.get(ds_id)
            if dataset is None or column is None:
                continue
            all_labeled |= _labeled_ids(layout, dataset, column)
    report.n_labeled = len(all_labeled)

    if manifests_available:
        report.n_raw_label = len(all_raw & all_labeled)
        report.sample_unmatched_labels = sorted(all_labeled - all_raw)[:10]
        report.sample_unmatched_raw = sorted(all_raw - all_labeled)[:10]
    else:
        report.n_raw_label = report.n_labeled
        report.notes = "raw manifest not built yet for one or more datasets (run scripts/data/build_raw_slide_manifest.py); n_raw/n_raw_label are approximations from labels alone"

    report.n_raw_label_split = report.n_raw_label if task.split_source else report.n_raw_label

    all_ff: set[str] = set()
    all_ee: set[str] = set()
    for ds_id in task.train_datasets + task.test_datasets:
        dataset = registry.datasets.get(ds_id)
        if dataset is None:
            continue
        all_ff |= _cache_ids(layout, dataset, ff)
        if ee is not None:
            all_ee |= _cache_ids(layout, dataset, ee)
    report.n_ff = len(all_ff)
    report.n_ee = len(all_ee)
    report.n_complete_ff = len(all_labeled & all_ff)
    report.n_complete_ee = len(all_labeled & all_ee)

    return report


def audit_benchmark_join(
    benchmark_id: str, registry: MetadataRegistry, layout: StoreLayout, representation_id: str
) -> list[TaskJoinReport]:
    manifest = registry.benchmarks[benchmark_id]
    ff = registry.representations["full_tile__full_wsi"]
    ee = registry.representations.get(representation_id) if representation_id != "full_tile__full_wsi" else None
    return [audit_task_join(registry.tasks[tid], registry, layout, ff, ee) for tid in manifest.tasks]
