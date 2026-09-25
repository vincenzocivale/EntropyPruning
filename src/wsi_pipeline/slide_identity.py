"""Metadata-only slide identity manifest + validation (Phase 1.5, Section 3).

Builds a lightweight manifest (slide_uid, case_id, patient_id) from the
*labels/split files already on disk* for a benchmark's tasks -- never opens
or reads a WSI pixel. Used to check global slide_uid uniqueness, case/patient
ID normalization, TCGA-train/CPTAC-test patient disjointness, PathoBench
fold-level patient disjointness, and duplicate-label detection.

Deliberately narrower than a full raw-directory crawl: the manifest is built
from what labels/splits declare, not from globbing every raw dataset
directory (some, e.g. CPTAC DICOM, are large enough that a full crawl is its
own job). This is documented as a Phase 1.5 scope limitation, not silently
assumed.
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from src.data.wsi.layout import StoreLayout
from src.wsi_pipeline.metadata_registry import DatasetSpec, MetadataRegistry, TaskSpec

_TCGA_BARCODE_RE = re.compile(r"^TCGA-([0-9A-Za-z]{2})-([0-9A-Za-z]{4})")


def patient_id_of(dataset: DatasetSpec, case_or_slide_id: str) -> str:
    """Normalize a raw case/slide id to a patient id, per source_family.

    TCGA: truncate the barcode to the first two barcode groups
    (`TCGA-XX-XXXX`), matching the same truncation evaluate_wsi_downstream.py
    already uses for patient grouping. Everything else: the dataset's own
    case_id is already patient-granular (one row per case/patient in the
    label/split files audited here), used as-is.
    """
    match = _TCGA_BARCODE_RE.match(case_or_slide_id)
    if match:
        return f"TCGA-{match.group(1)}-{match.group(2)}"
    return case_or_slide_id


@dataclass
class SlideRecord:
    slide_uid: str
    dataset_id: str
    slide_id: str
    case_id: str
    patient_id: str
    task_id: str
    source_file: str


@dataclass
class IdentityAuditReport:
    benchmark_id: str
    records: list[SlideRecord] = field(default_factory=list)
    duplicate_slide_uids: list[str] = field(default_factory=list)
    duplicate_labels: list[str] = field(default_factory=list)
    cross_dataset_slide_id_collisions: list[str] = field(default_factory=list)
    slide_uid_reused_across_tasks: list[str] = field(default_factory=list)
    train_test_patient_overlap: dict[str, list[str]] = field(default_factory=dict)
    fold_patient_overlap: dict[str, list[str]] = field(default_factory=dict)
    malformed_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not (
            self.duplicate_slide_uids
            or self.duplicate_labels
            or self.train_test_patient_overlap
            or self.fold_patient_overlap
            or self.errors
        )


def _read_external_labels(layout: StoreLayout, dataset: DatasetSpec, column: str) -> list[tuple[str, str]]:
    labels_dir = dataset.resolve_labels_path(layout)
    if labels_dir is None:
        return []
    path = labels_dir / f"{column}.csv"
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        return [(row[0], row[1]) for row in reader if len(row) >= 2]


def _read_split_rows(layout: StoreLayout, task: TaskSpec) -> tuple[list[dict[str, str]], list[str]]:
    if not task.split_source:
        return [], []
    path = layout.root / task.split_source
    if not path.exists():
        return [], []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows = list(reader)
    fold_cols = [c for c in (reader.fieldnames or []) if c.startswith("fold_")]
    return rows, fold_cols


def audit_external_task(
    report: IdentityAuditReport, task: TaskSpec, registry: MetadataRegistry, layout: StoreLayout
) -> None:
    train_patients: set[str] = set()
    test_patients: set[str] = set()
    for ds_id in task.train_datasets + task.test_datasets:
        dataset = registry.datasets.get(ds_id)
        if dataset is None:
            report.errors.append(f"{task.task_id}: unknown dataset_id={ds_id!r}")
            continue
        column = task.raw_target_columns.get(ds_id)
        if column is None:
            continue
        rows = _read_external_labels(layout, dataset, column)
        seen: Counter[str] = Counter()
        for slide_id, _label in rows:
            seen[slide_id] += 1
            slide_uid = f"{ds_id}:{slide_id}"
            patient = patient_id_of(dataset, slide_id)
            report.records.append(
                SlideRecord(slide_uid, ds_id, slide_id, slide_id, patient, task.task_id, f"{ds_id}/labels/{column}.csv")
            )
            (train_patients if ds_id in task.train_datasets else test_patients).add(patient)
        dup = [f"{task.task_id}:{ds_id}/{column}.csv:{sid}(x{n})" for sid, n in seen.items() if n > 1]
        report.duplicate_labels.extend(dup)

    overlap = sorted(train_patients & test_patients)
    if overlap:
        report.train_test_patient_overlap[task.task_id] = overlap


def audit_pathobench_task(
    report: IdentityAuditReport, task: TaskSpec, registry: MetadataRegistry, layout: StoreLayout
) -> None:
    rows, fold_cols = _read_split_rows(layout, task)
    if not rows:
        return
    ds_id = task.train_datasets[0] if task.train_datasets else "unknown"
    seen: Counter[str] = Counter()
    for row in rows:
        slide_id = row.get("slide_id", "")
        case_id = row.get("case_id", slide_id)
        seen[slide_id] += 1
        dataset = registry.datasets.get(ds_id)
        patient = patient_id_of(dataset, case_id) if dataset else case_id
        report.records.append(
            SlideRecord(f"{ds_id}:{slide_id}", ds_id, slide_id, case_id, patient, task.task_id, task.split_source or "")
        )
    dup = [f"{task.task_id}:{task.split_source}:{sid}(x{n})" for sid, n in seen.items() if n > 1]
    report.duplicate_labels.extend(dup)

    for fold_col in fold_cols:
        train_p = {patient_id_of(registry.datasets.get(ds_id), r["case_id"]) for r in rows if r.get(fold_col) == "train"}
        test_p = {patient_id_of(registry.datasets.get(ds_id), r["case_id"]) for r in rows if r.get(fold_col) == "test"}
        overlap = sorted(train_p & test_p)
        if overlap:
            report.fold_patient_overlap[f"{task.task_id}:{fold_col}"] = overlap


def audit_benchmark_identity(benchmark_id: str, registry: MetadataRegistry, layout: StoreLayout) -> IdentityAuditReport:
    report = IdentityAuditReport(benchmark_id=benchmark_id)
    if benchmark_id not in registry.benchmarks:
        report.errors.append(f"unknown benchmark_id={benchmark_id!r}")
        return report
    manifest = registry.benchmarks[benchmark_id]
    for task_id in manifest.tasks:
        task = registry.tasks.get(task_id)
        if task is None:
            report.errors.append(f"unknown task_id={task_id!r} referenced by {benchmark_id!r}")
            continue
        if task.benchmark_family == "external":
            audit_external_task(report, task, registry, layout)
        else:
            audit_pathobench_task(report, task, registry, layout)

    # slide_uid uniqueness is checked PER TASK: a slide_uid repeating within
    # the same task's label/split rows is a real duplicate-row bug (also
    # caught by duplicate_labels above). A slide_uid appearing in *more than
    # one task* of the same benchmark is expected, normal cache reuse (see
    # docs/wsi_evaluation.md Section 14 -- one representation cache serving
    # several tasks) and is reported separately, not as an error.
    per_task_uid_counts: dict[str, Counter[str]] = defaultdict(Counter)
    uid_tasks: dict[str, set[str]] = defaultdict(set)
    for r in report.records:
        per_task_uid_counts[r.task_id][r.slide_uid] += 1
        uid_tasks[r.slide_uid].add(r.task_id)
    report.duplicate_slide_uids = sorted(
        f"{task_id}:{uid}(x{n})"
        for task_id, counts in per_task_uid_counts.items()
        for uid, n in counts.items()
        if n > 1
    )
    report.slide_uid_reused_across_tasks = sorted(
        f"{uid} in {sorted(tasks)}" for uid, tasks in uid_tasks.items() if len(tasks) > 1
    )

    slide_id_datasets: dict[str, set[str]] = defaultdict(set)
    for r in report.records:
        slide_id_datasets[r.slide_id].add(r.dataset_id)
    report.cross_dataset_slide_id_collisions = sorted(
        f"{sid} in {sorted(dsids)}" for sid, dsids in slide_id_datasets.items() if len(dsids) > 1
    )

    return report
