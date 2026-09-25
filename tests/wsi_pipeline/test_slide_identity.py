"""Unit tests for src/wsi_pipeline/slide_identity.py (Phase 1.5, Section 3).

No GPU, no real WSIs: everything is synthetic CSV/TSV fixtures under tmp_path.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.data.wsi.layout import StoreLayout
from src.wsi_pipeline import metadata_registry as mr
from src.wsi_pipeline import slide_identity as si


def _write_csv(path: Path, header: list[str], rows: list[list[str]], delimiter: str = ",") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter=delimiter)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "wsi_root"
    # External task fixtures
    _write_csv(
        root / "datasets/downstream/wsi_level/TCGA-X/labels/fake_mutation.csv",
        ["slide_id", "label"],
        [["TCGA-AA-1111-01", "0"], ["TCGA-AA-1111-02", "0"], ["TCGA-BB-2222-01", "1"]],
    )
    _write_csv(
        root / "datasets/downstream/wsi_level/CPTAC-X/labels/Fake_Mutation.csv",
        ["slide_id", "label"],
        [["C3N-0001", "0"], ["C3N-0001", "0"], ["C3N-0002", "1"]],  # duplicate row on purpose
    )
    # PathoBench task fixture: 5-fold, one leaked patient in fold_0
    _write_csv(
        root / "datasets/downstream/wsi_level/pathobench_v1/splits/fakebench/faketask/k=all.tsv",
        ["case_id", "slide_id", "faketask", "fold_0", "fold_1"],
        [
            ["p1", "s1", "0", "train", "train"],
            ["p1", "s2", "0", "test", "train"],  # same patient p1 in both train & test of fold_0 only
            ["p2", "s3", "1", "train", "train"],
            ["p3", "s4", "1", "test", "test"],
        ],
        delimiter="\t",
    )
    return root


@pytest.fixture
def synthetic_registry(synthetic_root: Path) -> mr.MetadataRegistry:
    datasets = {
        "ds_train": mr.DatasetSpec(
            dataset_id="ds_train", source_family="fake", role="downstream",
            raw_path="datasets/downstream/wsi_level/TCGA-X", raw_format="svs",
            cancer_type="X", availability="available",
            labels_path="datasets/downstream/wsi_level/TCGA-X/labels",
        ),
        "ds_test": mr.DatasetSpec(
            dataset_id="ds_test", source_family="fake", role="downstream",
            raw_path="datasets/downstream/wsi_level/CPTAC-X", raw_format="dicom_sm",
            cancer_type="X", availability="available",
            labels_path="datasets/downstream/wsi_level/CPTAC-X/labels",
        ),
        "ds_pb": mr.DatasetSpec(
            dataset_id="ds_pb", source_family="fake", role="downstream",
            raw_path="datasets/downstream/wsi_level/fakebench", raw_format="svs",
            cancer_type="X", availability="available",
        ),
    }
    tasks = {
        "ext_task": mr.TaskSpec(
            task_id="ext_task", benchmark_family="external", task_type="binary_classification",
            evaluation_protocol="eagle_fig2_external", train_datasets=("ds_train",), test_datasets=("ds_test",),
            canonical_target="fake_mutation",
            raw_target_columns={"ds_train": "fake_mutation", "ds_test": "Fake_Mutation"},
            case_grouping="patient", metrics=("auroc",),
        ),
        "pb_task": mr.TaskSpec(
            task_id="pb_task", benchmark_family="pathobench", task_type="binary_classification",
            evaluation_protocol="linear_probe_kfold", train_datasets=("ds_pb",), test_datasets=(),
            canonical_target="faketask", raw_target_columns={"ds_pb": "faketask"},
            case_grouping="patient", metrics=("macro_ovr_auc",),
            split_source="datasets/downstream/wsi_level/pathobench_v1/splits/fakebench/faketask/k=all.tsv",
        ),
    }
    benchmarks = {
        "bench": mr.BenchmarkManifest(
            benchmark_id="bench", family="mixed", status="frozen", description="test",
            frozen_at="2026-01-01", tasks=("ext_task", "pb_task"),
        )
    }
    return mr.MetadataRegistry(datasets=datasets, tasks=tasks, benchmarks=benchmarks, representations={}, errors=())


def test_patient_id_of_truncates_tcga_barcode() -> None:
    ds = mr.DatasetSpec(dataset_id="x", source_family="tcga", role="downstream", raw_path="", raw_format="svs", cancer_type="X", availability="available")
    assert si.patient_id_of(ds, "TCGA-AA-1111-01") == "TCGA-AA-1111"
    assert si.patient_id_of(ds, "TCGA-AA-1111-02") == "TCGA-AA-1111"


def test_patient_id_of_passthrough_for_non_tcga() -> None:
    ds = mr.DatasetSpec(dataset_id="x", source_family="cptac", role="downstream", raw_path="", raw_format="dicom_sm", cancer_type="X", availability="available")
    assert si.patient_id_of(ds, "C3N-0001") == "C3N-0001"


def test_audit_detects_duplicate_label_row(synthetic_registry: mr.MetadataRegistry, synthetic_root: Path) -> None:
    layout = StoreLayout.from_root(synthetic_root)
    report = si.audit_benchmark_identity("bench", synthetic_registry, layout)
    assert any("C3N-0001" in d for d in report.duplicate_labels)
    assert not report.is_clean


def test_audit_detects_fold_patient_leakage(synthetic_registry: mr.MetadataRegistry, synthetic_root: Path) -> None:
    layout = StoreLayout.from_root(synthetic_root)
    report = si.audit_benchmark_identity("bench", synthetic_registry, layout)
    assert "pb_task:fold_0" in report.fold_patient_overlap
    assert "p1" in report.fold_patient_overlap["pb_task:fold_0"]
    # fold_1 has no leakage
    assert "pb_task:fold_1" not in report.fold_patient_overlap


def test_audit_train_test_disjoint_when_namespaces_differ(synthetic_registry: mr.MetadataRegistry, synthetic_root: Path) -> None:
    layout = StoreLayout.from_root(synthetic_root)
    report = si.audit_benchmark_identity("bench", synthetic_registry, layout)
    assert "ext_task" not in report.train_test_patient_overlap


def test_audit_flags_actual_train_test_patient_overlap(synthetic_root: Path, synthetic_registry: mr.MetadataRegistry) -> None:
    # Reuse the same raw slide id on both sides -- must be caught.
    _write_csv(
        synthetic_root / "datasets/downstream/wsi_level/CPTAC-X/labels/Fake_Mutation.csv",
        ["slide_id", "label"],
        [["TCGA-AA-1111-01", "1"]],
    )
    layout = StoreLayout.from_root(synthetic_root)
    report = si.audit_benchmark_identity("bench", synthetic_registry, layout)
    assert "ext_task" in report.train_test_patient_overlap
    assert "TCGA-AA-1111" in report.train_test_patient_overlap["ext_task"]


def test_slide_uid_reuse_across_tasks_is_informational_not_an_error(synthetic_registry: mr.MetadataRegistry, synthetic_root: Path) -> None:
    layout = StoreLayout.from_root(synthetic_root)
    # Make ext_task and a second task share the same dataset+slide.
    synthetic_registry.tasks["ext_task_2"] = mr.TaskSpec(
        task_id="ext_task_2", benchmark_family="external", task_type="binary_classification",
        evaluation_protocol="eagle_fig2_external", train_datasets=("ds_train",), test_datasets=("ds_test",),
        canonical_target="other", raw_target_columns={"ds_train": "fake_mutation", "ds_test": "Fake_Mutation"},
        case_grouping="patient", metrics=("auroc",),
    )
    synthetic_registry.benchmarks["bench"] = mr.BenchmarkManifest(
        benchmark_id="bench", family="mixed", status="frozen", description="test",
        frozen_at="2026-01-01", tasks=("ext_task", "ext_task_2", "pb_task"),
    )
    report = si.audit_benchmark_identity("bench", synthetic_registry, layout)
    assert report.slide_uid_reused_across_tasks
    # Reuse across tasks must not itself make the report unclean once the
    # duplicate-row bug is fixed.
    assert "duplicate_slide_uids" not in report.slide_uid_reused_across_tasks
