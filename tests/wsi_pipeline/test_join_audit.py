from __future__ import annotations

import csv
from pathlib import Path

from src.data.wsi.layout import StoreLayout
from src.wsi_pipeline import metadata_registry as mr
from src.wsi_pipeline.join_audit import audit_task_join


def _write_csv(path: Path, rows: list[list[str]], header: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def test_join_audit_counts_raw_label_and_missing_cache(tmp_path: Path) -> None:
    root = tmp_path / "wsi_root"
    layout = StoreLayout.from_root(root)

    # raw manifest (pre-built, as build_raw_slide_manifest.py would write it)
    raw_dir = layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests"
    raw_dir.mkdir(parents=True)
    _write_csv(
        raw_dir / "ds_a.csv",
        [["ds_a:s1", "ds_a", "s1", "c1", "c1", "/x/s1", "svs", "True", "10", "src"],
         ["ds_a:s2", "ds_a", "s2", "c2", "c2", "/x/s2", "svs", "True", "10", "src"],
         ["ds_a:s3", "ds_a", "s3", "c3", "c3", "/x/s3", "svs", "False", "0", "src"]],
        ["slide_uid", "dataset_id", "raw_slide_id", "case_id", "patient_id", "raw_path", "raw_format", "file_exists", "file_size", "source"],
    )

    # labels: s1, s2 labeled; s2 has no raw entry counterpart issue is fine, s4 label has no raw
    labels_dir = root / "labels_a"
    _write_csv(labels_dir / "mytask.csv", [["s1", "0"], ["s2", "1"], ["s4", "1"]], ["slide_id", "label"])

    datasets = {
        "ds_a": mr.DatasetSpec(
            dataset_id="ds_a", source_family="fake", role="downstream", raw_path="raw_a",
            raw_format="svs", cancer_type="X", availability="available", labels_path="labels_a",
        )
    }
    task = mr.TaskSpec(
        task_id="t1", benchmark_family="external", task_type="binary_classification",
        evaluation_protocol="eagle_fig2_external", train_datasets=("ds_a",), test_datasets=(),
        canonical_target="mytask", raw_target_columns={"ds_a": "mytask"}, case_grouping="patient", metrics=("auroc",),
    )
    registry = mr.MetadataRegistry(datasets=datasets, tasks={"t1": task}, benchmarks={}, representations={}, errors=())
    ff = mr.RepresentationSpec(representation_id="full_tile__full_wsi", condition="FF")

    report = audit_task_join(task, registry, layout, ff, None)
    assert report.n_raw == 2  # only file_exists=True rows count
    assert report.n_labeled == 3
    assert report.n_raw_label == 2  # s1, s2 -- s4 has no raw entry
    assert "s4" in report.sample_unmatched_labels
    assert report.n_ff == 0  # no cache dir exists
    assert report.n_complete_ff == 0


def test_join_audit_reports_raw_manifest_missing_gracefully(tmp_path: Path) -> None:
    root = tmp_path / "wsi_root"
    layout = StoreLayout.from_root(root)
    labels_dir = root / "labels_a"
    _write_csv(labels_dir / "mytask.csv", [["s1", "0"]], ["slide_id", "label"])
    datasets = {
        "ds_a": mr.DatasetSpec(
            dataset_id="ds_a", source_family="fake", role="downstream", raw_path="raw_a",
            raw_format="svs", cancer_type="X", availability="available", labels_path="labels_a",
        )
    }
    task = mr.TaskSpec(
        task_id="t1", benchmark_family="external", task_type="binary_classification",
        evaluation_protocol="eagle_fig2_external", train_datasets=("ds_a",), test_datasets=(),
        canonical_target="mytask", raw_target_columns={"ds_a": "mytask"}, case_grouping="patient", metrics=("auroc",),
    )
    registry = mr.MetadataRegistry(datasets=datasets, tasks={"t1": task}, benchmarks={}, representations={}, errors=())
    ff = mr.RepresentationSpec(representation_id="full_tile__full_wsi", condition="FF")
    report = audit_task_join(task, registry, layout, ff, None)
    assert report.raw_manifest_available is False
    assert "raw manifest not built yet" in report.notes
