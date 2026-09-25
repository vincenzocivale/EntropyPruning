from __future__ import annotations

from pathlib import Path

from src.wsi_pipeline import result_schema as rs


def test_classification_row_fields_match_schema() -> None:
    row = rs.ClassificationPredictionRow(
        benchmark_id="external_v1", task_id="t1", representation_id="r1",
        checkpoint_provenance="ckpt.pt", slide_uid="ds:s1", case_id="c1",
        patient_id="c1", fold="fold_0", split="test", seed=42,
        y_true="0", y_score=0.7, y_pred="1",
    )
    assert set(row.as_row()) == set(rs.CLASSIFICATION_FIELDS)


def test_survival_row_fields_match_schema() -> None:
    row = rs.SurvivalPredictionRow(
        benchmark_id="pathobench_core_v1", task_id="t2", representation_id="r1",
        checkpoint_provenance="ckpt.pt", slide_uid="ds:s1", case_id="c1",
        patient_id="c1", fold="fold_0", split="test", seed=42,
        event=1, time=100.0, risk_score=0.3,
    )
    assert set(row.as_row()) == set(rs.SURVIVAL_FIELDS)


def test_sha256_of_file_and_text(tmp_path: Path) -> None:
    p = tmp_path / "f.txt"
    p.write_text("hello")
    h1 = rs.sha256_of_file(p)
    h2 = rs.sha256_of_text("hello")
    assert h1 == h2
    assert rs.sha256_of_file(tmp_path / "missing.txt") is None


def test_run_provenance_build_captures_hashes(tmp_path: Path, monkeypatch) -> None:
    from src.data.wsi.layout import StoreLayout
    from src.wsi_pipeline.metadata_registry import BenchmarkManifest, TaskSpec, RepresentationSpec

    layout = StoreLayout.from_root(tmp_path)
    ckpt = tmp_path / "checkpoints" / "fake.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"weights")

    manifest = BenchmarkManifest(benchmark_id="b", family="external", status="frozen", description="d", frozen_at="2026-01-01", tasks=("t1",))
    task = TaskSpec(
        task_id="t1", benchmark_family="external", task_type="binary_classification",
        evaluation_protocol="eagle_fig2_external", train_datasets=("a",), test_datasets=("b",),
        canonical_target="x", raw_target_columns={}, case_grouping="patient", metrics=("auroc",),
    )
    rep = RepresentationSpec(representation_id="r1", condition="EE", wsi_eaf_checkpoint="checkpoints/fake.pt")

    prov = rs.RunProvenance.build(
        repo_root=Path(__file__).resolve().parents[2], benchmark_id="b", task_id="t1",
        representation_id="r1", benchmark_manifest=manifest, task=task, representation=rep,
        layout=layout, split_source=None, command="run_benchmark.py --execute", config={"seed": 42},
    )
    assert prov.representation_checkpoint_hashes["wsi_eaf_checkpoint"] == rs.sha256_of_file(ckpt)
    assert prov.benchmark_manifest_hash is not None
    assert prov.task_definition_hash is not None
    assert prov.timestamp_utc


def test_run_provenance_build_minimal_and_write(tmp_path: Path) -> None:
    ckpt = tmp_path / "checkpoints" / "fake.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"weights")
    split = tmp_path / "splits" / "k=all.tsv"
    split.parent.mkdir(parents=True)
    split.write_text("slide\tfold\n")

    prov = rs.RunProvenance.build_minimal(
        repo_root=Path(__file__).resolve().parents[2],
        benchmark_id="pathobench_core_v1", task_id="t1", representation_id="src01_keep15",
        evaluator="strict_linear_probe", aggregation_method="mean_per_fold_metric",
        classifier_spec={"C": 1.0}, checkpoint_paths={"wsi_eaf_checkpoint": ckpt},
        split_path=split, command="run_benchmark.py --execute", config={"dispatch_status": "EXECUTED"},
    )
    assert prov.schema == "eaf.wsi_eval_run.v1"
    assert prov.representation_checkpoint_hashes["wsi_eaf_checkpoint"] == rs.sha256_of_file(ckpt)
    assert prov.split_identity_hash == rs.sha256_of_file(split)
    assert prov.config["evaluator"] == "strict_linear_probe"
    assert prov.config["aggregation_method"] == "mean_per_fold_metric"
    assert prov.config["classifier_spec"] == {"C": 1.0}

    out_dir = tmp_path / "results" / "wsi_evaluation" / "strict_linear_probe" / "pathobench_core_v1" / "t1"
    written = prov.write(out_dir)
    assert written == out_dir / "run_provenance.json"
    assert written.exists()
    import json
    loaded = json.loads(written.read_text())
    assert loaded["task_id"] == "t1"
    assert loaded["schema"] == "eaf.wsi_eval_run.v1"


def test_run_provenance_build_minimal_handles_missing_checkpoint(tmp_path: Path) -> None:
    prov = rs.RunProvenance.build_minimal(
        repo_root=Path(__file__).resolve().parents[2],
        benchmark_id="external_v1", task_id="t2", representation_id="",
        checkpoint_paths={"wsi_eaf_checkpoint": None}, split_path=None,
    )
    assert prov.representation_checkpoint_hashes["wsi_eaf_checkpoint"] is None
    assert prov.split_identity_hash is None
