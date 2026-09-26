"""Unit tests for run_benchmark.py's evaluator identity, PLANNED/NOT_READY
dry-run vocabulary, and real --execute dispatch (Sections 1, 8, 10, 13 of the
WSI evaluation refactor spec).

Exercises the module's functions directly on synthetic plan/task dicts and a
synthetic on-disk cache -- never touches real HISTAI/TCGA/CPTAC/PathoBench
data or caches. Loading the module the same way test_run_benchmark_execute.py
already does (importlib, not `import scripts...`) since scripts/ is not an
importable package.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("h5py")
pytest.importorskip("torch")

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "run_benchmark.py"
spec = importlib.util.spec_from_file_location("run_benchmark_dispatch_test", MODULE_PATH)
run_benchmark = importlib.util.module_from_spec(spec)
sys.modules["run_benchmark_dispatch_test"] = run_benchmark
spec.loader.exec_module(run_benchmark)  # type: ignore[union-attr]

from src.wsi_pipeline.io import WSIOutputRecord, write_wsi_output_record  # noqa: E402


class _FakeLayout:
    def __init__(self, root: Path):
        self.root = root
        self.caches = root / "caches"


def _write_synthetic_embedding(cache_dir: Path, slide_id: str, vector: np.ndarray) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_wsi_output_record(cache_dir / f"{slide_id}.h5", WSIOutputRecord(slide_id=slide_id, slide_embedding=vector))


def _write_synthetic_split(path: Path, rows: list[tuple[str, str, str, str, str]]) -> None:
    """rows: (case_id, slide_id, label, fold_0, fold_1) -- 5 fold_N columns filled identically for simplicity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write("case_id\tslide_id\tTASK\tfold_0\tfold_1\tfold_2\tfold_3\tfold_4\n")
        for case_id, slide_id, label, split0, split1 in rows:
            fh.write(f"{case_id}\t{slide_id}\t{label}\t{split0}\t{split1}\t{split1}\t{split1}\t{split1}\n")


# --------------------------------------------------------------------------
# Evaluator identity + invalid combination rejection (Section 1, 8)
# --------------------------------------------------------------------------


def test_evaluator_for_task_defaults_strict_linear_probe_for_pathobench():
    task = SimpleNamespace(task_type="binary_classification", benchmark_family="pathobench", task_id="t1")
    assert run_benchmark._evaluator_for_task(task, None) == run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE


def test_evaluator_for_task_defaults_eagle_fig2_mlp_for_external():
    task = SimpleNamespace(task_type="binary_classification", benchmark_family="external", task_id="t1")
    assert run_benchmark._evaluator_for_task(task, None) == run_benchmark.EVALUATOR_EAGLE_FIG2_MLP


def test_evaluator_for_task_survival_is_not_ready_regardless_of_request():
    task = SimpleNamespace(task_type="survival", benchmark_family="pathobench", task_id="t1")
    assert run_benchmark._evaluator_for_task(task, run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE) == run_benchmark.STATUS_NOT_READY


def test_eagle_fig2_mlp_rejected_for_pathobench_task():
    task = SimpleNamespace(task_type="binary_classification", benchmark_family="pathobench", task_id="t1")
    with pytest.raises(run_benchmark.InvalidEvaluatorError):
        run_benchmark._evaluator_for_task(task, run_benchmark.EVALUATOR_EAGLE_FIG2_MLP)


def test_strict_linear_probe_accepted_for_external_task_when_explicitly_requested():
    task = SimpleNamespace(task_type="binary_classification", benchmark_family="external", task_id="t1")
    assert run_benchmark._evaluator_for_task(
        task, run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE
    ) == run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE


# --------------------------------------------------------------------------
# PathoBench real in-process dispatch on synthetic data (Section 8, 13)
# --------------------------------------------------------------------------


def test_execute_pathobench_task_reports_ready_for_execution_when_no_cache(tmp_path):
    task = {
        "task_id": "t1", "canonical_target": "TASK",
        "cache_paths": {"ds1": {"wsi_representation_dir": str(tmp_path / "nocache"), "tile_cache_dir": ""}},
        "split_path": str(tmp_path / "split.tsv"),
    }
    layout = _FakeLayout(tmp_path)
    result = run_benchmark._execute_pathobench_task(task, layout)
    assert result["status"] == "READY_FOR_EXECUTION"


def test_execute_pathobench_task_executes_for_real_on_synthetic_cache(tmp_path):
    """This is the real dispatch path: a representation cache IS present on
    disk (fabricated .h5 slide embeddings, never real HISTAI/TCGA/CPTAC/
    PathoBench data), so evaluate_pathobench_classification() actually runs
    and returns real metrics -- not a "would run here" placeholder."""
    cache_dir = tmp_path / "caches" / "wsi_eaf" / "bracs_v1" / "titan" / "bracs"
    rng = np.random.default_rng(0)
    rows = []
    for i in range(20):
        label = "0" if i < 10 else "1"
        sid = f"s{i}"
        vector = (np.zeros(6) if label == "0" else np.ones(6) * 3.0) + rng.normal(scale=0.1, size=6)
        _write_synthetic_embedding(cache_dir, sid, vector.astype(np.float32))
        split_assignment = "train" if i % 2 == 0 else "test"
        rows.append((f"c{i}", sid, label, split_assignment, split_assignment))
    split_path = tmp_path / "splits" / "k=all.tsv"
    _write_synthetic_split(split_path, rows)

    task = {
        "task_id": "pathobench_synthetic", "canonical_target": "TASK",
        "cache_paths": {"bracs": {"wsi_representation_dir": str(cache_dir), "tile_cache_dir": ""}},
        "split_path": str(split_path),
    }
    layout = _FakeLayout(tmp_path)
    result = run_benchmark._execute_pathobench_task(task, layout)
    assert result["status"] == "EXECUTED"
    assert result["result"]["evaluator"] == "strict_linear_probe"
    assert result["result"]["n_folds_ok"] > 0
    assert result["result"]["mean_auroc"] is not None
    assert result["result"]["mean_auroc"] > 0.5  # well-separated synthetic classes


def test_execute_plan_survival_task_stays_not_ready(tmp_path):
    plan = {
        "representation_id": "full_tile__full_wsi",
        "tasks": [{
            "task_id": "pathobench_valentino_os", "evaluator": run_benchmark.STATUS_NOT_READY,
            "evaluation_protocol": "survival_NOT_READY", "cache_paths": {}, "split_path": None,
        }],
    }
    layout = _FakeLayout(tmp_path)
    outcomes = run_benchmark.execute_plan(plan, layout)
    assert outcomes[0]["status"] == "NOT_READY"


# --------------------------------------------------------------------------
# External dispatch: cache-absent -> READY_FOR_EXECUTION, cache-present ->
# real subprocess call (mocked at the subprocess boundary only, since the
# subprocess target already has its own dedicated test suite in
# tests/scripts/test_evaluate_wsi_downstream.py). Section 8, 10, 13.
# --------------------------------------------------------------------------


def test_execute_plan_external_task_ready_for_execution_when_no_cache(tmp_path):
    plan = {
        "representation_id": "full_tile__full_wsi",
        "tasks": [{
            "task_id": "ext1", "evaluator": run_benchmark.EVALUATOR_EAGLE_FIG2_MLP,
            "evaluation_protocol": "eagle_fig2_external", "canonical_target": "biomarker",
            "train_datasets": ["tcga_x"], "test_datasets": ["cptac_x"],
            "cache_paths": {
                "tcga_x": {"wsi_representation_dir": str(tmp_path / "no_such_dir_tcga"), "tile_cache_dir": ""},
                "cptac_x": {"wsi_representation_dir": str(tmp_path / "no_such_dir_cptac"), "tile_cache_dir": ""},
            },
            "split_path": None,
        }],
    }
    layout = _FakeLayout(tmp_path)
    outcomes = run_benchmark.execute_plan(plan, layout)
    assert outcomes[0]["status"] == "READY_FOR_EXECUTION"


def test_execute_plan_external_task_dispatches_subprocess_when_cache_present(tmp_path, monkeypatch):
    tcga_dir = tmp_path / "caches" / "wsi_eaf" / "tcga_v1" / "titan" / "TCGA-X"
    cptac_dir = tmp_path / "caches" / "wsi_eaf" / "cptac_v1" / "titan" / "CPTAC-X"
    _write_synthetic_embedding(tcga_dir, "TCGA-AA-0001-01Z", np.zeros(4, dtype=np.float32))
    _write_synthetic_embedding(cptac_dir, "CPTAC-X_1", np.ones(4, dtype=np.float32))

    plan = {
        "representation_id": "full_tile__full_wsi",
        "tasks": [{
            "task_id": "ext1", "evaluator": run_benchmark.EVALUATOR_EAGLE_FIG2_MLP,
            "evaluation_protocol": "eagle_fig2_external", "canonical_target": "biomarker",
            "train_datasets": ["tcga_x"], "test_datasets": ["cptac_x"],
            "cache_paths": {
                "tcga_x": {"wsi_representation_dir": str(tcga_dir), "tile_cache_dir": ""},
                "cptac_x": {"wsi_representation_dir": str(cptac_dir), "tile_cache_dir": ""},
            },
            "split_path": None,
        }],
    }
    layout = _FakeLayout(tmp_path)

    captured = {}

    class _FakeCompletedProcess:
        returncode = 0
        stdout = "ok\n"
        stderr = ""

    def _fake_run(argv, cwd=None, capture_output=None, text=None):
        captured["argv"] = argv
        return _FakeCompletedProcess()

    monkeypatch.setattr(run_benchmark.subprocess, "run", _fake_run)
    outcomes = run_benchmark.execute_plan(plan, layout)
    assert outcomes[0]["status"] == "EXECUTED"
    assert "--classifier" in captured["argv"] and "mlp" in captured["argv"]
    assert "TCGA-X" in captured["argv"]
    assert "CPTAC-X" in captured["argv"]


# --------------------------------------------------------------------------
# Dry-run status vocabulary never implies execution occurred (Section 8)
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Result namespace: evaluator identity is part of the on-disk path (Section
# 10), so strict_linear_probe and eagle_fig2_mlp results can never collide.
# --------------------------------------------------------------------------


def test_pathobench_execution_writes_result_under_evaluator_namespaced_path(tmp_path):
    cache_dir = tmp_path / "caches" / "wsi_eaf" / "bracs_v1" / "titan" / "bracs"
    rng = np.random.default_rng(3)
    rows = []
    for i in range(20):
        label = "0" if i < 10 else "1"
        sid = f"s{i}"
        vector = (np.zeros(6) if label == "0" else np.ones(6) * 3.0) + rng.normal(scale=0.1, size=6)
        _write_synthetic_embedding(cache_dir, sid, vector.astype(np.float32))
        split_assignment = "train" if i % 2 == 0 else "test"
        rows.append((f"c{i}", sid, label, split_assignment, split_assignment))
    split_path = tmp_path / "splits" / "k=all.tsv"
    _write_synthetic_split(split_path, rows)

    plan = {
        "representation_id": "full_tile__full_wsi",
        "tasks": [{
            "task_id": "pathobench_synthetic", "evaluator": run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE,
            "evaluation_protocol": "linear_probe_kfold", "canonical_target": "TASK",
            "cache_paths": {"bracs": {"wsi_representation_dir": str(cache_dir), "tile_cache_dir": ""}},
            "split_path": str(split_path),
        }],
    }
    layout = _FakeLayout(tmp_path)
    outcomes = run_benchmark.execute_plan(plan, layout)
    assert outcomes[0]["status"] == "EXECUTED"
    result_path = Path(outcomes[0]["result_path"])
    assert "strict_linear_probe" in result_path.parts
    assert "eagle_fig2_mlp" not in result_path.parts
    assert result_path.exists()


def test_dry_run_status_vocabulary_is_planned_or_not_ready():
    assert run_benchmark.STATUS_PLANNED == "PLANNED"
    assert run_benchmark.STATUS_NOT_READY == "NOT_READY"
    assert "DISPATCH" not in run_benchmark.STATUS_PLANNED
    assert "EXECUTE" not in run_benchmark.STATUS_PLANNED


# --------------------------------------------------------------------------
# experiment-id/variant-id wiring: wsi_eval_downstream_conch15_titan
# (full_baseline / eaf_final). run_benchmark.py must always pass both flags
# to evaluate_wsi_downstream.py, identically regardless of evaluator, and
# they must resolve through the REAL, unweakened experiment_registry.py
# validator.
# --------------------------------------------------------------------------

from src.wsi_pipeline.experiment_registry import prepare_experiment_run  # noqa: E402


def _make_external_task(tile_dir=None, wsi_dir=None):
    cache_entry = {"wsi_representation_dir": str(wsi_dir) if wsi_dir else "", "tile_cache_dir": str(tile_dir) if tile_dir else ""}
    return {
        "task_id": "ext1", "evaluation_protocol": "eagle_fig2_external", "canonical_target": "biomarker",
        "train_datasets": ["tcga_x"], "test_datasets": ["cptac_x"],
        "cache_paths": {"tcga_x": cache_entry, "cptac_x": cache_entry},
        "split_path": None,
    }


@pytest.mark.parametrize("evaluator", [run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE, run_benchmark.EVALUATOR_EAGLE_FIG2_MLP])
def test_external_dispatch_full_baseline_carries_experiment_and_variant_id(tmp_path, evaluator):
    wsi_dir = tmp_path / "TCGA-X"
    task = _make_external_task(wsi_dir=wsi_dir)
    layout = _FakeLayout(tmp_path)
    dispatch = run_benchmark._external_dispatch_command(layout, task, "full_tile__full_wsi", evaluator=evaluator)
    argv = dispatch["argv"]
    assert "--experiment-id" in argv and "wsi_eval_downstream_conch15_titan" in argv
    idx = argv.index("--variant-id")
    assert argv[idx + 1] == "full_baseline"


@pytest.mark.parametrize("evaluator", [run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE, run_benchmark.EVALUATOR_EAGLE_FIG2_MLP])
def test_external_dispatch_eaf_final_carries_experiment_and_variant_id(tmp_path, evaluator):
    tile_dir = tmp_path / "TCGA-X"
    task = _make_external_task(tile_dir=tile_dir)
    layout = _FakeLayout(tmp_path)
    dispatch = run_benchmark._external_dispatch_command(
        layout, task, "src01_keep15", evaluator=evaluator, pruned_checkpoint_path="/fake/ckpt.pt",
    )
    argv = dispatch["argv"]
    assert "--experiment-id" in argv and "wsi_eval_downstream_conch15_titan" in argv
    idx = argv.index("--variant-id")
    assert argv[idx + 1] == "eaf_final"


def test_full_baseline_and_eaf_final_dispatch_ids_identical_across_evaluators(tmp_path):
    wsi_dir = tmp_path / "TCGA-X"
    task = _make_external_task(wsi_dir=wsi_dir)
    layout = _FakeLayout(tmp_path)
    d1 = run_benchmark._external_dispatch_command(layout, task, "full_tile__full_wsi", evaluator=run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE)
    d2 = run_benchmark._external_dispatch_command(layout, task, "full_tile__full_wsi", evaluator=run_benchmark.EVALUATOR_EAGLE_FIG2_MLP)

    def _ids(argv):
        return argv[argv.index("--experiment-id") + 1], argv[argv.index("--variant-id") + 1]

    assert _ids(d1["argv"]) == _ids(d2["argv"])
    # only --classifier should differ
    assert "logreg" in d1["argv"] and "mlp" in d2["argv"]


def test_registry_resolves_full_baseline_and_eaf_final_variants_as_ready():
    """Integration test against the real, checked-in registry file."""
    for variant_id in ("full_baseline", "eaf_final"):
        args = SimpleNamespace(
            experiment_id="wsi_eval_downstream_conch15_titan", variant_id=variant_id,
            experiment_registry=None, data_root=None, seed=42, run_name=None, output_dir=None,
        )
        run = prepare_experiment_run(args, family="wsi_eaf", stage="evaluation")
        assert run.variant_id == variant_id
        assert run.declaration["status"] == "ready"
        assert run.variant.get("status", "ready") == "ready"


def test_mismatched_wsi_encoder_rejected_by_real_validator():
    args = SimpleNamespace(
        experiment_id="wsi_eval_downstream_conch15_titan", variant_id="eaf_final",
        experiment_registry=None, data_root=None, seed=42, run_name=None, output_dir=None,
        wsi_encoder="titan_full",
    )
    with pytest.raises(ValueError):
        prepare_experiment_run(args, family="wsi_eaf", stage="evaluation")


def test_provenance_records_experiment_and_variant_id_separately_from_representation_id(tmp_path):
    tile_dir = tmp_path / "caches" / "wsi_eaf" / "tcga_v1" / "conch_v15" / "TCGA-X"
    _write_synthetic_embedding(tile_dir, "TCGA-AA-0001-01Z", np.zeros(4, dtype=np.float32))
    layout = _FakeLayout(tmp_path)
    task = {
        "task_id": "ext_prov", "evaluation_protocol": "eagle_fig2_external", "canonical_target": "biomarker",
        "cache_paths": {"tcga_x": {"wsi_representation_dir": "", "tile_cache_dir": str(tile_dir)}},
        "split_path": None,
    }
    payload = {"status": "EXECUTED", "argv": []}
    result_path = run_benchmark._write_namespaced_result(
        layout, task, run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE, payload,
        representation_id="src01_keep15", variant_id="eaf_final",
    )
    provenance_path = Path(result_path).parent / "run_provenance.json"
    assert provenance_path.exists()
    import json as _json
    record = _json.loads(provenance_path.read_text())
    assert record["representation_id"] == "src01_keep15"
    assert record["config"]["experiment_id"] == "wsi_eval_downstream_conch15_titan"
    assert record["config"]["variant_id"] == "eaf_final"
    # representation_id and variant_id must not be conflated as the same field
    assert record["representation_id"] != record["config"]["variant_id"]


def test_full_baseline_and_eaf_final_results_do_not_collide_on_disk(tmp_path):
    """Regression test for the representation-namespace-collision bug: dispatching
    full_tile__full_wsi (FF) and eaf_final (EE) for the SAME task/evaluator/benchmark
    used to write to the identical result_dir (missing a representation-level path
    segment), so the second dispatch silently overwrote the first's result.json /
    run_provenance.json. Both must now exist simultaneously with distinct content."""
    tile_dir = tmp_path / "caches" / "wsi_eaf" / "tcga_v1" / "conch_v15" / "TCGA-X"
    _write_synthetic_embedding(tile_dir, "TCGA-AA-0001-01Z", np.zeros(4, dtype=np.float32))
    layout = _FakeLayout(tmp_path)
    task = {
        "task_id": "ext_collision", "evaluation_protocol": "eagle_fig2_external", "canonical_target": "biomarker",
        "cache_paths": {"tcga_x": {"wsi_representation_dir": "", "tile_cache_dir": str(tile_dir)}},
        "split_path": None,
    }

    payload_ff = {"status": "EXECUTED", "argv": [], "marker": "FF"}
    result_path_ff = run_benchmark._write_namespaced_result(
        layout, task, run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE, payload_ff,
        representation_id="full_tile__full_wsi", variant_id="full_baseline",
    )

    payload_ee = {"status": "EXECUTED", "argv": [], "marker": "EE"}
    result_path_ee = run_benchmark._write_namespaced_result(
        layout, task, run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE, payload_ee,
        representation_id="eaf_final", variant_id="eaf_final",
    )

    assert result_path_ff != result_path_ee
    assert Path(result_path_ff).exists()
    assert Path(result_path_ee).exists()

    import json as _json
    ff_content = _json.loads(Path(result_path_ff).read_text())
    ee_content = _json.loads(Path(result_path_ee).read_text())
    assert ff_content["marker"] == "FF"
    assert ee_content["marker"] == "EE"

    ff_prov = _json.loads((Path(result_path_ff).parent / "run_provenance.json").read_text())
    ee_prov = _json.loads((Path(result_path_ee).parent / "run_provenance.json").read_text())
    assert ff_prov["representation_id"] == "full_tile__full_wsi"
    assert ee_prov["representation_id"] == "eaf_final"


def test_write_namespaced_result_requires_representation_id(tmp_path):
    """An empty representation_id would recreate the collision bug, so it is rejected."""
    layout = _FakeLayout(tmp_path)
    task = {"task_id": "t", "evaluation_protocol": "eagle_fig2_external", "cache_paths": {}, "split_path": None}
    with pytest.raises(ValueError):
        run_benchmark._write_namespaced_result(
            layout, task, run_benchmark.EVALUATOR_STRICT_LINEAR_PROBE, {"status": "EXECUTED", "argv": []},
            representation_id="",
        )
