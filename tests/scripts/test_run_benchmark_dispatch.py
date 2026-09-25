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
