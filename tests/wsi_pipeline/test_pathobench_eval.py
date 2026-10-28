from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.wsi_pipeline import pathobench_eval as pbe


def _write_split(path: Path, n_fold_cols: int, rows: list[tuple[str, str, str, list[str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fold_cols = [f"fold_{i}" for i in range(n_fold_cols)]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["case_id", "slide_id", "TASK", *fold_cols])
        for case_id, slide_id, label, assignments in rows:
            w.writerow([case_id, slide_id, label, *assignments])


def test_classify_fold_semantics_5_is_kfold() -> None:
    assert pbe.classify_fold_semantics([f"fold_{i}" for i in range(5)]) == "k_fold"


def test_classify_fold_semantics_50_is_monte_carlo() -> None:
    assert pbe.classify_fold_semantics([f"fold_{i}" for i in range(50)]) == "monte_carlo"


def test_classify_fold_semantics_rejects_unknown_count() -> None:
    with pytest.raises(ValueError):
        pbe.classify_fold_semantics([f"fold_{i}" for i in range(7)])


def test_load_split_5_fold(tmp_path: Path) -> None:
    p = tmp_path / "k=all.tsv"
    _write_split(p, 5, [("c1", "s1", "0", ["train"] * 5), ("c2", "s2", "1", ["test"] * 5)])
    split = pbe.load_pathobench_split(p, "TASK")
    assert split.semantics == "k_fold"
    assert len(split.fold_columns) == 5


def test_load_split_50_monte_carlo(tmp_path: Path) -> None:
    p = tmp_path / "k=all.tsv"
    _write_split(p, 50, [("c1", "s1", "0", ["train"] * 50), ("c2", "s2", "1", ["test"] * 50)])
    split = pbe.load_pathobench_split(p, "TASK")
    assert split.semantics == "monte_carlo"


def test_evaluate_classification_fold_with_synthetic_embeddings(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    rows = []
    embeddings = {}
    for i in range(20):
        label = "0" if i < 10 else "1"
        sid = f"s{i}"
        assignment = "train" if i % 2 == 0 else "test"
        rows.append((f"c{i}", sid, label, [assignment] * 5))
        center = np.zeros(8) if label == "0" else np.ones(8) * 3.0
        embeddings[sid] = center + rng.normal(scale=0.1, size=8)
    p = tmp_path / "k=all.tsv"
    _write_split(p, 5, rows)
    split = pbe.load_pathobench_split(p, "TASK")
    result = pbe.evaluate_classification_fold(split, "fold_0", embeddings)
    assert result.status == "ok"
    assert result.auroc is not None
    assert result.auroc > 0.8  # well-separated synthetic classes


def test_evaluate_pathobench_classification_aggregates_over_monte_carlo_folds(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    embeddings = {}
    rows = []
    for i in range(30):
        label = "0" if i < 15 else "1"
        sid = f"s{i}"
        embeddings[sid] = (np.zeros(4) if label == "0" else np.ones(4) * 2.0) + rng.normal(scale=0.05, size=4)
        assignments = ["train" if (i + k) % 3 != 0 else "test" for k in range(50)]
        rows.append((f"c{i}", sid, label, assignments))
    p = tmp_path / "k=all.tsv"
    _write_split(p, 50, rows)
    out = pbe.evaluate_pathobench_classification(p, "TASK", embeddings)
    assert out["semantics"] == "monte_carlo"
    assert out["n_folds"] == 50
    assert out["mean_auroc"] is not None


def test_pathobench_classification_carries_strict_linear_probe_identity_and_provenance(tmp_path: Path) -> None:
    """Section 1/3/7: PathoBench classification is strict_linear_probe (never
    conflated with eagle_fig2_mlp), aggregates mean-per-fold, and records the
    exact LogisticRegression hyperparameters used."""
    rng = np.random.default_rng(2)
    embeddings = {}
    rows = []
    for i in range(20):
        label = "0" if i < 10 else "1"
        sid = f"s{i}"
        assignment = "train" if i % 2 == 0 else "test"
        rows.append((f"c{i}", sid, label, [assignment] * 5))
        embeddings[sid] = (np.zeros(8) if label == "0" else np.ones(8) * 3.0) + rng.normal(scale=0.1, size=8)
    p = tmp_path / "k=all.tsv"
    _write_split(p, 5, rows)
    out = pbe.evaluate_pathobench_classification(p, "TASK", embeddings, seed=7)
    assert out["evaluator"] == "strict_linear_probe"
    assert out["evaluator"] != "eagle_fig2_mlp"
    assert out["aggregation_method"] == "mean_per_fold_metric"
    assert out["classifier_hyperparameters"] == {
        "C": 0.5, "class_weight": "balanced", "max_iter": 10000, "solver": "lbfgs", "random_state": 7,
    }  # official Patho-Bench linear-probe default (corrected 2026-10-09)


def test_pathobench_logreg_hyperparameters_match_evaluate_wsi_downstream_module() -> None:
    """Section 3: FF and EE runs (and every strict-linear call site) must see
    identical LogisticRegression hyperparameters: evaluate_wsi_downstream.py
    must re-export the one definition in pathobench_eval."""
    import importlib.util
    import sys as _sys
    from pathlib import Path as _Path

    module_path = _Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "evaluate_wsi_downstream.py"
    spec = importlib.util.spec_from_file_location("evaluate_wsi_downstream_for_test", module_path)
    module = importlib.util.module_from_spec(spec)
    pytest.importorskip("torch")
    pytest.importorskip("h5py")
    _sys.modules["evaluate_wsi_downstream_for_test"] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    assert module.STRICT_LINEAR_PROBE_LOGREG_KWARGS is pbe.STRICT_LINEAR_PROBE_LOGREG_KWARGS


def test_survival_dispatch_is_not_ready_with_reason() -> None:
    result = pbe.evaluate_pathobench_survival()
    assert result.status == "NOT_READY"
    assert "CoxNet" in result.reason
    assert "bucket" not in result.reason.lower() or "OS_VALENTINO" not in result.reason


def test_fold_result_is_json_serializable_without_default_str() -> None:
    """Regression test for the original bug: run_benchmark.py's final summary
    print (scripts/evaluation/run_benchmark.py::main) does json.dumps(...)
    on the pathobench dispatch outcome WITHOUT a default=str fallback, and
    previously crashed with `TypeError: Object of type FoldResult is not
    JSON serializable` because evaluate_pathobench_classification returned
    raw FoldResult dataclass instances inside "fold_results". Construct a
    FoldResult directly and confirm the dict this module now returns
    round-trips through plain json.dumps/json.loads."""
    import json

    fold = pbe.FoldResult(
        fold_column="fold_0", status="ok", n_train=10, n_test=5, auroc=0.75, accuracy=0.8, reason="",
    )
    payload = {"fold_results": [__import__("dataclasses").asdict(fold)]}
    encoded = json.dumps(payload, indent=2)  # no default=str -- must not raise
    decoded = json.loads(encoded)
    assert decoded == payload
    assert decoded["fold_results"][0]["auroc"] == 0.75
    assert decoded["fold_results"][0]["status"] == "ok"


def test_evaluate_pathobench_classification_result_is_json_serializable(tmp_path: Path) -> None:
    """End-to-end: the actual dict returned by evaluate_pathobench_classification
    (as consumed by run_benchmark.py's _execute_pathobench_task/main) must be
    directly json.dumps-able with no default=str fallback."""
    import json

    split_path = tmp_path / "split.tsv"
    _write_split(
        split_path,
        5,
        [
            ("case_a", "slide_a", "0", ["train", "train", "train", "train", "test"]),
            ("case_b", "slide_b", "1", ["train", "train", "train", "train", "test"]),
            ("case_c", "slide_c", "0", ["test", "train", "train", "train", "train"]),
            ("case_d", "slide_d", "1", ["test", "train", "train", "train", "train"]),
        ],
    )
    rng = np.random.default_rng(0)
    embeddings = {sid: rng.normal(size=8) for sid in ("slide_a", "slide_b", "slide_c", "slide_d")}
    result = pbe.evaluate_pathobench_classification(split_path, "TASK", embeddings)
    encoded = json.dumps(result, indent=2)  # no default=str -- must not raise
    decoded = json.loads(encoded)
    assert isinstance(decoded["fold_results"], list)
    assert all(isinstance(r, dict) for r in decoded["fold_results"])
