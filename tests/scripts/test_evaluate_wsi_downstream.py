"""Downstream task discovery across cohorts."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("h5py")

from scripts.evaluation.evaluate_wsi_downstream import (
    EVALUATOR_EAGLE_FIG2_MLP,
    EVALUATOR_STRICT_LINEAR_PROBE,
    STRICT_LINEAR_PROBE_LOGREG_KWARGS,
    _cv_splits,
    _paired_indices,
    _resolve_patient_id,
    collect_embeddings,
    discover_tasks,
    evaluate_fig2_protocol,
    evaluate_linear_probe,
    evaluate_train_test,
)


def test_complementary_single_class_cohorts_form_one_combined_task(tmp_path):
    root = tmp_path / "labels"
    for cohort, label in (("LUAD", "0"), ("LUSC", "1")):
        directory = root / cohort / "labels"
        directory.mkdir(parents=True)
        (directory / "subtyping.csv").write_text(
            f"slide_id,label\n{cohort}_1,{label}\n{cohort}_2,{label}\n"
        )
    tasks = discover_tasks(root)
    assert [(task.cohort, task.task) for task in tasks] == [
        ("LUAD", "subtyping"), ("LUSC", "subtyping"),
        ("LUAD+LUSC", "subtyping"),
    ]
    calls = []

    def embedding(cohort_dir, slide_id):
        calls.append((cohort_dir.name, slide_id))
        return np.asarray([0.0 if cohort_dir.name == "LUAD" else 1.0])

    X, y, groups, keys, found, missing = collect_embeddings(
        tasks[-1], cache_root=tmp_path / "cache", embed_fn=embedding, min_slides=2,
    )
    assert (found, missing) == (4, 0)
    assert X.shape == (4, 1)
    assert y.tolist() == ["0", "0", "1", "1"]
    assert len(set(groups)) == 4
    assert keys.tolist() == ["LUAD/LUAD_1", "LUAD/LUAD_2", "LUSC/LUSC_1", "LUSC/LUSC_2"]
    assert calls == [("LUAD", "LUAD_1"), ("LUAD", "LUAD_2"),
                     ("LUSC", "LUSC_1"), ("LUSC", "LUSC_2")]


def test_collect_embeddings_resolves_per_cohort_mapping_across_distinct_roots(tmp_path):
    """Phase 2B multi-root fix: cohorts sharing one task but living under
    physically distinct roots (e.g. a TCGA cache tree and a CPTAC cache tree)
    must resolve independently when cache_root is a {cohort: Path} mapping,
    not a single shared Path."""
    root = tmp_path / "labels"
    for cohort, label in (("TCGA-X", "0"), ("CPTAC-X", "1")):
        directory = root / cohort / "labels"
        directory.mkdir(parents=True)
        (directory / "biomarker.csv").write_text(f"slide_id,label\n{cohort}_1,{label}\n{cohort}_2,{label}\n")
    tasks = discover_tasks(root)
    combined = [t for t in tasks if t.cohort == "CPTAC-X+TCGA-X"][0]

    # Two entirely separate physical roots -- no shared parent directory at all.
    root_a = tmp_path / "root_a" / "somewhere"
    root_b = tmp_path / "root_b" / "elsewhere"
    root_a.mkdir(parents=True)
    root_b.mkdir(parents=True)
    cohort_map = {"TCGA-X": root_a, "CPTAC-X": root_b}

    def embedding(cohort_dir, slide_id):
        return np.asarray([1.0 if cohort_dir == root_b else 0.0])

    X, y, groups, keys, found, missing = collect_embeddings(
        combined, cache_root=cohort_map, embed_fn=embedding, min_slides=2,
    )
    assert (found, missing) == (4, 0)
    assert y.tolist() == ["1", "1", "0", "0"]  # members ordered CPTAC-X then TCGA-X (task.members sorts by cohort name)


def test_collect_embeddings_mapping_reports_missing_for_unmapped_cohort(tmp_path):
    root = tmp_path / "labels"
    directory = root / "TCGA-X" / "labels"
    directory.mkdir(parents=True)
    (directory / "biomarker.csv").write_text("slide_id,label\nTCGA-X_1,0\nTCGA-X_2,0\n")
    tasks = discover_tasks(root)
    task = tasks[0]

    X, y, groups, keys, found, missing = collect_embeddings(
        task, cache_root={}, embed_fn=lambda *_: np.asarray([0.0]), min_slides=2,
    )
    assert (found, missing) == (0, 2)


def test_cv_keeps_slides_from_same_patient_together():
    X = np.arange(24).reshape(12, 2)
    y = np.asarray([0] * 6 + [1] * 6)
    groups = np.asarray(["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f"])
    folds, splits = _cv_splits(X, y, groups, folds=3, seed=17)
    assert folds == 3
    assert all(set(groups[train]).isdisjoint(groups[test]) for train, test in splits)


def test_paired_indices_use_shared_slides_in_baseline_order():
    baseline = np.asarray(["a", "b", "c"])
    pruned = np.asarray(["c", "a", "d"])
    first, second = _paired_indices([baseline, pruned])
    assert first.tolist() == [0, 2]
    assert second.tolist() == [1, 0]


# --------------------------------------------------------------------------
# Patient-identity fix (Section 2): TCGA truncation stays as an explicit,
# dataset-specific fallback; every other dataset must use a canonical
# patient_id from the labels CSV, or fail loudly when grouping requires one.
# --------------------------------------------------------------------------


def test_resolve_patient_id_tcga_barcode_fallback():
    assert _resolve_patient_id("TCGA-AB-1234-01Z-00-DX1", None, cohort="TCGA-X", require=True) == "TCGA-AB-1234"


def test_resolve_patient_id_uses_canonical_csv_patient_id_for_non_tcga():
    assert _resolve_patient_id("slide_7", "PATIENT-42", cohort="BRACS", require=True) == "PATIENT-42"


def test_resolve_patient_id_fails_loudly_when_unresolvable_and_required():
    with pytest.raises(ValueError, match="cannot resolve a canonical patient_id"):
        _resolve_patient_id("slide_7", None, cohort="BRACS", require=True)


def test_resolve_patient_id_falls_back_to_slide_id_when_grouping_not_required():
    # e.g. evaluate_train_test's single fit never groups by patient.
    assert _resolve_patient_id("slide_7", None, cohort="BRACS", require=False) == "slide_7"


def test_collect_embeddings_groups_non_tcga_multi_slide_patient_via_csv_column(tmp_path):
    """A non-TCGA cohort with two slides belonging to one patient, declared
    via the optional patient_id column, must land in the same group."""
    root = tmp_path / "labels"
    directory = root / "BRACS" / "labels"
    directory.mkdir(parents=True)
    (directory / "subtyping.csv").write_text(
        "slide_id,label,patient_id\n"
        "BRACS_1a,0,PATIENT-1\n"
        "BRACS_1b,0,PATIENT-1\n"
        "BRACS_2a,1,PATIENT-2\n"
    )
    tasks = discover_tasks(root)
    task = tasks[0]
    X, y, groups, keys, found, missing = collect_embeddings(
        task, cache_root=tmp_path / "cache", embed_fn=lambda *_: np.asarray([0.0]), min_slides=2,
        require_patient_id=True,
    )
    assert (found, missing) == (3, 0)
    group_by_slide = dict(zip([k.split("/")[1] for k in keys.tolist()], groups.tolist()))
    assert group_by_slide["BRACS_1a"] == group_by_slide["BRACS_1b"] == "PATIENT-1"
    assert group_by_slide["BRACS_2a"] == "PATIENT-2"


def test_collect_embeddings_fails_loudly_for_non_tcga_cohort_without_patient_id_when_required(tmp_path):
    root = tmp_path / "labels"
    directory = root / "BRACS" / "labels"
    directory.mkdir(parents=True)
    (directory / "subtyping.csv").write_text("slide_id,label\nBRACS_1,0\nBRACS_2,1\n")
    tasks = discover_tasks(root)
    task = tasks[0]
    with pytest.raises(ValueError, match="cannot resolve a canonical patient_id"):
        collect_embeddings(
            task, cache_root=tmp_path / "cache", embed_fn=lambda *_: np.asarray([0.0]), min_slides=2,
            require_patient_id=True,
        )


def test_collect_embeddings_does_not_raise_when_grouping_not_required(tmp_path):
    """evaluate_train_test's single-fit protocol never groups by patient, so
    an unresolvable patient_id on a non-TCGA cohort must not be fatal there."""
    root = tmp_path / "labels"
    directory = root / "BRACS" / "labels"
    directory.mkdir(parents=True)
    (directory / "subtyping.csv").write_text("slide_id,label\nBRACS_1,0\nBRACS_2,1\n")
    tasks = discover_tasks(root)
    task = tasks[0]
    X, y, groups, keys, found, missing = collect_embeddings(
        task, cache_root=tmp_path / "cache", embed_fn=lambda *_: np.asarray([0.0]), min_slides=2,
    )
    assert (found, missing) == (2, 0)


# --------------------------------------------------------------------------
# Canonical evaluator identity, aggregation semantics, hyperparameter parity
# (Sections 1, 3, 6, 7).
# --------------------------------------------------------------------------


def _make_linearly_separable(rng, n_per_class=20, n_features=4):
    X0 = rng.normal(loc=-2.0, scale=0.3, size=(n_per_class, n_features))
    X1 = rng.normal(loc=2.0, scale=0.3, size=(n_per_class, n_features))
    X = np.concatenate([X0, X1])
    y = np.asarray(["a"] * n_per_class + ["b"] * n_per_class)
    groups = np.asarray([f"p{i}" for i in range(n_per_class)] * 2)
    return X, y, groups


def test_strict_linear_probe_is_linear_no_hidden_layers():
    """evaluate_linear_probe's classifier must be a plain LogisticRegression
    -- no hidden layers, no upstream fine-tuning."""
    rng = np.random.default_rng(0)
    X, y, groups = _make_linearly_separable(rng)
    result = evaluate_linear_probe(X, y, groups, folds=2, seed=0)
    assert result["status"] == "ok"
    assert result["evaluator"] == EVALUATOR_STRICT_LINEAR_PROBE
    assert result["aggregation_method"] == "mean_per_fold_metric"
    assert result["classifier_hyperparameters"]["solver"] == "lbfgs"
    assert "hidden" not in result and "n_hidden_layers" not in result


def test_strict_linear_probe_train_test_records_single_fit_aggregation():
    rng = np.random.default_rng(1)
    X_train, y_train, _ = _make_linearly_separable(rng, n_per_class=20)
    X_test, y_test, _ = _make_linearly_separable(np.random.default_rng(11), n_per_class=10)
    result = evaluate_train_test(X_train, y_train, X_test, y_test, seed=3)
    assert result["status"] == "ok"
    assert result["evaluator"] == EVALUATOR_STRICT_LINEAR_PROBE
    assert result["aggregation_method"] == "single_fit_no_aggregation"


def test_ff_and_ee_probes_get_identical_hyperparameters():
    """Section 3: hyperparameters must not depend on which representation
    (FF baseline vs EE eaf_final) is being scored -- both call sites draw
    from the same STRICT_LINEAR_PROBE_LOGREG_KWARGS constant."""
    rng = np.random.default_rng(2)
    X_ff, y_ff, groups_ff = _make_linearly_separable(rng, n_per_class=15)
    X_ee, y_ee, groups_ee = _make_linearly_separable(np.random.default_rng(5), n_per_class=15)
    result_ff = evaluate_linear_probe(X_ff, y_ff, groups_ff, folds=2, seed=9)
    result_ee = evaluate_linear_probe(X_ee, y_ee, groups_ee, folds=2, seed=9)
    assert result_ff["classifier_hyperparameters"] == result_ee["classifier_hyperparameters"]
    assert result_ff["classifier_hyperparameters"] == {**STRICT_LINEAR_PROBE_LOGREG_KWARGS, "random_state": 9}


def test_eagle_fig2_mlp_identity_stays_distinct_from_strict_linear_probe():
    import torch

    rng = np.random.default_rng(4)
    X_train, y_train, groups_train = _make_linearly_separable(rng, n_per_class=15)
    X_test, y_test, _ = _make_linearly_separable(np.random.default_rng(6), n_per_class=10)
    result = evaluate_fig2_protocol(
        X_train, y_train, groups_train, X_test, y_test, device=torch.device("cpu"), folds=3, seed=0,
    )
    assert result["status"] == "ok"
    assert result["evaluator"] == EVALUATOR_EAGLE_FIG2_MLP
    assert result["evaluator"] != EVALUATOR_STRICT_LINEAR_PROBE
    assert result["aggregation_method"] == "probability_ensemble_then_metric"
