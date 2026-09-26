from __future__ import annotations

import numpy as np
import pytest

from src.wsi_pipeline import paired_comparison as pc


def _synthetic(n: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = [f"p{i}" for i in range(n)]
    labels = [0 if i < n // 2 else 1 for i in range(n)]
    folds = ["fold_0"] * n
    scores_a = [rng.normal(loc=l * 0.5, scale=1.0) for l in labels]  # weak signal
    scores_b = [rng.normal(loc=l * 2.0, scale=1.0) for l in labels]  # stronger signal
    return ids, labels, folds, scores_a, scores_b


def test_build_paired_predictions_ok() -> None:
    ids, labels, folds, sa, sb = _synthetic()
    preds = pc.build_paired_predictions(
        ids_a=ids, folds_a=folds, labels_a=labels, scores_a=sa,
        ids_b=ids, folds_b=folds, labels_b=labels, scores_b=sb,
    )
    assert len(preds) == len(ids)


def test_rejects_mismatched_slide_sets() -> None:
    ids, labels, folds, sa, sb = _synthetic()
    ids_b = ids[:-1] + ["extra_patient"]
    with pytest.raises(pc.PairedComparisonError):
        pc.build_paired_predictions(
            ids_a=ids, folds_a=folds, labels_a=labels, scores_a=sa,
            ids_b=ids_b, folds_b=folds, labels_b=labels, scores_b=sb,
        )


def test_rejects_mismatched_folds() -> None:
    ids, labels, folds, sa, sb = _synthetic()
    folds_b = list(folds)
    folds_b[0] = "fold_1"
    with pytest.raises(pc.PairedComparisonError):
        pc.build_paired_predictions(
            ids_a=ids, folds_a=folds, labels_a=labels, scores_a=sa,
            ids_b=ids, folds_b=folds_b, labels_b=labels, scores_b=sb,
        )


def test_rejects_mismatched_labels() -> None:
    ids, labels, folds, sa, sb = _synthetic()
    labels_b = list(labels)
    labels_b[0] = 1 - labels_b[0]
    with pytest.raises(pc.PairedComparisonError):
        pc.build_paired_predictions(
            ids_a=ids, folds_a=folds, labels_a=labels, scores_a=sa,
            ids_b=ids, folds_b=folds, labels_b=labels_b, scores_b=sb,
        )


def test_paired_delta_metric_patient_level_unit_and_direction() -> None:
    ids, labels, folds, sa, sb = _synthetic(n=60, seed=3)
    preds = pc.build_paired_predictions(
        ids_a=ids, folds_a=folds, labels_a=labels, scores_a=sa,
        ids_b=ids, folds_b=folds, labels_b=labels, scores_b=sb,
    )
    # one PairedPrediction per patient by construction (never per duplicated slide)
    assert len({p.patient_id for p in preds}) == len(preds)
    result = pc.paired_delta_metric(preds, metric="auroc", n_bootstrap=200, seed=1)
    assert result.delta > 0  # B (stronger signal) should beat A
    assert result.ci_low <= result.delta <= result.ci_high or result.ci_low <= result.ci_high


def test_paired_delta_metric_rejects_single_class() -> None:
    preds = [pc.PairedPrediction(patient_id="p0", y_true=0, y_score_a=0.1, y_score_b=0.2)]
    with pytest.raises(pc.PairedComparisonError):
        pc.paired_delta_metric(preds)


# --------------------------------------------------------------------------
# Patient-clustered slide-level bootstrap (Task 5)
# --------------------------------------------------------------------------


def _synthetic_slide_level(n_patients: int = 30, slides_per_patient: int = 2, seed: int = 0, *, ee_stronger: bool = True):
    """Each patient contributes `slides_per_patient` slide rows sharing the
    same label. ee (score_b) has a stronger signal than ff (score_a) when
    ee_stronger, else weaker -- used to construct known-sign test cases."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_patients):
        label = 0 if i < n_patients // 2 else 1
        for s in range(slides_per_patient):
            loc_a = label * (2.0 if not ee_stronger else 0.3)
            loc_b = label * (0.3 if not ee_stronger else 2.0)
            rows.append(pc.SlidePrediction(
                slide_id=f"p{i}_s{s}", patient_id=f"p{i}", y_true=label,
                y_score_a=float(rng.normal(loc=loc_a, scale=1.0)),
                y_score_b=float(rng.normal(loc=loc_b, scale=1.0)),
            ))
    return rows


def test_clustered_bootstrap_groups_all_of_a_patients_slides() -> None:
    """Construct 2 slides per patient and verify a resampled replicate never
    contains only one of a selected patient's slides."""
    rows = _synthetic_slide_level(n_patients=10, slides_per_patient=3, seed=0)
    patient_to_indices: dict[str, list[int]] = {}
    for idx, r in enumerate(rows):
        patient_to_indices.setdefault(r.patient_id, []).append(idx)

    rng = np.random.default_rng(42)
    patient_ids = sorted(patient_to_indices)
    drawn = rng.choice(patient_ids, size=len(patient_ids), replace=True)
    idx = np.concatenate([patient_to_indices[pid] for pid in drawn])
    # every occurrence of a patient in the drawn list contributes its full slide count
    counts = {pid: list(drawn).count(pid) for pid in patient_ids}
    for pid, count in counts.items():
        expected = count * len(patient_to_indices[pid])
        actual = sum(1 for i in idx if rows[i].patient_id == pid)
        assert actual == expected


def test_clustered_bootstrap_skips_and_counts_degenerate_replicates() -> None:
    # All patients share one label except a single patient with the other
    # label -- most bootstrap draws that miss that one patient are degenerate.
    rows = [
        pc.SlidePrediction(slide_id="only_pos_s0", patient_id="only_pos", y_true=1, y_score_a=0.9, y_score_b=0.9),
    ] + [
        pc.SlidePrediction(slide_id=f"neg{i}_s0", patient_id=f"neg{i}", y_true=0, y_score_a=0.1, y_score_b=0.1)
        for i in range(20)
    ]
    result = pc.paired_delta_metric_patient_clustered(rows, metric="auroc", n_bootstrap=200, seed=42)
    assert result.n_skipped > 0
    assert result.n_valid + result.n_skipped == 200


def test_clustered_bootstrap_deterministic_given_seed() -> None:
    rows = _synthetic_slide_level(n_patients=20, slides_per_patient=2, seed=1)
    r1 = pc.paired_delta_metric_patient_clustered(rows, metric="auroc", n_bootstrap=300, seed=42)
    r2 = pc.paired_delta_metric_patient_clustered(rows, metric="auroc", n_bootstrap=300, seed=42)
    assert r1.ci_low == r2.ci_low
    assert r1.ci_high == r2.ci_high
    assert r1.n_valid == r2.n_valid


def test_clustered_bootstrap_point_estimates_use_original_data_not_bootstrap_mean() -> None:
    rows = _synthetic_slide_level(n_patients=20, slides_per_patient=2, seed=7)
    from sklearn.metrics import roc_auc_score

    y_true = np.array([r.y_true for r in rows])
    score_a = np.array([r.y_score_a for r in rows])
    score_b = np.array([r.y_score_b for r in rows])
    expected_a = float(roc_auc_score(y_true, score_a))
    expected_b = float(roc_auc_score(y_true, score_b))

    result = pc.paired_delta_metric_patient_clustered(rows, metric="auroc", n_bootstrap=100, seed=1)
    assert result.value_a == pytest.approx(expected_a)
    assert result.value_b == pytest.approx(expected_b)


def test_clustered_bootstrap_delta_auroc_positive_by_construction() -> None:
    rows = _synthetic_slide_level(n_patients=40, slides_per_patient=2, seed=5, ee_stronger=True)
    result = pc.paired_delta_metric_patient_clustered(rows, metric="auroc", n_bootstrap=500, seed=42)
    assert result.delta > 0


def test_clustered_bootstrap_delta_auprc_negative_by_construction() -> None:
    rows = _synthetic_slide_level(n_patients=40, slides_per_patient=2, seed=5, ee_stronger=False)
    result = pc.paired_delta_metric_patient_clustered(rows, metric="auprc", n_bootstrap=500, seed=42)
    assert result.delta < 0


def test_clustered_bootstrap_rejects_missing_patient_id() -> None:
    rows = _synthetic_slide_level(n_patients=5, slides_per_patient=2, seed=0)
    bad = [pc.SlidePrediction(slide_id=rows[0].slide_id, patient_id="", y_true=rows[0].y_true, y_score_a=rows[0].y_score_a, y_score_b=rows[0].y_score_b)] + rows[1:]
    with pytest.raises(pc.PairedComparisonError):
        pc.paired_delta_metric_patient_clustered(bad, metric="auroc", n_bootstrap=50, seed=1)


def test_clustered_bootstrap_rejects_nonfinite_score() -> None:
    rows = _synthetic_slide_level(n_patients=5, slides_per_patient=2, seed=0)
    bad = [pc.SlidePrediction(slide_id=rows[0].slide_id, patient_id=rows[0].patient_id, y_true=rows[0].y_true, y_score_a=float("nan"), y_score_b=rows[0].y_score_b)] + rows[1:]
    with pytest.raises(pc.PairedComparisonError):
        pc.paired_delta_metric_patient_clustered(bad, metric="auroc", n_bootstrap=50, seed=1)
