"""Synthetic tests for src.wsi_pipeline.spatial_metrics (no real store access)."""
from __future__ import annotations

import inspect
import time

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluation.spatial.metrics import spatial_edges
from src.wsi_pipeline import spatial_metrics as sm
from src.wsi_pipeline.spatial_metrics import SlideRecord, SpatialConfig


def grid(n):
    yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()]).astype(float)


def brute_moran(z, edges):
    n = len(z)
    W = np.zeros((n, n))
    for i, j in edges:
        W[i, j] = W[j, i] = 1
    zc = z - z.mean()
    return n / W.sum() * (zc @ W @ zc) / (zc @ zc)


# ---------------------------------------------------------------- Moran / graph
def test_moran_3x3_matches_bruteforce_and_known_values():
    c = grid(3)
    edges = spatial_edges(c, 6)
    # k=6 with 2x median NN cutoff (2.0) links 4-neighbours and diagonals? diagonal=1.414<=2 -> yes
    x = np.arange(9, dtype=float)
    assert sm.moran(x, edges) == pytest.approx(brute_moran(x, edges))
    checker = ((c[:, 0] + c[:, 1]) % 2).astype(float)
    assert sm.moran(x, edges) > 0                # smooth gradient (library graph)
    assert sm.moran(checker, edges) == pytest.approx(brute_moran(checker, edges))
    # rook (4-neighbour) 3x3 graph: perfect checkerboard has Moran's I = -1 exactly (hand-computed)
    rook = np.array([(i, j) for i in range(9) for j in range(i + 1, 9)
                     if abs(c[i, 0] - c[j, 0]) + abs(c[i, 1] - c[j, 1]) == 1])
    assert len(rook) == 12
    assert sm.moran(checker, rook) == pytest.approx(-1.0)
    assert sm.moran(x, rook) == pytest.approx(brute_moran(x, rook))
    # hand-computed 2x2-like case: 4-cycle graph, values 1,0,1,0 around the cycle -> I = -1
    cyc = np.array([[0, 1], [1, 2], [2, 3], [0, 3]])
    assert sm.moran(np.array([1.0, 0, 1, 0]), cyc) == pytest.approx(-1.0)


def test_slide_moran_metrics_use_same_graph():
    c = grid(6)
    truth = c[:, 0]
    v, r = sm.slide_metrics(truth, truth * 0.5 + 1.0, c)
    assert v["moran_abs_error"] == pytest.approx(0.0, abs=1e-12)
    assert v["moran_preservation"] == pytest.approx(1.0)
    assert v["moran_preservation_abs_dev"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- continuous
def test_continuous_metrics_exact():
    c = grid(5)
    truth = np.arange(25, dtype=float)
    pred = truth + 2.0
    v, _ = sm.slide_metrics(truth, pred, c)
    assert v["pearson"] == pytest.approx(1.0)
    assert v["spearman"] == pytest.approx(1.0)
    assert v["rmse"] == pytest.approx(2.0)
    v2, _ = sm.slide_metrics(truth, -truth, c)
    assert v2["pearson"] == pytest.approx(-1.0)


# ---------------------------------------------------------------- boundary
def test_boundary_defined_from_truth_only():
    c = grid(8)
    truth = (c[:, 0] >= 4).astype(float) + 0.01 * c[:, 1]
    edges = spatial_edges(c, 6)
    b = sm.boundary_mask_threshold(truth, edges, threshold=0.5)
    cols = set(c[b, 0])
    assert cols == {3.0, 4.0}
    g = sm.boundary_mask_gradient(truth, edges, q=0.2)
    assert set(c[g, 0]) <= {3.0, 4.0}
    # perturbing predictions never changes the boundary set nor the geometry
    cfg = SpatialConfig(train_threshold=0.5)
    geo = sm.SlideGeometry(c, truth, cfg)
    rng = np.random.default_rng(0)
    for _ in range(3):
        sm.slide_metrics(truth, truth + rng.normal(size=64), c, cfg, geometry=geo)
        assert np.array_equal(geo.boundary, b) and np.array_equal(geo.boundary_grad, g)
    v, _ = sm.slide_metrics(truth, truth + rng.normal(size=64), c, cfg)
    assert np.isfinite(v["edge_rmse"]) and np.isfinite(v["edge_rmse_grad"])


def test_edge_rmse_restricted_to_boundary():
    c = grid(8)
    truth = (c[:, 0] >= 4).astype(float)
    cfg = SpatialConfig(train_threshold=0.5)
    b = sm.boundary_mask_threshold(truth, spatial_edges(c, 6), 0.5)
    pred = truth.copy()
    pred[b] += 0.3                       # error only on boundary
    v, _ = sm.slide_metrics(truth, pred, c, cfg)
    assert v["edge_rmse"] == pytest.approx(0.3)
    assert v["rmse"] < 0.3


# ---------------------------------------------------------------- hotspot
def test_hotspot_auroc_auprc_match_sklearn():
    rng = np.random.default_rng(1)
    c = grid(10)
    truth = rng.normal(size=100)
    pred = truth + rng.normal(size=100)
    pred[:10] = pred[10]                     # ties
    v, _ = sm.slide_metrics(truth, pred, c, SpatialConfig(train_threshold=0.3))
    lab = truth >= np.quantile(truth, 0.8)
    assert v["hotspot_auroc_q"] == pytest.approx(roc_auc_score(lab, pred))
    assert v["hotspot_auprc_q"] == pytest.approx(average_precision_score(lab, pred))
    lab2 = truth >= 0.3
    assert v["hotspot_auroc_thr"] == pytest.approx(roc_auc_score(lab2, pred))
    assert v["hotspot_auprc_thr"] == pytest.approx(average_precision_score(lab2, pred))
    perfect, _ = sm.slide_metrics(truth, truth, c)
    assert perfect["hotspot_auroc_q"] == pytest.approx(1.0)


# ---------------------------------------------------------------- degenerate
def test_degenerate_cases_have_reasons():
    c = grid(5)
    truth = np.arange(25.0)
    v, r = sm.slide_metrics(np.ones(25), truth, c)
    assert np.isnan(v["pearson"]) and r["pearson"] == "constant_truth"
    assert r["hotspot_auroc_q"] == "single_class_hotspot" or r["hotspot_auroc_q"] == "constant_truth"
    v, r = sm.slide_metrics(truth, np.ones(25), c)
    assert r["pearson"] == "constant_prediction" and r["moran_abs_error"] == "constant_prediction"
    v, r = sm.slide_metrics(truth[:5], truth[:5], c[:5])
    assert all(np.isnan(v[m]) and r[m] == "too_few_spots" for m in sm.SLIDE_METRICS)
    v, r = sm.slide_metrics(truth, truth, c)          # no train threshold
    assert r["hotspot_auroc_thr"] == "threshold_missing"
    v, r = sm.slide_metrics(truth, truth, c, SpatialConfig(train_threshold=1e9))
    assert r["hotspot_auroc_thr"] == "single_class_hotspot"
    # every NaN has a reason
    v, r = sm.slide_metrics(truth, truth[::-1] * 0 + np.arange(25) % 2, c)
    assert all(m in r for m in v if np.isnan(v[m]))
    with pytest.raises(ValueError):
        sm.slide_metrics(truth, np.full(25, np.nan), c)


# ---------------------------------------------------------------- directions
def test_direction_registry_and_delta_semantics():
    assert set(sm.BOOTSTRAP_METRICS) <= set(sm.METRIC_DIRECTIONS)
    assert sm.METRIC_DIRECTIONS["rmse"] == "lower_is_better"
    assert sm.METRIC_DIRECTIONS["pearson"] == "higher_is_better"
    assert sm.delta_labels("rmse", -0.1) == dict(delta_direction="eaf_lower", delta_favours_eaf=True)
    assert sm.delta_labels("rmse", 0.1)["delta_favours_eaf"] is False
    assert sm.delta_labels("pearson", 0.1) == dict(delta_direction="eaf_higher", delta_favours_eaf=True)
    assert sm.delta_labels("pearson", -0.1)["delta_favours_eaf"] is False
    assert sm.delta_labels("moran_abs_error", np.nan)["delta_favours_eaf"] is None
    assert sm.delta_labels("moran_preservation", 0.2)["delta_favours_eaf"] is None


# ---------------------------------------------------------------- ridge
def _ridge_data(n_pat=12, per=20, d=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_pat * per, d))
    w = rng.normal(size=d)
    y = X @ w + rng.normal(size=len(X))
    return X, y, np.repeat(np.arange(n_pat), per)


def test_ridge_alpha_selected_without_test_data():
    params = list(inspect.signature(sm.fit_ridge_select_alpha).parameters)
    assert params == ["X_train", "y_train", "groups_train", "alphas", "n_splits"]

    class Poisoned(np.ndarray):
        def __array_finalize__(self, obj):
            pass

        def __getitem__(self, k):
            raise AssertionError("test data touched")

    X, y, g = _ridge_data()
    fit = sm.fit_ridge_select_alpha(X, y, g, alphas=(0.1, 10, 1e4), n_splits=4)
    poisoned = np.zeros((3, X.shape[1])).view(Poisoned)
    # fitting never sees it; predict on it (via np.asarray) still works because it is only read at predict time
    assert fit.predict(np.asarray(poisoned)).shape == (3,)
    assert fit.alpha in (0.1, 10.0, 1e4)
    assert {r["alpha"] for r in fit.cv_table} == {0.1, 10.0, 1e4}
    assert fit.cv_pearson > 0.5
    # grouped CV: folds never split a patient (indirectly: each fold's groups are disjoint)
    from sklearn.model_selection import GroupKFold
    for tr, va in GroupKFold(4).split(X, y, g):
        assert not set(g[tr]) & set(g[va])


def test_ridge_deterministic_and_scaler_train_only():
    X, y, g = _ridge_data()
    a = sm.fit_ridge_select_alpha(X, y, g, n_splits=5)
    b = sm.fit_ridge_select_alpha(X, y, g, n_splits=5)
    assert a.alpha == b.alpha and a.cv_table == b.cv_table
    assert np.allclose(a.scaler.mean_, X.mean(0))
    Xt = np.random.default_rng(5).normal(size=(4, X.shape[1])) + 100
    assert np.allclose(a.predict(Xt), b.predict(Xt))
    assert np.allclose(a.scaler.mean_, X.mean(0))    # predict does not refit scaler
    with pytest.raises(ValueError):
        sm.fit_ridge_select_alpha(X[:20], y[:20], g[:20], n_splits=3)   # one patient


# ---------------------------------------------------------------- bootstrap
def make_slides(n_pat=20, n_slides=2, n_spots=64, delta_noise=0.0, eaf_gain=0.0, seeds=1, rng_seed=0,
                patient_effect=0.0):
    rng = np.random.default_rng(rng_seed)
    side = int(np.sqrt(n_spots))
    c = grid(side)
    out = []
    for p in range(n_pat):
        eff = rng.normal() * patient_effect
        for s in range(n_slides):
            truth = 0.5 * c[:, 0] / side + rng.normal(size=len(c)) * 0.3
            full = [truth + rng.normal(size=len(c)) * 0.6 for _ in range(seeds)]
            eaf = [truth + rng.normal(size=len(c)) * (0.6 - eaf_gain) + eff for _ in range(seeds)]
            out.append(SlideRecord(f"p{p}s{s}", f"p{p}", c, truth, {"full": full, "eaf": eaf}))
    return out


def test_bootstrap_shared_draw_and_determinism():
    slides = make_slides(15)
    # EAF = Full + constant -> delta of rmse-type metrics not constant, but pearson is shift-invariant
    for s in slides:
        s.predictions["eaf"] = [p + 5.0 for p in s.predictions["full"]]
    r1 = sm.paired_patient_bootstrap(slides, n_bootstrap=200, seed=3, metrics=["pearson", "spearman", "pooled_pearson"])
    r2 = sm.paired_patient_bootstrap(slides, n_bootstrap=200, seed=3, metrics=["pearson", "spearman", "pooled_pearson"])
    for m in ("pearson", "spearman", "pooled_pearson"):
        # shared draw -> identical resamples for both reps -> delta exactly 0 in EVERY replicate
        assert r1["metrics"][m]["ci_low"] == pytest.approx(0, abs=1e-12)
        assert r1["metrics"][m]["ci_high"] == pytest.approx(0, abs=1e-12)
        assert r1["metrics"][m] == r2["metrics"][m]
    assert r1["patient_multiplicities"].sum(axis=1).tolist() == [15] * 200
    assert np.array_equal(r1["patient_multiplicities"], r2["patient_multiplicities"])


def test_bootstrap_ci_covers_known_delta():
    slides = make_slides(60, eaf_gain=0.3, rng_seed=1)
    r = sm.paired_patient_bootstrap(slides, n_bootstrap=500, seed=0, metrics=["pearson", "rmse", "pooled_rmse"])
    m = r["metrics"]["pearson"]
    assert m["ci_low"] <= m["delta"] <= m["ci_high"] and m["delta"] > 0 and m["ci_excludes_zero"]
    assert m["delta_favours_eaf"] is True
    rm = r["metrics"]["rmse"]
    assert rm["delta"] < 0 and rm["delta_favours_eaf"] is True and rm["direction"] == "lower_is_better"
    # true rmse: full sqrt(0.36)=0.6, eaf 0.3 -> delta -0.3
    assert rm["ci_low"] < -0.3 < rm["ci_high"] or abs(rm["delta"] + 0.3) < 0.03
    assert r["n_patients"] == 60 and r["metrics"]["pearson"]["n_valid_replicates"] == 500


def test_bootstrap_multi_seed_shared_draw():
    slides = make_slides(20, seeds=3, eaf_gain=0.2)
    r = sm.paired_patient_bootstrap(slides, n_bootstrap=100, metrics=["pearson"])
    assert r["n_seeds"] == 3
    single = [SlideRecord(s.slide_id, s.patient_id, s.coords, s.truth,
                          {k: v[0] for k, v in s.predictions.items()}) for s in slides]
    r1 = sm.paired_patient_bootstrap(single, n_bootstrap=100, metrics=["pearson"])
    assert r["metrics"]["pearson"]["delta"] != r1["metrics"]["pearson"]["delta"]
    with pytest.raises(ValueError):
        bad = make_slides(3, seeds=2)
        bad[0].predictions["eaf"] = bad[0].predictions["eaf"][:1]
        sm.paired_patient_bootstrap(bad, n_bootstrap=10)


def test_bootstrap_patients_not_spots_independent():
    # strong patient-level heterogeneity in EAF-vs-Full pooled RMSE
    slides = make_slides(30, n_slides=1, n_spots=100, patient_effect=1.0, rng_seed=2)
    cfg = SpatialConfig()
    r = sm.paired_patient_bootstrap(slides, n_bootstrap=400, seed=0, metrics=["pooled_rmse"], config=cfg)
    clustered = r["metrics"]["pooled_rmse"]["ci_high"] - r["metrics"]["pooled_rmse"]["ci_low"]
    # naive: resample spots iid from the pooled data
    T = np.concatenate([s.truth for s in slides])
    A = np.concatenate([s.predictions["full"][0] for s in slides])
    B = np.concatenate([s.predictions["eaf"][0] for s in slides])
    rng = np.random.default_rng(0)
    reps = []
    for _ in range(400):
        i = rng.integers(0, len(T), len(T))
        reps.append(np.sqrt(np.mean((B[i] - T[i]) ** 2)) - np.sqrt(np.mean((A[i] - T[i]) ** 2)))
    naive = np.percentile(reps, 97.5) - np.percentile(reps, 2.5)
    assert clustered > 1.5 * naive
    # duplicating each patient's slide (same patient id) does not tighten the patient-level CI
    dup = slides + [SlideRecord(s.slide_id + "_dup", s.patient_id, s.coords, s.truth, s.predictions) for s in slides]
    r2 = sm.paired_patient_bootstrap(dup, n_bootstrap=400, seed=0, metrics=["rmse", "pooled_rmse"])
    r1 = sm.paired_patient_bootstrap(slides, n_bootstrap=400, seed=0, metrics=["rmse", "pooled_rmse"])
    for m in ("rmse", "pooled_rmse"):
        assert r2["metrics"][m]["ci_low"] == pytest.approx(r1["metrics"][m]["ci_low"])
        assert r2["metrics"][m]["ci_high"] == pytest.approx(r1["metrics"][m]["ci_high"])


def test_bootstrap_invalid_reasons_and_reported():
    slides = make_slides(6, n_spots=25)
    for s in slides[:2]:
        s.predictions["eaf"] = [np.ones(25)]        # constant EAF prediction on 1 patient's slides
    r = sm.paired_patient_bootstrap(slides, n_bootstrap=50, metrics=["pearson", "rmse"])
    assert r["metrics"]["pearson"]["n_patients_valid"] == 5
    assert r["metrics"]["pearson"]["slide_nan_reasons"] == {"constant_prediction": 2}
    assert r["metrics"]["rmse"]["n_patients_valid"] == 6
    few = sm.paired_patient_bootstrap(slides[:2] if False else make_slides(1, n_spots=25), n_bootstrap=20,
                                      metrics=["pearson"])
    assert few["metrics"]["pearson"]["status"] == "insufficient_patients"


def test_bootstrap_speed_100_patients_30_slides_500_spots():
    rng = np.random.default_rng(0)
    n = 500
    c = rng.uniform(0, 100, size=(n, 2))
    slides = []
    for p in range(100):
        for s in range(30):
            t = rng.normal(size=n)
            slides.append(SlideRecord(f"{p}_{s}", f"p{p}", c, t,
                                      {"full": t + rng.normal(size=n), "eaf": t + 0.8 * rng.normal(size=n)}))
    t0 = time.time()
    r = sm.paired_patient_bootstrap(slides, n_bootstrap=2000, config=SpatialConfig(train_threshold=0.5))
    elapsed = time.time() - t0
    print(f"benchmark 100x30x500 (3000 slides), 2000 reps: {elapsed:.1f}s")
    assert r["metrics"]["pearson"]["n_valid_replicates"] == 2000
    assert elapsed < 300


# ---------------------------------------------------------------- informativeness
def test_weak_signal_rule():
    f = sm.classify_program_informativeness
    assert f(0.45, full_train_side_ci_low=0.2)["label"] == "informative"
    assert f(0.25, full_train_side_ci_low=0.2)["label"] == "weak_signal"
    assert f(0.45, full_train_side_ci_low=0.05)["label"] == "weak_signal"
    assert f(0.45, full_train_side_ci_low=0.10)["label"] == "weak_signal"       # strict >
    assert f(0.30, full_train_side_ci_low=0.11)["label"] == "informative"       # >= 0.30
    out = f(0.45)
    assert out["label"] == "weak_signal" and "input_unavailable:ci_low" in out["reasons"]
    # default ignores test-side info entirely
    assert f(0.45, full_test_pearson_ci_low=0.9, full_train_side_ci_low=0.05)["label"] == "weak_signal"
    # configurable, thresholds recorded
    o = f(0.2, full_train_side_ci_low=0.05, min_cv_pearson=0.15, min_ci_low=0.0)
    assert o["label"] == "informative" and o["thresholds"] == dict(min_cv_pearson=0.15, min_ci_low=0.0)
    t = f(0.9, 0.3, full_train_side_ci_low=0.9, use_test_side=True, full_test_pearson=0.35)
    assert t["label"] == "informative" and t["side"] == "test"
    # never depends on delta-EAF: no such parameter exists
    assert not any("delta" in p or "eaf" in p for p in inspect.signature(f).parameters)


def test_cv_pearson_bootstrap_ci_and_ridge_integration():
    X, y, g = _ridge_data(n_pat=20)
    fit = sm.fit_ridge_select_alpha(X, y, g, n_splits=5)
    ci = sm.bootstrap_cv_pearson_ci(fit.oof_prediction, y, g, n_bootstrap=300)
    assert ci["low"] <= fit.cv_pearson <= ci["high"]
    assert sm.classify_program_informativeness(fit.cv_pearson, full_train_side_ci_low=ci["low"])["label"] == "informative"
