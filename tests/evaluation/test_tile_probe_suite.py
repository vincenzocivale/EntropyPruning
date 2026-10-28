"""CPU tests for src/evaluation/tile_probe_suite.py (THUNDER-protocol heads, bootstrap, fidelity)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")

from src.evaluation import tile_probe_suite as ps  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _data(n=240, d=8, c=3, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(c, d)) * 2.0
    y = rng.integers(0, c, size=n)
    x = centers[y] + rng.normal(size=(n, d))
    return x.astype(np.float32), y


def _splits(c=3):
    x, y = _data(c=c)
    return x[:120], y[:120], x[120:180], y[120:180], x[180:], y[180:]


def test_linear_probe_matches_evaluate_tile_thunder():
    spec = importlib.util.spec_from_file_location("ett", REPO / "scripts/evaluation/evaluate_tile_thunder.py")
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except ImportError as exc:  # thunder / heavy deps missing
        pytest.skip(f"evaluate_tile_thunder import failed: {exc}")
    for c in (2, 3):
        xtr, ytr, xva, yva, xte, yte = _splits(c)
        ref = mod.fit_and_score(xtr, ytr, xva, yva, xte, yte, [0.01, 0.1, 1.0, 10.0])
        got, proba, classes = ps.linear_probe(xtr, ytr, xva, yva, xte, yte)
        for key, value in ref.items():
            assert got[key] == pytest.approx(value), key
        assert proba.shape == (len(yte), len(classes))


def _thunder_knn_reference(keys, key_labels, queries, k):
    keys = keys / np.linalg.norm(keys, axis=1, keepdims=True)
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    preds = []
    for q in queries:
        order = (keys @ q).argsort()[::-1]
        preds.append(np.bincount(key_labels[order][:k]).argmax())
    return np.array(preds)


def test_knn_matches_thunder_semantics():
    xtr, ytr, xva, yva, xte, yte = _splits()
    preds = ps.knn_predict(xtr, ytr, xte, [1, 5, 10], n_classes=3)
    for k in (1, 5, 10):
        np.testing.assert_array_equal(preds[k], _thunder_knn_reference(xtr, ytr, xte, k))
    res = ps.knn_classification(xtr, ytr, xva, yva, xte, yte, n_classes=3)
    assert res["best_k"] in ps.K_VALS and 0 <= res["balanced_accuracy"] <= 1


def test_simple_shot_matches_thunder_reference():
    xtr, ytr, _, _, xte, yte = _splits()
    rng = np.random.default_rng(0)
    episodes = {"1": {"images": [], "labels": []}, "2": {"images": [], "labels": []}}
    for shot in (1, 2):
        for _ in range(7):
            idx = np.concatenate([rng.choice(np.flatnonzero(ytr == c), shot, replace=False) for c in range(3)])
            episodes[str(shot)]["images"].append(idx.tolist())
            episodes[str(shot)]["labels"].append(ytr[idx].tolist())
    got = ps.simple_shot(xtr, xte, yte, episodes, n_classes=3)
    for shot, data in episodes.items():
        preds = []
        for idx, labels in zip(data["images"], data["labels"]):
            support = xtr[idx].astype(np.float64)
            mean = support.mean(0)
            support = support - mean
            classes = list(dict.fromkeys(labels))
            protos = np.stack([support[np.array(labels) == c].mean(0) for c in classes])
            pred = _thunder_knn_reference(protos, np.array(classes), xte - mean, 1)
            preds.append(pred)
        preds = np.array(preds)
        final = np.array([np.bincount(preds[:, i]).argmax() for i in range(preds.shape[1])])
        ref = ps.classification_metrics(yte, final)
        assert got[shot]["accuracy"] == pytest.approx(ref["accuracy"])


def test_ece_matches_thunder():
    thunder_cal = pytest.importorskip("thunder.utils.calibration_metrics")
    rng = np.random.default_rng(0)
    proba = rng.dirichlet(np.ones(4), size=500)
    y = rng.integers(0, 4, size=500)
    assert ps.expected_calibration_error(proba, y) == pytest.approx(thunder_cal.expected_calibration_error(proba, y))


@pytest.mark.parametrize("c", [2, 4])
def test_bootstrap_point_estimates_and_unit_weight_auc(c):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    rng = np.random.default_rng(1)
    y = rng.integers(0, c, size=400)
    pa = rng.dirichlet(np.ones(c), size=400)
    pa[np.arange(400), y] += 0.5
    pa /= pa.sum(1, keepdims=True)
    pb = rng.dirichlet(np.ones(c), size=400)
    labels = np.arange(c)
    res = ps.paired_bootstrap(y, pa, pb, labels, n_boot=50, seed=0)
    ba = balanced_accuracy_score(y, pa.argmax(1)) - balanced_accuracy_score(y, pb.argmax(1))
    if c == 2:
        auc = roc_auc_score(y, pa[:, 1]) - roc_auc_score(y, pb[:, 1])
    else:
        auc = roc_auc_score(y, pa, multi_class="ovr") - roc_auc_score(y, pb, multi_class="ovr")
    assert res["delta_balanced_accuracy"] == pytest.approx(ba, abs=1e-6)
    assert res["delta_auroc"] == pytest.approx(auc, abs=1e-6)
    assert res["delta_auroc_ci_low"] <= res["delta_auroc"] <= res["delta_auroc_ci_high"]


def test_weighted_auc_with_ties_matches_sklearn():
    from sklearn.metrics import roc_auc_score

    scores = np.array([0.1, 0.4, 0.4, 0.8, 0.8, 0.8, 0.2])
    pos = np.array([0, 1, 0, 1, 0, 1, 0], dtype=bool)
    got = ps._weighted_auc(scores, pos, np.ones((1, len(scores))))[0]
    assert got == pytest.approx(roc_auc_score(pos, scores))
    w = np.array([[2, 1, 0, 1, 1, 3, 1]])
    rep = np.repeat(np.arange(len(scores)), w[0])
    assert ps._weighted_auc(scores, pos, w)[0] == pytest.approx(roc_auc_score(pos[rep], scores[rep]))


def test_cka_and_cosine():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 16))
    q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    assert ps.linear_cka(x, x) == pytest.approx(1.0)
    assert ps.linear_cka(x, 3.0 * x @ q) == pytest.approx(1.0)
    assert ps.linear_cka(x, rng.normal(size=(200, 16))) < 0.3
    fid = ps.cosine_fidelity(x, x)
    assert fid["cosine_mean"] == pytest.approx(1.0)
