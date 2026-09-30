"""Synthetic tests of src/wsi_pipeline/task_geometry.py (formulas, invariances, train-only direction, bootstrap)."""
from __future__ import annotations

import sys
from itertools import combinations

import numpy as np
import pytest

from src.wsi_pipeline import task_geometry as tg
from tests.helpers.no_gpu import forbid_gpu


def _two_clouds():
    c0 = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]], float)          # centroid (0,0), D = 1
    c1 = c0 + np.array([4.0, 0.0])                                      # centroid (4,0), D = 1
    return np.vstack([c0, c1]), np.array([0] * 4 + [1] * 4)


def test_hand_computed_two_clouds():
    X, y = _two_clouds()
    g = tg.weighted_geometry(X, y, 2)
    assert g["disp_class"][0].tolist() == pytest.approx([1.0, 1.0])
    assert g["rms_class"][0].tolist() == pytest.approx([1.0, 1.0])
    assert g["tr_SW"][0] == pytest.approx(1.0)
    assert g["rms_within"][0] == pytest.approx(1.0)
    assert g["tr_SB"][0] == pytest.approx(4.0)                          # 2 classes * 4 * ||(2,0)||^2 / 8 ... = (4+4)/2
    assert g["tr_ST"][0] == pytest.approx(5.0)
    assert g["fisher_J"][0] == pytest.approx(4.0)
    assert g["centroid_dist_macro"][0] == pytest.approx(4.0) and g["centroid_dist_min"][0] == pytest.approx(4.0)
    assert g["dprime_pair_macro"][0] == pytest.approx(4.0)
    assert g["mean_sq_norm"][0] == pytest.approx(9.0)                   # (1 + 17) / 2
    assert tg.fisher_ratio(X, y) == pytest.approx(4.0)


def test_unequal_class_sizes_and_weights_equal_replication():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 5))
    y = np.array([0] * 3 + [1] * 4 + [2] * 5)
    w = rng.integers(1, 4, size=12).astype(float)
    a = tg.weighted_geometry(X, y, 3, w[None, :])
    Xr, yr = np.repeat(X, w.astype(int), axis=0), np.repeat(y, w.astype(int))
    b = tg.weighted_geometry(Xr, yr, 3)
    for k in ("tr_SW", "tr_SB", "tr_ST", "fisher_J", "centroid_dist_macro", "centroid_dist_min", "dprime_pair_macro", "mean_sq_norm"):
        assert a[k][0] == pytest.approx(b[k][0]), k
    assert a["disp_class"][0] == pytest.approx(b["disp_class"][0])


def test_scale_translation_rotation_invariance_of_fisher_and_dprime():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 6)) + np.repeat(np.arange(4)[:, None] * 0.7, 10, axis=0)
    y = np.repeat(np.arange(4), 10)
    g = tg.weighted_geometry(X, y, 4)
    Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    for name, Xt in (("scale", 7.3 * X), ("rot", X @ Q), ("shift", X + 100.0)):
        gt = tg.weighted_geometry(Xt, y, 4)
        assert gt["fisher_J"][0] == pytest.approx(g["fisher_J"][0], rel=1e-9), name
        assert gt["dprime_pair_macro"][0] == pytest.approx(g["dprime_pair_macro"][0], rel=1e-9), name
    gs = tg.weighted_geometry(3.0 * X, y, 4)                             # scale-dependent quantities scale as expected
    assert gs["tr_SW"][0] == pytest.approx(9 * g["tr_SW"][0]) and gs["centroid_dist_macro"][0] == pytest.approx(3 * g["centroid_dist_macro"][0])
    assert gs["mean_sq_norm"][0] == pytest.approx(9 * g["mean_sq_norm"][0])
    gr = tg.weighted_geometry(X @ Q, y, 4)
    assert gr["tr_SW"][0] == pytest.approx(g["tr_SW"][0]) and gr["centroid_dist_min"][0] == pytest.approx(g["centroid_dist_min"][0])


def test_multiclass_generalisation_matches_binary_and_naive_pairs():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(20, 4))
    y = np.repeat([0, 1], 10)
    g = tg.weighted_geometry(X, y, 2)
    m0, m1 = X[y == 0].mean(0), X[y == 1].mean(0)
    d = np.linalg.norm(m1 - m0)
    D0, D1 = ((X[y == 0] - m0) ** 2).sum(1).mean(), ((X[y == 1] - m1) ** 2).sum(1).mean()
    assert g["centroid_dist_macro"][0] == pytest.approx(d) == pytest.approx(g["centroid_dist_min"][0])
    assert g["dprime_pair_macro"][0] == pytest.approx(d / np.sqrt((D0 + D1) / 2))
    assert g["fisher_J"][0] == pytest.approx(d ** 2 / (4 * (D0 + D1) / 2))         # equal class sizes
    # K = 3 against a naive loop
    X3 = rng.normal(size=(30, 4)) + np.repeat(np.arange(3)[:, None] * 1.0, 10, axis=0)
    y3 = np.repeat(np.arange(3), 10)
    g3 = tg.weighted_geometry(X3, y3, 3)
    mus = [X3[y3 == c].mean(0) for c in range(3)]
    Ds = [((X3[y3 == c] - mus[c]) ** 2).sum(1).mean() for c in range(3)]
    pd_ = [np.linalg.norm(mus[a] - mus[b]) for a, b in combinations(range(3), 2)]
    dp = [np.linalg.norm(mus[a] - mus[b]) / np.sqrt((Ds[a] + Ds[b]) / 2) for a, b in combinations(range(3), 2)]
    assert g3["centroid_dist_macro"][0] == pytest.approx(np.mean(pd_)) and g3["centroid_dist_min"][0] == pytest.approx(min(pd_))
    assert g3["dprime_pair_macro"][0] == pytest.approx(np.mean(dp))
    mu = X3.mean(0)
    assert g3["tr_SB"][0] == pytest.approx(sum(10 * np.sum((m - mu) ** 2) for m in mus) / 30)
    assert g3["tr_SW"][0] == pytest.approx(np.mean(Ds))
    assert g3["fisher_J"][0] == pytest.approx(g3["tr_SB"][0] / g3["tr_SW"][0])


def test_direction_is_train_only_and_hand_dprime():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 5))
    y = np.array([0, 1] * 15)
    tr, te = np.arange(0, 20), np.arange(20, 30)
    e = tg.fold_direction_entries("f", X, y, tr, te, 2)[0]
    # poison the TEST labels (and test features): the direction cannot change
    y2 = y.copy()
    y2[te] = 1 - y2[te]
    X2 = X.copy()
    X2[te] += 50.0
    e2 = tg.fold_direction_entries("f", X2, y2, tr, te, 2)[0]
    assert np.array_equal(e.direction, e2.direction)
    u = X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0)
    assert e.direction == pytest.approx(u / np.linalg.norm(u))
    # hand example: train centroids differ along axis 0 only -> projection = x0
    Xh = np.array([[0, 0], [0, 0], [2, 0], [2, 0], [0.0, 5], [1.0, 5], [3.0, 5], [4.0, 5]])
    yh = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    eh = tg.fold_direction_entries("f", Xh, yh, np.arange(4), np.arange(4, 8), 2)[0]
    assert eh.proj.tolist() == pytest.approx([0, 1, 3, 4])
    # class0 test proj {0,1}: mean .5 var .5 ; class1 {3,4}: mean 3.5 var .5 -> d' = 3 / sqrt(.5)
    dp = tg.weighted_pair_dprime(eh, np.ones((1, 8)))[0]
    assert dp == pytest.approx(3.0 / np.sqrt(0.5))


def test_direction_dprime_skips_underpopulated_class():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(12, 3))
    y = np.array([0, 1] * 6)
    e = tg.fold_direction_entries("f", X, y, np.arange(0, 6), np.arange(6, 12), 2)[0]
    W = np.zeros((1, 12))
    W[0, e.cols[e.is_b][:1]] = 1.0                                     # one class-1 sample only
    W[0, e.cols[~e.is_b]] = 1.0
    assert np.isnan(tg.weighted_pair_dprime(e, W)[0])


def _folds_two_kinds():
    n = 24
    idx = np.arange(n)
    kfold = [tg.FoldSpec(f"fold_{i}", np.setdiff1d(idx, idx[i::4]), idx[i::4]) for i in range(4)]
    rng = np.random.default_rng(5)
    mc = []
    for i in range(6):
        te = np.sort(rng.choice(n, 10, replace=False))
        mc.append(tg.FoldSpec(f"fold_{i}", np.setdiff1d(idx, te), te))
    return kfold, mc


def test_fold_handling_kfold_pooled_covers_all_once_and_mc_pooled_is_union():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(24, 3)) + np.repeat([[0.0], [1.0], [2.0]], 8, axis=0)
    y = np.repeat([0, 1, 2], 8)
    kf, mc = _folds_two_kinds()
    assert sorted(np.concatenate([f.te for f in kf]).tolist()) == list(range(24))
    pooled_k = np.arange(24)
    ents = {f.name: tg.fold_direction_entries(f.name, X, y, f.tr, f.te, 3) for f in kf}
    q = tg.scope_quantities(X, y, 3, ["a", "b", "c"], pooled_k, kf, ents, np.ones((1, 24)))
    g = tg.weighted_geometry(X, y, 3)
    assert q[("pooled", "fisher_J")][0] == pytest.approx(g["fisher_J"][0])
    fv = [tg.weighted_geometry(X[f.te], y[f.te], 3)["fisher_J"][0] for f in kf]
    assert q[("fold_mean", "fisher_J")][0] == pytest.approx(np.nanmean(fv))
    pooled_m = np.unique(np.concatenate([f.te for f in mc]))
    ents_m = {f.name: tg.fold_direction_entries(f.name, X, y, f.tr, f.te, 3) for f in mc}
    W = np.zeros((1, 24))
    W[0, pooled_m] = 1
    qm = tg.scope_quantities(X, y, 3, ["a", "b", "c"], pooled_m, mc, ents_m, W)
    assert qm[("pooled", "fisher_J")][0] == pytest.approx(tg.weighted_geometry(X[pooled_m], y[pooled_m], 3)["fisher_J"][0])
    fm = [tg.weighted_geometry(X[f.te], y[f.te], 3)["fisher_J"][0] for f in mc]
    assert qm[("fold_mean", "fisher_J")][0] == pytest.approx(np.nanmean(fm))
    rows = tg.fold_rows(X, y, 3, ["a", "b", "c"], mc, ents_m)
    assert [r["n_test"] for r in rows] == [10] * 6


def test_bootstrap_draw_is_case_clustered_and_matches_replicated_data():
    rng = np.random.default_rng(7)
    cases = np.array(["c1", "c1", "c2", "c3", "c3", "c3", "c4", "c5", "c5", "c6", "c7", "c8"])
    n = len(cases)
    X = rng.normal(size=(n, 4))
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0])
    gen = tg.case_bootstrap_weights(cases, 10, seed=42, task_id="t/x", chunk=10)
    counts, pidx = next(gen)
    uniq = np.unique(cases)
    assert counts.shape == (10, len(uniq)) and (counts.sum(1) == len(uniq)).all()
    W = counts[:, pidx]
    for c in uniq:                                                       # all slides of a case share one multiplicity
        cols = np.flatnonzero(cases == c)
        assert (W[:, cols] == W[:, [cols[0]]]).all()
    for b in range(10):
        w = W[b].astype(int)
        if len(set(y[w > 0])) < 2:
            continue
        g = tg.weighted_geometry(X, y, 2, W[b][None, :])
        gr = tg.weighted_geometry(np.repeat(X, w, axis=0), np.repeat(y, w), 2)
        assert g["fisher_J"][0] == pytest.approx(gr["fisher_J"][0])
        assert g["tr_SW"][0] == pytest.approx(gr["tr_SW"][0])
    # same seed and task id -> same draw
    c2, _ = next(tg.case_bootstrap_weights(cases, 10, seed=42, task_id="t/x", chunk=10))
    assert np.array_equal(counts, c2)


def _binary_setup(n_case=20, slides=1, seed=8):
    rng = np.random.default_rng(seed)
    n = n_case * slides
    cases = np.repeat([f"c{i:02d}" for i in range(n_case)], slides)
    y = np.repeat(np.arange(n_case) % 2, slides)
    X = rng.normal(size=(n, 6)) + y[:, None] * 1.2
    idx = np.arange(n)
    folds = []
    for i in range(4):
        te_c = [f"c{j:02d}" for j in range(n_case) if j % 4 == i]
        te = idx[np.isin(cases, te_c)]
        folds.append(tg.FoldSpec(f"fold_{i}", np.setdiff1d(idx, te), te))
    return X, y, cases, folds, np.arange(n)


def test_paired_bootstrap_shared_draw_and_scale_relations():
    X, y, cases, folds, pooled = _binary_setup(slides=2)
    ents = lambda M: {f.name: tg.fold_direction_entries(f.name, M, y, f.tr, f.te, 2) for f in folds}   # noqa: E731
    Xb = 2.0 * X
    boot, dig = tg.paired_case_bootstrap(X, Xb, y, 2, ["0", "1"], pooled, folds, cases, ents(X), ents(Xb), n_bootstrap=40, seed=1, task_id="t/a", chunk=20)
    b = boot[("pooled", "fisher_J")]
    assert b.n_valid == 40 and b.n_invalid == 0
    assert np.allclose(b.delta_reps, 0.0, atol=1e-10)                    # ONE shared draw: scale-invariant J has zero delta in every replicate
    r = boot[("pooled", "tr_SW")]
    assert np.allclose(r.rel_reps, 3.0)                                  # (4-1)/1 in every replicate
    d = boot[("fold_mean", tg.DIRECTION)]
    assert np.allclose(d.delta_reps, 0.0, atol=1e-9)
    boot2, dig2 = tg.paired_case_bootstrap(X, Xb, y, 2, ["0", "1"], pooled, folds, cases, ents(X), ents(Xb), n_bootstrap=40, seed=1, task_id="t/a", chunk=20)
    assert dig == dig2


def test_invalid_replicates_are_counted_when_a_class_is_lost():
    rng = np.random.default_rng(9)
    n_case = 12
    cases = np.array([f"c{i:02d}" for i in range(n_case)])
    y = np.zeros(n_case, int)
    y[0] = 1                                                             # class 1 has a single case
    X = rng.normal(size=(n_case, 3))
    folds = [tg.FoldSpec("fold_0", np.array([1, 2, 3]), np.arange(n_case))]
    ents = {"fold_0": tg.fold_direction_entries("fold_0", X, y, folds[0].tr, folds[0].te, 2)}
    boot, _ = tg.paired_case_bootstrap(X, X * 1.5, y, 2, ["0", "1"], np.arange(n_case), folds, cases, ents, ents,
                                       n_bootstrap=200, seed=3, task_id="t/lost", scopes=("pooled",))
    b = boot[("pooled", "fisher_J")]
    assert b.n_valid + b.n_invalid == 200 and b.n_invalid > 20
    assert b.invalid_reasons.get("lost_class") == b.n_invalid


def test_verify_samples_match_panel_detects_mismatch():
    ids = ["s1", "s2", "s3", "s4"]
    cases = ["a", "b", "c", "d"]
    labels = ["0", "1", "0", "1"]
    folds = [tg.FoldSpec("fold_0", np.array([0, 1]), np.array([2, 3])), tg.FoldSpec("fold_1", np.array([2, 3]), np.array([0, 1]))]
    pred = [{"dataset": "d", "task": "t", "representation": rep, "fold": f.name, "sample_id": ids[i], "case_id": cases[i], "y_true": labels[i]}
            for rep in ("full", "eaf_keep15") for f in folds for i in f.te]
    audit = [{"dataset": "d", "task": "t", "fold": f.name, "n_train": 2, "n_test": 2} for f in folds]
    tg.verify_samples_match_panel("d/t", ids, cases, labels, folds, pred, audit, "d", "t", ("full", "eaf_keep15"))
    bad = [dict(r) for r in pred]
    bad[0]["sample_id"] = "sX"
    with pytest.raises(tg.SamplesMismatchError):
        tg.verify_samples_match_panel("d/t", ids, cases, labels, folds, bad, audit, "d", "t", ("full", "eaf_keep15"))
    with pytest.raises(tg.SamplesMismatchError):                          # a missing fold in one representation
        tg.verify_samples_match_panel("d/t", ids, cases, labels, folds, [r for r in pred if not (r["representation"] == "full" and r["fold"] == "fold_1")],
                                      audit, "d", "t", ("full", "eaf_keep15"))
    with pytest.raises(tg.SamplesMismatchError):
        tg.verify_samples_match_panel("d/t", ids, cases, labels, folds, pred, [dict(a, n_test=3) for a in audit], "d", "t", ("full", "eaf_keep15"))


def test_forbid_gpu_and_no_torch(monkeypatch):
    with forbid_gpu(monkeypatch):
        X, y = _two_clouds()
        assert tg.weighted_geometry(X, y, 2)["fisher_J"][0] == pytest.approx(4.0)
    assert "torch" not in sys.modules or not sys.modules["torch"].cuda.is_initialized()


def test_no_writes_outside_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    X, y, cases, folds, pooled = _binary_setup()
    ents = {f.name: tg.fold_direction_entries(f.name, X, y, f.tr, f.te, 2) for f in folds}
    tg.paired_case_bootstrap(X, X, y, 2, ["0", "1"], pooled, folds, cases, ents, ents, n_bootstrap=5, seed=1, task_id="t/w")
    assert list(tmp_path.iterdir()) == []                                # the module itself never writes anything
