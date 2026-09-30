from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sst
from sklearn.metrics import roc_auc_score

from src.wsi_pipeline import prediction_preservation as pv
from tests.helpers.no_gpu import forbid_gpu

REPS = pv.REPS


@pytest.fixture(autouse=True)
def _nogpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


def make_pred(n=90, K=2, seed=0, same=False, cases_per=1, task="t"):
    rng = np.random.default_rng(seed)
    cases = np.array([f"c{i // cases_per}" for i in range(n)])
    y = np.arange(n) % K
    rows = []
    base = rng.normal(size=(n, K)) + 1.2 * np.eye(K)[y]
    for rep, noise in zip(REPS, (0.0, 0.8)):
        lg = base if (same or noise == 0) else base + rng.normal(size=(n, K)) * noise
        P = np.exp(lg) / np.exp(lg).sum(1, keepdims=True)
        for i in range(n):
            s = repr(float(P[i, 1])) if K == 2 else ";".join(f"{v:.8g}" for v in P[i])
            rows.append({"dataset": "d", "task": task, "representation": rep, "fold": f"fold_{i % 5}", "sample_id": f"s{i:03d}",
                         "case_id": cases[i], "y_true": str(y[i]), "y_score": s})
    return pd.DataFrame(rows)


def analyzer(pred):
    return pv.PairAnalyzer(pv.load_pair_data(pred, "d", "t"))


def pt(an):
    return {k: float(v[0]) for k, v in an.stats(np.ones((1, an.n))).items()}


def test_identical_predictions():
    for K in (2, 3):
        an = analyzer(make_pred(K=K, same=True))
        p = pt(an)
        for k in ("pearson", "spearman", "pearson_macro_over_classes", "spearman_macro_over_classes", "pearson_maxprob", "spearman_maxprob"):
            if k in p:
                assert p[k] == pytest.approx(1.0)
        for k in ("mean_abs_shift", "mean_margin_shift", "frac_changed", "frac_correct_to_wrong", "frac_wrong_to_correct",
                  "net_inversion_fraction", "discordant_pair_fraction", "frac_pairs_full_correct_eaf_wrong"):
            assert p[k] == pytest.approx(0.0, abs=1e-12)
        assert pv.assert_identity(an)["residual"] < 1e-12


def _hand_pred():
    # binary, 4 samples/cases. Full scores, EAF scores hand-made
    y = [1, 1, 0, 0]
    sf = [0.9, 0.6, 0.4, 0.2]   # perfect ranking
    se = [0.9, 0.3, 0.6, 0.2]   # sample1 falls below threshold; sample2 above
    rows = []
    for rep, s in zip(REPS, (sf, se)):
        for i in range(4):
            rows.append({"dataset": "d", "task": "t", "representation": rep, "fold": "fold_0", "sample_id": f"s{i}", "case_id": f"c{i}",
                         "y_true": str(y[i]), "y_score": repr(s[i])})
    return pd.DataFrame(rows)


def test_hand_example_exact():
    an = analyzer(_hand_pred())
    p = pt(an)
    # margins full: (2y-1)(s-.5) = .4,.1,.1,.3 ; eaf: .4,-.2,-.1,.3 -> shifts 0,-.3,-.2,0
    assert np.allclose(an.dm, [0, -0.3, -0.2, 0])
    assert p["mean_margin_shift"] == pytest.approx(-0.125)
    assert p["frac_margin_shift_neg"] == 0.5 and p["frac_margin_shift_pos"] == 0.0
    assert p["mean_abs_shift"] == pytest.approx((0 + 0.3 + 0.2 + 0) / 4)
    assert p["frac_changed"] == 0.5 and p["frac_correct_to_wrong"] == 0.5 and p["frac_wrong_to_correct"] == 0.0
    # pairs (pos: .9,.6/.3 ; neg: .4,.2 / .6,.2): Full all 4 correct. EAF: (.9>.6,.9>.2) ok, (.3<.6 wrong, .3>.2 ok) -> 3 correct
    assert p["auroc_full"] == 1.0 and p["auroc_eaf"] == pytest.approx(0.75)
    assert p["frac_pairs_full_correct_eaf_wrong"] == pytest.approx(0.25) and p["frac_pairs_full_wrong_eaf_correct"] == 0.0
    assert p["net_inversion_fraction"] == pytest.approx(0.25)
    assert p["balanced_accuracy_full"] == 1.0 and p["balanced_accuracy_eaf"] == pytest.approx(0.5)
    # discordant sample pairs: full order 0,1,2,3 (desc); eaf scores .9,.3,.6,.2 -> only (1,2) discordant of 6
    assert p["discordant_pair_fraction"] == pytest.approx(1 / 6)
    assert p["pearson"] == pytest.approx(np.corrcoef(an.d.Pf[:, 1], an.d.Pe[:, 1])[0, 1])
    assert p["spearman"] == pytest.approx(sst.spearmanr(an.d.Pf[:, 1], an.d.Pe[:, 1])[0])


def test_auc_identity_vs_inversions_random_and_ties():
    pred = make_pred(n=200, seed=3)
    an = analyzer(pred)
    ident = pv.assert_identity(an)
    p = pt(an)
    assert p["auroc_full"] - p["auroc_eaf"] == pytest.approx(p["net_inversion_fraction"] + ident["tie_adjustment"], abs=1e-12)
    assert p["auroc_full"] == pytest.approx(roc_auc_score(an.y, an.d.Pf[:, 1]))
    # with ties (rounded scores) the tie-adjusted identity still holds
    pred["y_score"] = pred["y_score"].map(lambda s: repr(round(float(s), 1)))
    an2 = analyzer(pred)
    ident2 = pv.assert_identity(an2)
    assert ident2["tie_frac_full"] > 0
    p2 = pt(an2)
    assert p2["auroc_full"] == pytest.approx(roc_auc_score(an2.y, an2.d.Pf[:, 1]))
    assert p2["auroc_full"] - p2["auroc_eaf"] == pytest.approx(p2["net_inversion_fraction"] + ident2["tie_adjustment"], abs=1e-12)


def test_multiclass_margin_and_tv():
    y = np.array([0, 1, 2])
    Pf = np.array([[.7, .2, .1], [.2, .5, .3], [.1, .2, .7]])
    Pe = np.array([[.4, .5, .1], [.2, .5, .3], [.3, .3, .4]])
    rows = []
    for rep, P in zip(REPS, (Pf, Pe)):
        for i in range(3):
            rows.append({"dataset": "d", "task": "t", "representation": rep, "fold": "fold_0", "sample_id": f"s{i}", "case_id": f"c{i}",
                         "y_true": str(y[i]), "y_score": ";".join(f"{v:.8g}" for v in P[i])})
    an = analyzer(pd.DataFrame(rows))
    assert np.allclose(an.m_f, [.5, .2, .5]) and np.allclose(an.m_e, [-.1, .2, .1])
    assert np.allclose(an.dm, [-.6, 0, -.4])
    assert np.allclose(an.abs_shift, [.3, 0, .3])       # TV = L1/2
    p = pt(an)
    assert p["frac_changed"] == pytest.approx(1 / 3)     # only sample0 (argmax 0 -> 1); sample2 keeps argmax 2
    assert p["frac_correct_to_wrong"] == pytest.approx(1 / 3) and p["frac_wrong_to_wrong"] == 0.0


def test_changed_breakdown_sums():
    for K in (2, 4):
        p = pt(analyzer(make_pred(n=160, K=K, seed=5)))
        assert p["frac_changed"] == pytest.approx(p["frac_correct_to_wrong"] + p["frac_wrong_to_correct"] + p["frac_wrong_to_wrong"])
        assert p["accuracy_eaf"] - p["accuracy_full"] == pytest.approx(p["frac_wrong_to_correct"] - p["frac_correct_to_wrong"])


def test_bootstrap_resamples_cases_and_shared_draw():
    pred = make_pred(n=120, K=3, seed=7, cases_per=4, task="t")   # BRACS-like: 4 slides per case
    an = analyzer(pred)
    # weights of slides of one case are identical within a case (cases are units)
    uniq, pidx = np.unique(an.d.cases, return_inverse=True)
    from src.wsi_pipeline.repeated_cv_bootstrap import draw_patient_weights
    W = draw_patient_weights(len(uniq), 5, np.random.default_rng(0))[:, pidx]
    for c in range(len(uniq)):
        cols = W[:, pidx == c]
        assert (cols == cols[:, [0]]).all()
    b1 = pv.bootstrap(an, n_bootstrap=60, seed=1, chunk=25)
    b2 = pv.bootstrap(an, n_bootstrap=60, seed=1, chunk=25)
    assert all(np.array_equal(b1[k], b2[k], equal_nan=True) for k in b1)
    # shared draw: Full-only, EAF-only and delta come from the same replicates (delta == eaf - full exactly)
    assert np.allclose(b1["macro_auroc_ovr_delta"], b1["macro_auroc_ovr_eaf"] - b1["macro_auroc_ovr_full"], equal_nan=True)
    # replay reproduces the panel's own bootstrap of the AUROC delta
    from src.wsi_pipeline import pathobench_panel as pp
    boot = pp.clustered_shared_draw_bootstrap(an.y, an.d.Pf, an.d.Pe, an.d.cases, 3, metrics=("macro_auroc_ovr",), n_bootstrap=60, seed=1, task_id="d/t")
    ref = boot["macro_auroc_ovr"].delta_reps
    mine = b1["macro_auroc_ovr_delta"]
    assert np.allclose(np.sort(mine[np.isfinite(mine)]), np.sort(ref), atol=1e-12)


def test_weighted_stats_equal_duplicated_sample():
    an = analyzer(make_pred(n=60, K=2, seed=2))
    w = np.random.default_rng(1).integers(0, 3, size=an.n).astype(float)
    w[:2] = 1
    idx = np.repeat(np.arange(an.n), w.astype(int))
    d = an.d
    d2 = pv.PairData("d/t", d.classes, d.y[idx], d.Pf[idx], d.Pe[idx], d.cases[idx], d.sample_ids[idx])
    a = an.stats(w[None, :])
    b = pv.PairAnalyzer(d2).stats(np.ones((1, len(idx))))
    for k in ("pearson", "spearman", "mean_abs_shift", "auroc_delta", "net_inversion_fraction", "balanced_accuracy_delta", "frac_changed"):
        assert a[k][0] == pytest.approx(b[k][0], abs=1e-9), k


def test_source_unchanged_logic():
    assert pv.source_unchanged({"a": "1"}, {"a": "1"})
    assert not pv.source_unchanged({"a": "1"}, {"a": "2"})
    assert not pv.source_unchanged({"a": "1"}, {"a": "1", "b": "2"})


def test_describe_labels():
    v = dict(auroc_delta=-0.04, balanced_accuracy_delta=-0.005, frac_changed=0.05, frac_correct_to_wrong=0.03, frac_wrong_to_correct=0.02,
             frac_wrong_to_wrong=0.0, net_inversion_fraction=0.04, frac_pairs_full_correct_eaf_wrong=0.08, frac_pairs_full_wrong_eaf_correct=0.04,
             spearman=0.9, mean_margin_shift=-0.01)
    assert pv.describe("x", v)[0] == "ranking_loss_decisions_similar"
    assert pv.describe("x", {**v, "frac_changed": 0.3})[0] == "ranking_loss_with_decision_change"
    assert pv.describe("x", {**v, "auroc_delta": 0.03})[0] == "ranking_gain"
