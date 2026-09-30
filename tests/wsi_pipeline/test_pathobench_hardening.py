from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from src.wsi_pipeline import pathobench_hardening as ph
from src.wsi_pipeline import pathobench_panel as pp
from tests.helpers.no_gpu import forbid_gpu

REPS = ("full", "eaf_keep15")


@pytest.fixture(autouse=True)
def _nogpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


def make_frames(n=120, K=2, seed=0, n_boot=200):
    rng = np.random.default_rng(seed)
    cases = np.array([f"c{i // 2}" for i in range(n)])
    y = np.arange(n) % K
    rows = []
    for rep, sh in zip(REPS, (1.0, 0.7)):
        logits = rng.normal(size=(n, K)) + sh * np.eye(K)[y] * 1.2
        P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        for i in range(n):
            s = repr(float(P[i, 1])) if K == 2 else ";".join(f"{v:.8g}" for v in P[i])
            rows.append({"dataset": "d", "task": "t", "representation": rep, "fold": f"fold_{i % 5}", "sample_id": f"s{i}",
                         "case_id": cases[i], "y_true": str(y[i]), "y_score": s})
    pred = pd.DataFrame(rows)
    td = ph.load_task_data(pred, "d", "t", REPS)
    metrics = ["macro_auroc_ovr"] if K > 2 else ["auroc", "auprc"]
    boot = pp.clustered_shared_draw_bootstrap(td.y, td.proba[REPS[0]], td.proba[REPS[1]], td.cases, K, metrics=metrics,
                                              n_bootstrap=n_boot, seed=42, task_id="d/t")
    pts = ph.point_values(td, REPS, metrics)
    prow = []
    for m in metrics:
        lo, hi = pp.percentile_ci(boot[m].delta_reps)
        prow.append({"dataset": "d", "task": "t", "family": "morphology", "metric": m, "mean_full": pts[m]["full"],
                     "mean_eaf": pts[m]["eaf"], "delta": pts[m]["eaf"] - pts[m]["full"], "ci_low": lo, "ci_high": hi})
    return pred, pd.DataFrame(prow)


def cfg():
    return ph.load_config()


# ------------------------------------------------------------------ multiplicity
P = [0.001, 0.008, 0.039, 0.041, 0.042, 0.60]


def test_bh_hand_computed():
    q = ph.bh_qvalues([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(q, [0.02, 0.04, 0.04, 0.02])


@pytest.mark.parametrize("p", [P, [0.5, 0.5, 0.5], [0.2], [1.0, 0.0001, 0.03, 0.03]])
def test_bh_holm_match_statsmodels(p):
    assert np.allclose(ph.bh_qvalues(p), multipletests(p, method="fdr_bh")[1])
    assert np.allclose(ph.holm_adjusted(p), multipletests(p, method="holm")[1])


def test_holm_hand():
    assert np.allclose(ph.holm_adjusted([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


# ------------------------------------------------------------------ p-value
def test_pvalue_convention_and_boundaries():
    assert ph.bootstrap_pvalue(np.full(99, 0.1)) == pytest.approx(2 * 1 / 100)         # all positive: min p = 2/(B+1)
    assert ph.bootstrap_pvalue(np.full(99, -0.1)) == pytest.approx(0.02)
    assert ph.bootstrap_pvalue(np.zeros(9)) == 1.0                                       # ties at 0 -> capped at 1
    d = np.array([-1, -1, 1, 1, 1, 1, 1, 1, 1, 1.0])                                     # 2 <=0 -> (2+1)/11
    assert ph.bootstrap_pvalue(d) == pytest.approx(2 * 3 / 11)
    assert ph.bootstrap_pvalue(np.array([np.nan, 1.0, 1.0])) == pytest.approx(2 * 1 / 3)  # NaN replicates ignored
    assert np.isnan(ph.bootstrap_pvalue(np.array([np.nan])))


# ------------------------------------------------------------------ retention
def test_retention_formula_and_rule():
    r, st = ph.retention(0.80, 0.70)
    assert r == pytest.approx(0.2 / 0.3) and st == "R_reported"
    r, st = ph.retention(0.60, 0.55)                       # full-0.5 = 0.10 exactly -> reported
    assert st == "R_reported" and r == pytest.approx(0.5)
    r, st = ph.retention(0.599, 0.55)
    assert np.isnan(r) and "full_too_close_to_chance" in st


def test_retention_ci_drops_low_denominator():
    a = np.array([0.8, 0.8, 0.55, 0.5, np.nan])
    b = np.array([0.7, 0.9, 0.9, 0.9, 0.9])
    lo, hi, used, dropped = ph.retention_ci(a, b)
    assert (used, dropped) == (2, 2) and lo <= hi
    assert np.isnan(ph.retention_ci(np.array([0.5]), np.array([0.6]))[0])


# ------------------------------------------------------------------ heterogeneity
@pytest.mark.parametrize("delta,lo,hi,exp", [
    (0.0, -0.03, 0.03, "preserved"),                 # w = 0.06 exactly
    (0.0, -0.031, 0.03, "uncertain_wide_ci"),
    (-0.02, -0.05, 0.0, "preserved"),                # CI touches 0 from below
    (0.02, 0.0, 0.05, "preserved"),                  # CI touches 0 from above
    (-0.02, -0.05, -0.001, "modest_degradation"),
    (-0.10, -0.12, -0.05, "large_degradation"),      # delta = -0.10 boundary
    (-0.0999, -0.12, -0.05, "modest_degradation"),
    (0.05, 0.01, 0.09, "positive_delta"),
    (0.10, 0.05, 0.15, "large_positive_delta"),
    (0.0999, 0.05, 0.15, "positive_delta"),
    (-0.03, -0.12, 0.05, "uncertain_wide_ci"),
])
def test_classification(delta, lo, hi, exp):
    assert ph.classify_heterogeneity(delta, lo, hi) == exp


def test_ranking_abs():
    assert list(ph.rank_abs([0.01, -0.05, 0.03, -0.03])) == [4, 1, 2, 2]


# ------------------------------------------------------------------ cancellation / conclusion
def test_cancellation():
    c = ph.cancellation([-0.05, 0.002, 0.05])
    assert c["sum_abs_delta"] == pytest.approx(0.102) and c["abs_sum_delta"] == pytest.approx(0.002) and c["signed_effects_cancel"]
    c = ph.cancellation([-0.02, -0.03])
    assert not c["signed_effects_cancel"] and c["cancellation_gap"] == pytest.approx(0)


def test_conclusion_supported_logic():
    ok = ph.conclusion_check(["preserved", "modest_degradation"], [-0.02, -0.05], [0.02, -0.01])
    assert ok["conclusion_supported"]
    assert not ph.conclusion_check(["large_degradation", "preserved"], [-0.2, -0.02], [-0.1, 0.02])["conclusion_supported"]
    allneg = ph.conclusion_check(["modest_degradation"] * 3, [-0.05] * 3, [-0.01] * 3)
    assert allneg["all_negative_excluding_zero"] and not allneg["conclusion_supported"]
    assert not ph.conclusion_check(["positive_delta"] * 2, [0.01] * 2, [0.05] * 2)["conclusion_supported"]


def test_frozen_config_strings():
    c = cfg()
    assert c["conclusion"]["string"] == ph.CONCLUSION
    assert c["heterogeneity"]["narrow_ci_width"] == 0.06 and c["retention"]["min_full_above_chance"] == 0.10


# ------------------------------------------------------------------ reproduction
@pytest.mark.parametrize("K", [2, 3])
def test_reproduces_source_ci_and_replay_bit_equal(K):
    pred, paired = make_frames(K=K)
    res = ph.compute_from_frames(pred, paired, cfg(), reps=REPS, n_bootstrap=200, seed=42, tasks=["d/t"])
    t = res["table"]
    assert all(r["ok"] for r in res["reproduction"])
    head = t[t["bh_family"] == "primary_auroc"].iloc[0]
    assert head["R_status"] == ("R_not_defined_multiclass" if K == 3 else head["R_status"])
    assert 0 < head["p_boot"] <= 1 and head["boot_sd"] > 0


def test_fails_loudly_when_source_ci_differs():
    pred, paired = make_frames()
    paired.loc[0, "ci_low"] -= 0.05
    with pytest.raises(ph.HardeningError):
        ph.compute_from_frames(pred, paired, cfg(), reps=REPS, n_bootstrap=200, seed=42, tasks=["d/t"])


def test_replicates_match_evaluator_including_seed():
    pred, paired = make_frames()
    td = ph.load_task_data(pred, "d", "t", REPS)
    rep = ph.replay_bootstrap(td, REPS, ["auroc"], n_bootstrap=200, seed=42)["auroc"]["delta"]
    ref = pp.clustered_shared_draw_bootstrap(td.y, td.proba[REPS[0]], td.proba[REPS[1]], td.cases, 2, metrics=["auroc"],
                                             n_bootstrap=200, seed=42, task_id="d/t")["auroc"].delta_reps
    assert np.array_equal(rep[np.isfinite(rep)], ref)
    other = ph.replay_bootstrap(td, REPS, ["auroc"], n_bootstrap=200, seed=7)["auroc"]["delta"]
    assert not np.allclose(other, rep)


def test_sha256_tree(tmp_path):
    (tmp_path / "a.csv").write_text("x")
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "b.csv").write_text("y")
    before = ph.sha256_tree(tmp_path)
    assert set(before) == {"a.csv", str(__import__("pathlib").Path("s/b.csv"))}
    (tmp_path / "a.csv").write_text("z")
    assert ph.sha256_tree(tmp_path) != before


def test_no_cuda_initialised():
    import sys
    from src.wsi_pipeline.cpu_only import assert_no_cuda_initialised
    assert_no_cuda_initialised()
    torch = sys.modules.get("torch")
    if torch is not None:
        assert not torch.cuda.is_initialized()
