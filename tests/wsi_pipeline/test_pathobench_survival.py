"""Synthetic tests (in memory / tmp_path only, never the real store) for pathobench_survival."""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.wsi_pipeline import pathobench_survival as pb
from src.wsi_pipeline import tcga_survival as ts
from src.wsi_pipeline import tcga_survival_protocol as sp

CFG = sp.load_survival_config()


def _data(n=150, d=5, seed=0, signal=1.2, censor=0.4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    T = rng.exponential(scale=np.exp(-signal * X[:, 0]) * 100.0)
    C = rng.exponential(scale=100.0 / censor, size=n)
    t = np.maximum(np.minimum(T, C), 1e-3)
    e = (T <= C).astype(int)
    ids = [f"c{i:04d}" for i in range(n)]
    return X, t, e, ids


def _kfold(n, k=5, seed=1):
    f = np.random.default_rng(seed).permutation(n) % k
    return [(np.flatnonzero(f != i), np.flatnonzero(f == i)) for i in range(k)]


def _mc(n, reps=8, frac=0.25, seed=2):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        te = np.sort(rng.choice(n, int(n * frac), replace=False))
        out.append((np.setdiff1d(np.arange(n), te), te))
    return out


def _run(X, t, e, ids, folds, Xe=None, seeds=(1,), nb=60, **kw):
    return pb.run_survival_task("T", X, X if Xe is None else Xe, t, e, ids, folds, seeds=list(seeds), n_bootstrap=nb, config=CFG, **kw)


def _get(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def test_official_kfold_each_case_tested_once():
    X, t, e, ids = _data()
    r = _run(X, t, e, ids, _kfold(len(ids)))
    for rep in ("full", "eaf"):
        rows = _get(r["oof_risks"], representation=rep)
        assert sorted(x["case_id"] for x in rows) == sorted(ids)
    assert r["n_cases_tested"] == len(ids)
    p = _get(r["pooled"], representation="full", metric="uno_c")[0]
    assert p["n_cases_covered"] == len(ids) and 0.5 < p["mean_over_seeds"] < 1
    assert r["metrics_convention"] == "sksurv" and r["metrics_backend"]["name"] == "numpy"
    assert all(a["case_overlap"] == 0 and a["full_eaf_same_folds"] for a in r["split_audit"])
    json.dumps(r)


def test_repeated_folds_average_normalised_risk():
    X, t, e, ids = _data()
    folds = _mc(len(ids))
    r = _run(X, t, e, ids, folds)
    rows = _get(r["oof_risks"], representation="full")
    cnt = np.zeros(len(ids))
    for _, te in folds:
        cnt[te] += 1
    assert cnt.max() > 1 and len(rows) == int(cnt.sum())     # cases held out several times
    p = _get(r["pooled"], representation="full", metric="uno_c")[0]
    assert p["n_cases_covered"] == int((cnt > 0).sum())
    assert r["n_cases_tested"] == int((cnt > 0).sum())


def test_train_only_fit_poisoned_test_cannot_change_fold_fit():
    X, t, e, ids = _data()
    folds = _kfold(len(ids))
    a = _run(X, t, e, ids, folds, nb=0)
    te = folds[2][1]
    X2, t2, e2 = X.copy(), t.copy(), e.copy()
    X2[te] += 1e3 * np.random.default_rng(9).normal(size=(len(te), X.shape[1]))
    t2[te] = t2[te] * 50 + 1e4
    e2[te] = 1 - e2[te]
    b = _run(X2, t2, e2, ids, folds, nb=0)
    for rep in ("full", "eaf"):
        ra = _get(a["per_fold"], fold=2, representation=rep, metric="uno_c")[0]
        rb = _get(b["per_fold"], fold=2, representation=rep, metric="uno_c")[0]
        assert ra["alpha"] == rb["alpha"] and ra["tau_eff"] == rb["tau_eff"]
    # train-side fit of fold 2 unchanged -> risks on train-invariant scale are checked through alpha/tau; other folds' train sets DID change
    assert _get(a["per_fold"], fold=2, metric="ibs", representation="full")[0]["n_train"] == len(folds[2][0])


def test_tau_and_censoring_are_train_only_per_fold():
    X, t, e, ids = _data()
    folds = _kfold(len(ids))
    r = _run(X, t, e, ids, folds, nb=0)
    for k, (tr, _) in enumerate(folds):
        km = ts.km_censoring_distribution(t[tr], e[tr].astype(bool))
        want = ts.effective_tau(km, float(np.quantile(t[tr], CFG.tau_quantile)), CFG.g_floor)
        got = _get(r["per_fold"], fold=k, representation="full", metric="uno_c")[0]["tau_eff"]
        assert got == want


def test_identical_folds_and_zero_delta_when_representations_equal():
    X, t, e, ids = _data()
    r = _run(X, t, e, ids, _kfold(len(ids)), nb=50)
    for row in r["paired_deltas"]:
        assert row["delta_mean"] == 0.0 and row["mean_full"] == row["mean_eaf"]
        assert row["ci_low"] == 0.0 and row["ci_high"] == 0.0
        assert row["delta_favours_eaf"] is False
    for k in range(5):
        f = _get(r["per_fold"], fold=k, metric="uno_c", representation="full")[0]
        g = _get(r["per_fold"], fold=k, metric="uno_c", representation="eaf")[0]
        assert f["value"] == g["value"] and f["alpha"] == g["alpha"]


def test_skipped_fold_reasons():
    X, t, e, ids = _data(n=120)
    n = len(ids)
    ev = np.flatnonzero(e == 1)
    ce = np.flatnonzero(e == 0)
    # train events < 10: train = 5 events + censored
    tr1 = np.r_[ev[:5], ce[:40]]
    te1 = np.setdiff1d(np.arange(n), tr1)
    # test events < 3: test = 2 events + censored
    te2 = np.r_[ev[:2], ce[:20]]
    tr2 = np.setdiff1d(np.arange(n), te2)
    # ok fold
    good = _kfold(n)[0]
    # empty test
    r = _run(X, t, e, ids, [(tr1, te1), (tr2, te2), good, (np.arange(n), np.array([], int)), good, good], nb=0)
    codes = {(s["fold"], s["reason"]) for s in r["skipped"] if s["scope"] == "fold"}
    assert (0, "train_events_below_min") in codes and (1, "test_events_below_min") in codes and (3, "empty_test_fold") in codes
    assert all(a["skipped"] for a in r["split_audit"] if a["fold"] in (0, 1, 3))
    assert not _get(r["per_fold"], fold=0)


def test_degenerate_censoring_and_ibs_not_computable_reasons():
    rng = np.random.default_rng(0)
    n = 90
    t = np.r_[np.linspace(100, 200, 15), rng.uniform(1, 10, 60), np.linspace(100, 200, 15)]
    e = np.r_[np.ones(15), np.zeros(60), np.ones(15)].astype(int)
    X = rng.normal(size=(n, 3))
    ids = [f"d{i}" for i in range(n)]
    tr = np.arange(75)
    te = np.arange(75, 90)
    r = _run(X, t, e, ids, [(tr, te)] * 3, nb=0, run_excluded=True)
    assert any(s["reason"] == "degenerate_censoring_train" for s in r["skipped"])
    # IBS not computable: test events all after tau_eff
    X, t, e, ids = _data(n=150)
    folds = _kfold(150)
    tr, te = folds[0]
    t2 = t.copy()
    tau = ts.effective_tau(ts.km_censoring_distribution(t[tr], e[tr].astype(bool)), float(np.quantile(t[tr], CFG.tau_quantile)), CFG.g_floor)
    evt = te[e[te] == 1]
    t2[evt] = t[tr].max() * 10
    r = _run(X, t2, e, ids, folds, nb=0)
    assert any(s["reason"] == "ibs_test_events_in_window_below_min" and s["metric"] == "ibs" and s["fold"] == 0 for s in r["skipped"]), tau
    assert not _get(r["oof_risks"], fold=0) == []           # C-indices of that fold are still computed
    assert _get(r["per_fold"], fold=0, metric="uno_c")[0]["status"] in ("ok", "skipped")


@pytest.mark.parametrize("n,label", [(19, "excluded"), (20, "secondary_low_power"), (39, "secondary_low_power"), (40, "primary")])
def test_eligibility_boundaries(n, label):
    assert pb.survival_eligibility(n) == label
    assert pb.survival_eligibility(n, CFG) == label


def test_excluded_task_short_circuits():
    X, t, e, ids = _data(n=60, censor=3.0)
    idx = np.flatnonzero(e == 1)
    e2 = np.zeros_like(e)
    e2[idx[:15]] = 1
    r = _run(X, t, e2, ids, _kfold(60))
    assert r["eligibility"]["label"] == "excluded" and r["skipped"][0]["reason"] == "excluded_low_events"
    assert not r["per_fold"] and not r["paired_deltas"]
    r2 = _run(X, t, e2, ids, _kfold(60), run_excluded=True, nb=0)
    assert r2["eligibility"]["label"] == "excluded" and r2["per_fold"] is not None


def test_shared_draw_bootstrap_ci_and_accounting():
    X, t, e, ids = _data(n=200, seed=3, signal=1.5)
    noise = np.random.default_rng(5).normal(size=X.shape)
    r = _run(X, t, e, ids, _kfold(200), Xe=X, nb=200, return_internals=True)
    r_noise = _run(noise, t, e, ids, _kfold(200), Xe=X, nb=300, return_internals=True)    # Full = noise, EAF = signal
    M = r_noise["_bootstrap_weights"]
    assert M.shape == (300, 200) and np.all(M.sum(1) == 200)
    d = _get(r_noise["paired_deltas"], metric="uno_c")[0]
    assert d["delta_mean"] > 0.1 and d["ci_low"] > 0 and d["ci_low"] <= d["delta_mean"] <= d["ci_high"] and d["delta_favours_eaf"]
    for row in r_noise["paired_deltas"]:
        assert row["n_bootstrap_valid"] + row["n_bootstrap_invalid"] == 300
        assert sum(json.loads(row["invalid_reasons"]).values()) == row["n_bootstrap_invalid"]
    # the weights (case draw) do not depend on the representations: same task/config -> same draw
    r_b = _run(X, t, e, ids, _kfold(200), Xe=noise, nb=300, return_internals=True)
    assert np.array_equal(r_b["_bootstrap_weights"], M)
    dd = _get(r_b["paired_deltas"], metric="uno_c")[0]
    assert dd["delta_mean"] < 0 and not dd["delta_favours_eaf"]


def test_bootstrap_invalid_replicates_accounted(monkeypatch):
    X, t, e, ids = _data(n=100)
    n = len(ids)
    cens = np.flatnonzero(e == 0)

    def fake(n_, nb, rng):
        W = np.zeros((nb, n_))
        W[:, cens[0]] = n_                        # all mass on one censored case
        W[0] = 1.0                                # one healthy replicate
        return W

    monkeypatch.setattr(pb, "draw_patient_weights", fake)
    r = _run(X, t, e, ids, _kfold(n), nb=10)
    for row in r["paired_deltas"]:
        # C-indices need events in the resample; IBS only needs covered cases (a censored-only resample is still scorable)
        want = 10 if row["metric"] == "ibs" else 1
        assert row["n_bootstrap_valid"] == want and row["n_bootstrap_invalid"] == 10 - want
        reasons = json.loads(row["invalid_reasons"])
        assert sum(reasons.values()) == 10 - want
        if row["metric"] != "ibs":
            assert reasons == {"zero_events_in_resample": 9}
        assert set(reasons) <= {"zero_events_in_resample", "ibs_not_computable", "no_comparable_pairs", "no_ipcw_pairs_degenerate_censoring", "non_finite_value"}


def test_ibs_delta_direction_semantics():
    X, t, e, ids = _data(n=200, seed=3, signal=1.5)
    noise = np.random.default_rng(5).normal(size=X.shape)
    r = _run(noise, t, e, ids, _kfold(200), Xe=X, nb=40)
    by = {row["metric"]: row for row in r["paired_deltas"]}
    assert by["ibs"]["delta_direction"] == "lower_is_better" and by["uno_c"]["delta_direction"] == "higher_is_better"
    assert by["ibs"]["delta_favours_eaf"] == (by["ibs"]["delta_mean"] < 0)
    assert by["uno_c"]["delta_favours_eaf"] == (by["uno_c"]["delta_mean"] > 0)
    assert abs(by["ibs"]["delta_mean"] - (by["ibs"]["mean_eaf"] - by["ibs"]["mean_full"])) < 1e-12


def test_deterministic():
    X, t, e, ids = _data()
    noise = np.random.default_rng(5).normal(size=X.shape)
    a = _run(X, t, e, ids, _kfold(len(ids)), Xe=noise, seeds=(1, 2), nb=40)
    b = _run(X, t, e, ids, _kfold(len(ids)), Xe=noise, seeds=(1, 2), nb=40)
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def test_input_validation_duplicate_cases():
    X, t, e, ids = _data(n=60)
    ids[1] = ids[0]
    with pytest.raises(sp.PairingError):
        _run(X, t, e, ids, _kfold(60))
    X, t, e, ids = _data(n=60)
    with pytest.raises(sp.PatientLeakageError):
        _run(X, t, e, ids, [(np.arange(50), np.arange(40, 60))])


def test_regression_matches_tcga_protocol_path():
    X, t, e, ids = _data(n=160, seed=7)
    noise = np.random.default_rng(11).normal(size=X.shape)
    seed = 3
    f = ts.make_patient_folds(ids, e, n_folds=CFG.n_folds, seed=seed)
    folds = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(CFG.n_folds)]
    mine = pb.run_survival_task("T", noise, X, t, e, ids, folds, seeds=[seed], n_bootstrap=50, config=CFG)
    ref = sp.evaluate_paired_endpoint("T", "survival", ids, t, e, noise, X, CFG, seeds=[seed], n_bootstrap=50)
    for m in sp.METRICS:
        for rep in ("full", "eaf"):
            assert _get(mine["pooled"], representation=rep, metric=m)[0]["per_seed"][0] == ref.bootstrap.point[m][rep][0]
        s = sp.summarise_delta(ref.bootstrap, m, CFG.ci_level)
        d = _get(mine["paired_deltas"], metric=m)[0]
        assert d["delta_mean"] == s["delta_mean"] and d["ci_low"] == s["ci_low"] and d["ci_high"] == s["ci_high"]
        assert d["n_bootstrap_valid"] == s["n_bootstrap_valid"]
    for row in ref.fold_metrics:
        rep = "full" if row["representation"] == CFG.baseline_name else "eaf"
        mv = _get(mine["per_fold"], seed=seed, fold=row["fold"], representation=rep, metric=row["metric"])[0]
        assert mv["status"] == row["status"]
        if row["status"] == "ok":
            assert mv["value"] == row["value"] and mv["alpha"] == row["alpha"]
