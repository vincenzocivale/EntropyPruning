from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src.wsi_pipeline import tcga_survival as ts
from src.wsi_pipeline.paired_comparison import PairedSurvivalPrediction


# ---------------------------------------------------------------- helpers
def _brute_harrell(t, e, r):
    num = den = 0.0
    for i in range(len(t)):
        for j in range(len(t)):
            if e[i] and t[i] < t[j]:
                den += 1
                num += 1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0
    return num / den


def _synthetic_survival(n=300, d=8, seed=0, censor_rate=0.3, signal=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    lp = signal * X[:, 0]
    T = rng.exponential(scale=np.exp(-lp) * 100.0)
    C = rng.exponential(scale=100.0 / max(censor_rate, 1e-6) * 0.5, size=n)
    time = np.maximum(np.minimum(T, C), 1e-3)
    event = (T <= C).astype(int)
    return X, time, event


# ---------------------------------------------------------------- Harrell
def test_harrell_hand_values():
    t, e = [1, 2, 3, 4], [1, 1, 0, 1]
    assert ts.harrell_cindex(t, e, [4, 3, 2, 1]) == (1.0, 5.0)
    c, n = ts.harrell_cindex(t, e, [1, 3, 2, 4])
    assert n == 5 and c == pytest.approx(0.2)


def test_harrell_ties_and_censoring_rules():
    # censored earlier subject is never the anchor of a pair
    c, n = ts.harrell_cindex([1, 2], [0, 1], [0.0, 1.0])
    assert np.isnan(c) and n == 0
    # tied risk counts 0.5
    c, n = ts.harrell_cindex([1, 2], [1, 1], [1.0, 1.0])
    assert c == 0.5 and n == 1
    # tied times are not comparable
    c, n = ts.harrell_cindex([2, 2], [1, 1], [1.0, 0.0])
    assert n == 0


def test_harrell_matches_bruteforce():
    rng = np.random.default_rng(1)
    t = rng.integers(1, 30, 80).astype(float)  # many ties in time
    e = rng.integers(0, 2, 80)
    r = rng.integers(0, 10, 80).astype(float)  # many ties in risk
    assert ts.harrell_cindex(t, e, r)[0] == pytest.approx(_brute_harrell(t, e, r))


# ---------------------------------------------------------------- KM / Uno
def test_censoring_km_hand_values():
    times, G = ts.km_censoring_distribution([1, 2, 3, 4], [1, 0, 1, 0])
    assert list(times) == [1, 2, 3, 4]
    assert G == pytest.approx([1.0, 2 / 3, 2 / 3, 0.0])
    assert ts.eval_censoring_G((times, G), [0.5, 1, 2.5, 10]) == pytest.approx([1.0, 1.0, 2 / 3, 0.0])


def test_uno_equals_harrell_without_censoring():
    rng = np.random.default_rng(2)
    t = rng.uniform(1, 10, 60)
    e = np.ones(60, dtype=int)
    r = rng.normal(size=60)
    c_u, _, tau_eff = ts.uno_cindex(t, e, t, e, r, tau=t.max() + 1)
    assert c_u == pytest.approx(ts.harrell_cindex(t, e, r)[0])
    assert tau_eff == pytest.approx(t.max() + 1) or tau_eff <= t.max() + 1


def test_uno_matches_bruteforce_ipcw():
    rng = np.random.default_rng(3)
    ttr, etr = rng.uniform(1, 20, 100), rng.integers(0, 2, 100)
    tte, ete, r = rng.uniform(1, 20, 50), rng.integers(0, 2, 50), rng.normal(size=50)
    tau = 12.0
    km = ts.km_censoring_distribution(ttr, etr)
    tau_eff = ts.effective_tau(km, tau)
    num = den = 0.0
    for i in range(50):
        G = float(ts.eval_censoring_G(km, tte[i]))
        if not (ete[i] and tte[i] < tau_eff and G >= ts.G_FLOOR):
            continue
        for j in range(50):
            if tte[i] < tte[j]:
                w = 1 / G**2
                den += w
                num += w * (1.0 if r[i] > r[j] else 0.5 if r[i] == r[j] else 0.0)
    c, d, tau_ret = ts.uno_cindex(ttr, etr, tte, ete, r, tau)
    assert tau_ret == tau_eff
    assert c == pytest.approx(num / den) and d == pytest.approx(den)


def test_uno_truncation_removes_late_events():
    # the late event (t=100) beyond tau must not affect the value
    t = np.array([1.0, 2.0, 3.0, 100.0])
    e = np.array([1, 1, 1, 1])
    c1, _, _ = ts.uno_cindex(t, e, t, e, [4.0, 3.0, 2.0, 1.0], tau=10)
    c2, _, _ = ts.uno_cindex(t, e, t, e, [4.0, 3.0, 2.0, -50.0], tau=10)
    assert c1 == c2 == 1.0


# ---------------------------------------------------------------- Brier / IBS
def test_brier_known_values():
    t, e = np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4, dtype=bool)
    grid = np.array([2.5])
    perfect = np.array([[0.0], [0.0], [1.0], [1.0]])
    assert ts.brier_scores(t, e, t, e, perfect, grid)[0] == pytest.approx(0.0)
    const = np.full((4, 1), 0.5)
    assert ts.brier_scores(t, e, t, e, const, grid)[0] == pytest.approx(0.25)


def test_brier_ipcw_bruteforce_and_ibs_integral():
    rng = np.random.default_rng(4)
    ttr, etr = rng.uniform(1, 20, 120), rng.integers(0, 2, 120).astype(bool)
    tte, ete = rng.uniform(1, 20, 40), rng.integers(0, 2, 40).astype(bool)
    grid = np.linspace(3, 10, 6)
    surv = rng.uniform(0, 1, (40, 6))
    km = ts.km_censoring_distribution(ttr, etr)
    ref = []
    for k, tt in enumerate(grid):
        acc = 0.0
        for i in range(40):
            if ete[i] and tte[i] <= tt:
                acc += surv[i, k] ** 2 / float(ts.eval_censoring_G(km, tte[i]))
            elif tte[i] > tt:
                acc += (1 - surv[i, k]) ** 2 / float(ts.eval_censoring_G(km, tt))
        ref.append(acc / 40)
    bs = ts.brier_scores(ttr, etr, tte, ete, surv, grid)
    assert bs == pytest.approx(ref)
    assert ts.integrated_brier_score(np.full(6, 0.2), grid) == pytest.approx(0.2)


def test_ibs_grid_skip_reasons():
    km = ts.km_censoring_distribution([1.0, 2.0, 3.0], [1, 1, 1])
    grid, why = ts.ibs_time_grid([1.0, 2.0], [1, 1], km, tau=5.0)
    assert grid is None and "fewer than" in why
    # censoring distribution collapses immediately -> not computable
    km0 = ts.km_censoring_distribution([1.0, 1.5, 2.0], [0, 0, 0])
    grid, why = ts.ibs_time_grid(np.arange(1, 11.0), np.ones(10), km0, tau=8.0)
    assert grid is None and "degenerate" in why


# ---------------------------------------------------------------- Cox
def test_cox_gradient_check():
    from scipy.optimize import check_grad

    rng = np.random.default_rng(5)
    X = rng.normal(size=(50, 4))
    t = rng.integers(1, 15, 50).astype(float)  # ties
    e = rng.integers(0, 2, 50)
    f = lambda w: ts.cox_neg_loglik_and_grad(w, X, t, e, alpha=0.3)[0]
    g = lambda w: ts.cox_neg_loglik_and_grad(w, X, t, e, alpha=0.3)[1]
    assert check_grad(f, g, rng.normal(size=4) * 0.1) < 1e-5


def test_cox_matches_statsmodels_phreg():
    from statsmodels.duration.hazard_regression import PHReg

    X, t, e = _synthetic_survival(n=200, d=3, seed=6)
    t = np.round(t, 0) + 1  # introduce ties (Breslow in both)
    model = ts.CoxRidge(alpha=0.0, max_iter=500).fit(X, t, e, standardize=False)
    ref = PHReg(t, X, status=e, ties="breslow").fit(disp=False)
    np.testing.assert_allclose(model.coef_, ref.params, atol=2e-3)


def test_cox_learns_signal_and_survival_monotone():
    X, t, e = _synthetic_survival(n=400, d=5, seed=7, signal=1.2)
    model = ts.CoxRidge(alpha=0.01).fit(X[:300], t[:300], e[:300])
    c, _ = ts.harrell_cindex(t[300:], e[300:], model.predict_risk(X[300:]))
    assert c > 0.65
    grid = np.linspace(t.min(), np.quantile(t, 0.8), 10)
    S = model.predict_survival(X[300:], grid)
    assert np.all(np.diff(S, axis=1) <= 1e-12) and S.min() >= 0 and S.max() <= 1


# ---------------------------------------------------------------- cleaning
def test_clean_survival_table_censoring_and_missing():
    ids = ["a", "b", "c", "d", "e", "f", "g", "g", "h", "h", ""]
    time = [10, "NA", 0, -5, 7, "[Not Available]", 3, 3, 4, 5, 9]
    event = [1, 1, 1, 1, 2, 1, 0, 0, 1, 1, 1]
    r = ts.clean_survival_table(ids, time, event)
    assert r.patient_ids == ["a", "g"]
    assert list(r.time) == [10.0, 3.0] and list(r.event) == [1, 0]
    d = r.dropped
    assert d["missing_time"] == 2 and d["nonpositive_time"] == 2 and d["missing_or_invalid_event"] == 1
    assert d["duplicate_identical"] == 1 and d["duplicate_conflict"] == 1 and d["missing_patient_id"] == 1


def test_endpoint_column_variants(tmp_path):
    rows = [{"bcr_patient_barcode": "TCGA-AA-0001", "type": "BRCA", "OS": "1", "OS.time": "100"},
            {"bcr_patient_barcode": "TCGA-AA-0002", "type": "LUAD", "OS": "0", "OS.time": "50"}]
    clean, why = ts.load_endpoint_from_rows(rows, list(rows[0]), "OS")
    assert why is None and clean.patient_ids == ["TCGA-AA-0001", "TCGA-AA-0002"]
    clean, why = ts.load_endpoint_from_rows(rows, list(rows[0]), "PFI")
    assert clean is None and why == ts.SKIP_ENDPOINT_COLUMNS_MISSING
    path = tmp_path / "cdr.csv"
    path.write_text("bcr_patient_barcode,type,OS,OS.time\nTCGA-AA-0001,BRCA,1,100\nTCGA-AA-0002,LUAD,0,50\n")
    kept, _ = ts.read_clinical_table(path, cohort="TCGA-BRCA")
    assert [r["bcr_patient_barcode"] for r in kept] == ["TCGA-AA-0001"]


def test_patient_id_slide_helpers_and_mean_aggregation():
    assert ts.tcga_patient_id("TCGA-AR-A24Z-01Z-00-DX1.C88AFF18") == "TCGA-AR-A24Z"
    assert ts.is_tumour_slide("TCGA-AR-A24Z-01Z-00-DX1.X") and not ts.is_tumour_slide("TCGA-AR-A24Z-11A-00-DX1.X")
    sids = ["TCGA-AA-0001-01Z-00-DX1.a", "TCGA-AA-0002-01Z-00-DX1.b", "TCGA-AA-0001-01Z-00-DX2.c"]
    emb = np.array([[1.0, 1.0], [5.0, 5.0], [3.0, 5.0]])
    pids, X, n = ts.aggregate_patient_embeddings(sids, emb)
    assert pids == ["TCGA-AA-0001", "TCGA-AA-0002"]
    np.testing.assert_allclose(X, [[2.0, 3.0], [5.0, 5.0]])
    assert n == {"TCGA-AA-0001": 2, "TCGA-AA-0002": 1}


# ---------------------------------------------------------------- folds
def test_patient_disjoint_folds_and_determinism():
    ids = [f"p{i}" for i in range(100)]
    ev = np.array([i % 3 == 0 for i in range(100)]).astype(int)
    f1 = ts.make_patient_folds(ids, ev, n_folds=5, seed=1)
    f2 = ts.make_patient_folds(ids, ev, n_folds=5, seed=1)
    assert (f1 == f2).all() and sorted(set(f1)) == [0, 1, 2, 3, 4]
    for k in range(5):  # each event class spread across folds
        assert 5 <= ev[f1 == k].sum() <= 8
    with pytest.raises(ValueError):
        ts.make_patient_folds(["a", "a", "b"], [1, 0, 1], n_folds=2, seed=0)


# ---------------------------------------------------------------- paired bootstrap
def test_paired_bootstrap_point_values_and_null():
    X, t, e = _synthetic_survival(n=150, seed=8)
    r = X[:, 0]
    preds = [PairedSurvivalPrediction(f"p{i}", int(e[i]), float(t[i]), float(r[i]), float(r[i])) for i in range(150)]
    res, extra = ts.paired_delta_cindex_numpy(preds, n_bootstrap=200, seed=0)
    assert res.value_a == pytest.approx(ts.harrell_cindex(t, e, r)[0])
    assert res.delta == 0 and res.ci_low == 0 == res.ci_high


def test_paired_bootstrap_detects_better_representation():
    rng = np.random.default_rng(9)
    X, t, e = _synthetic_survival(n=250, seed=9, signal=1.5)
    good, bad = X[:, 0], rng.normal(size=250)
    preds = [PairedSurvivalPrediction(f"p{i}", int(e[i]), float(t[i]), float(bad[i]), float(good[i])) for i in range(250)]
    for kind in ("harrell", "uno"):
        res, extra = ts.paired_delta_cindex_numpy(preds, kind=kind, n_bootstrap=300, seed=1, tau=float(np.quantile(t, 0.75)))
        assert res.delta > 0.1 and res.ci_low > 0 and extra["p_value"] < 0.05


def test_bootstrap_matrix_form_equals_direct_resample():
    X, t, e = _synthetic_survival(n=60, seed=10)
    r = X[:, 0]
    W = ts._comparable(t, e.astype(bool)).astype(float)
    A = W * ts._concordance_matrix(r)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 60, 60)
    M = np.bincount(idx, minlength=60)[None, :].astype(float)
    direct = _brute_harrell(t[idx], e[idx], r[idx])
    assert ts._bootstrap_quadratic(A, W, M)[0] == pytest.approx(direct)


# ---------------------------------------------------------------- orchestration
def _run(n=240, seed=11, **kw):
    X, t, e = _synthetic_survival(n=n, d=6, seed=seed, signal=1.5)
    rng = np.random.default_rng(seed)
    pids = [f"TCGA-AA-{i:04d}" for i in range(n)]
    feats = {"full": np.c_[rng.normal(size=(n, 5)), 0.2 * X[:, 0]],
             "eaf_keep15": np.c_[rng.normal(size=(n, 5)), X[:, 0]]}
    return ts.evaluate_endpoint("TCGA-TEST", "OS", pids, t, e, feats, alpha=kw.pop("alpha", 0.1), n_bootstrap=100, **kw), pids, t, e


def test_evaluate_endpoint_paired_outputs():
    res, pids, t, e = _run()
    assert not [s for s in res.skipped if s["reason"] in (ts.SKIP_INSUFFICIENT_EVENTS, ts.SKIP_INSUFFICIENT_FOLDS)]
    # patient-disjoint: every patient predicted exactly once per representation
    by_rep = {}
    for row in res.predictions:
        by_rep.setdefault(row["representation"], []).append(row)
    assert set(by_rep) == {"full", "eaf_keep15"}
    for rows in by_rep.values():
        seen = [r["patient_id"] for r in rows]
        assert len(seen) == len(set(seen))
    # pairing: identical patient->fold map and identical (time, event) for both representations
    fold_map = {rep: {r["patient_id"]: (r["fold"], r["time"], r["event"]) for r in rows} for rep, rows in by_rep.items()}
    assert fold_map["full"] == fold_map["eaf_keep15"]
    metrics = {(m["representation"], m["scope"], m["metric"]): m for m in res.metrics if m["fold"] in ("", None) or m["scope"] != "fold"}
    assert metrics[("eaf_keep15", "pooled_oof", "harrell_cindex")]["value"] > metrics[("full", "pooled_oof", "harrell_cindex")]["value"]
    deltas = {d["metric"]: d for d in res.deltas}
    assert set(deltas) == {"harrell_cindex_pooled_oof", "uno_cindex_pooled_oof", "harrell_cindex_fold_mean"}
    d = deltas["harrell_cindex_pooled_oof"]
    assert d["delta_eaf_minus_full"] > 0 and d["baseline"] == "full" and d["representation"] == "eaf_keep15"
    assert {m["metric"] for m in res.metrics} >= {"harrell_cindex", "uno_cindex", "ibs"}
    ibs = [m for m in res.metrics if m["metric"] == "ibs" and m["scope"] == "fold" and m["status"] == "ok"]
    assert ibs and all(0 <= m["value"] <= 1 for m in ibs)


def test_evaluate_endpoint_skip_too_few_events():
    n = 100
    rng = np.random.default_rng(0)
    t = rng.uniform(1, 100, n)
    e = np.zeros(n, dtype=int)
    e[:10] = 1
    res = ts.evaluate_endpoint("TCGA-TEST", "PFI", [f"p{i}" for i in range(n)], t, e, {"full": rng.normal(size=(n, 3)), "eaf_keep15": rng.normal(size=(n, 3))})
    assert [s["reason"] for s in res.skipped] == [ts.SKIP_INSUFFICIENT_EVENTS]
    assert "10 events" in res.skipped[0]["detail"] and not res.metrics and not res.deltas


def test_evaluate_endpoint_skip_unusable_folds():
    # 20 events over 10 folds => 2 test events per fold (< 3) => no usable fold
    n = 100
    rng = np.random.default_rng(1)
    t = rng.uniform(1, 100, n)
    e = np.zeros(n, dtype=int)
    e[:20] = 1
    res = ts.evaluate_endpoint("TCGA-TEST", "OS", [f"p{i}" for i in range(n)], t, e, {"full": rng.normal(size=(n, 3))}, n_folds=10, min_events=20)
    assert [s["reason"] for s in res.skipped] == [ts.SKIP_INSUFFICIENT_FOLDS]


def test_evaluate_endpoint_baseline_missing_flags_no_delta():
    X, t, e = _synthetic_survival(n=200, seed=12, signal=1.5)
    res = ts.evaluate_endpoint("TCGA-TEST", "OS", [f"p{i}" for i in range(200)], t, e, {"eaf_keep15": X}, alpha=0.1, n_bootstrap=20)
    assert not res.deltas and any(s["reason"] == ts.SKIP_EMBEDDINGS_MISSING for s in res.skipped)


def test_alpha_selection_uses_only_training_data_and_is_in_grid():
    X, t, e = _synthetic_survival(n=200, seed=13, signal=1.5)
    a, scores = ts.select_alpha_inner_cv(X, t, e, ts.ALPHA_GRID_DEFAULT, seed=0)
    assert a in ts.ALPHA_GRID_DEFAULT and set(scores) <= set(ts.ALPHA_GRID_DEFAULT)


# ---------------------------------------------------------------- CLI dry-run
def _load_script():
    path = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "evaluate_tcga_survival.py"
    spec = importlib.util.spec_from_file_location("evaluate_tcga_survival", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_dry_run_reports_clinical_missing_and_writes_nothing(tmp_path, capsys):
    mod = _load_script()
    cdir = tmp_path / "caches" / "wsi_eaf" / "tcga_v1" / "titan" / "TCGA-BRCA"
    cdir.mkdir(parents=True)
    (cdir / "TCGA-AA-0001-01Z-00-DX1.x.h5").write_bytes(b"")
    rc = mod.main(["--data-root", str(tmp_path), "--cohorts", "TCGA-BRCA", "--dry-run", "--benchmark-config", str(tmp_path / "none.toml")])
    assert rc == 0
    out = capsys.readouterr().out
    assert ts.SKIP_CLINICAL_MISSING in out and "nothing written" in out
    assert not (tmp_path / "results").exists()


def test_cli_dry_run_with_clinical_file_flags_missing_embeddings(tmp_path, capsys):
    mod = _load_script()
    clin = tmp_path / "cdr.csv"
    clin.write_text("bcr_patient_barcode,type,OS,OS.time\n" + "".join(f"TCGA-AA-{i:04d},BRCA,{i % 2},{100 + i}\n" for i in range(50)))
    rc = mod.main(["--data-root", str(tmp_path), "--cohorts", "TCGA-BRCA", "--endpoints", "OS", "PFI", "--clinical-file", str(clin), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out[: out.rindex("]") + 1])
    by_ep = {r["endpoint"]: r for r in payload}
    assert by_ep["PFI"]["reason"] == ts.SKIP_ENDPOINT_COLUMNS_MISSING
    assert by_ep["OS"]["reason"] == ts.SKIP_EMBEDDINGS_MISSING and by_ep["OS"]["n_patients_labeled"] == 50
