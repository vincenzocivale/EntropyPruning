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
    assert ts.harrell_cindex(t, e, r, convention="legacy")[0] == pytest.approx(_brute_harrell(t, e, r))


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


# ==========================================================================
# Frozen `tcga_survival_v1` protocol (paired Full vs EAF keep15)
# ==========================================================================
import csv  # noqa: E402

from src.wsi_pipeline import tcga_survival_protocol as sp  # noqa: E402


def _cfg(**kw):
    return sp.load_survival_config().replace(**kw)


def _write_slide(cohort_dir: Path, sid: str, emb, complete=True):
    d = cohort_dir / f"{sid}.npyd"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "slide_embedding.npy", np.asarray(emb, dtype=np.float32))
    (d / "metadata.json").write_text(json.dumps({"complete": complete, "slide_id": sid}))


def _make_store(root: Path, *, cohorts=("BRCA",), n=110, d=6, seed=0, second_slide_every=5, signal=1.5):
    """Synthetic caches (Full weak signal, EAF strong signal) + TCGA-CDR-style clinical file + provenance."""
    rng = np.random.default_rng(seed)
    cache = root / "caches" / "wsi_eaf" / "tcga_v1"
    rows = []
    for c in cohorts:
        X, t, e = _synthetic_survival(n=n, d=d, seed=seed + len(c), signal=signal)
        for i in range(n):
            pid = f"TCGA-{c[:2]}-{i:04d}"
            slides = [f"{pid}-01Z-00-DX1.aaa"] + ([f"{pid}-01Z-00-DX2.bbb"] if second_slide_every and i % second_slide_every == 0 else [])
            for s in slides:
                noise = rng.normal(size=d)
                _write_slide(cache / "titan" / f"TCGA-{c}", s, np.r_[noise[:-1], 0.2 * X[i, 0] + 2.0 * rng.normal()])
                _write_slide(cache / "src01_keep15" / f"TCGA-{c}", s, np.r_[noise[:-1], X[i, 0]])
            _write_slide(cache / "titan" / f"TCGA-{c}", f"{pid}-11A-00-DX1.nnn", rng.normal(size=d) + 50)   # normal tissue: must be ignored
            rows.append({"bcr_patient_barcode": pid, "type": c, "OS": int(e[i]), "OS.time": round(float(t[i]) + 1, 3),
                         "DSS": "", "DSS.time": "", "PFI": int(e[i]), "PFI.time": round(float(t[i]) + 1, 3)})
    clin = root / "datasets" / "downstream" / "wsi_level" / "tcga_v1_clinical"
    clin.mkdir(parents=True, exist_ok=True)
    path = clin / "tcga_cdr_survival.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (clin / "tcga_cdr_provenance.json").write_text(json.dumps({"sha256": sp.file_sha256(path)}))
    return path


def _fast_args(root, out_root, *extra):
    return ["--data-root", str(root), "--out-root", str(out_root), "--seeds", "42", "43", "--n-bootstrap", "60", "--cohorts", "BRCA",
            "--endpoints", "PFI", "OS", "DSS", *extra]


# ---------------------------------------------------------------- config / eligibility
def test_config_frozen_values_and_fallback_parser_agrees():
    cfg = sp.load_survival_config()
    assert cfg.seeds == (42, 43, 44, 45, 46) and cfg.n_folds == 5 and cfg.n_bootstrap == 2000
    assert (cfg.min_events_excluded, cfg.min_events_primary) == (20, 40)
    assert cfg.endpoints == ("PFI", "OS", "DSS") and cfg.endpoint_tier["PFI"] == "primary"
    text = sp.DEFAULT_CONFIG_PATH.read_text()
    assert sp._mini_toml(text) == sp.load_toml(sp.DEFAULT_CONFIG_PATH)


@pytest.mark.parametrize("n_events,expected", [(0, "excluded"), (19, "excluded"), (20, "secondary_low_power"), (39, "secondary_low_power"),
                                               (40, "primary"), (500, "primary")])
def test_eligibility_boundaries(n_events, expected):
    assert sp.classify_event_eligibility(n_events, _cfg()) == expected


def _rows(spec):
    """spec: list of (pid, type, PFI, PFI.time)"""
    return [{"bcr_patient_barcode": p, "type": ty, "PFI": ev, "PFI.time": tm} for p, ty, ev, tm in spec], ["bcr_patient_barcode", "type", "PFI", "PFI.time"]


def _inv_all(pids, cohort="BRCA"):
    """Inventory where every patient has one slide in both caches."""
    sl = {p: [(cohort, f"{p}-01Z-00-DX1.x")] for p in pids}
    return sp.CohortInventory(cohort, (cohort,), {}, {}, sl, dict(sl), dict(sl))


def test_endpoint_encoding_missing_and_nonpositive_time_and_duplicates():
    spec = [(f"TCGA-AA-{i:04d}", "BRCA", i % 2, 100 + i) for i in range(30)]
    spec += [("TCGA-AA-9001", "BRCA", 1, ""), ("TCGA-AA-9002", "BRCA", 1, 0), ("TCGA-AA-9003", "BRCA", 1, -3), ("TCGA-AA-9004", "BRCA", "", 50),
             ("TCGA-AA-9005", "BRCA", 2, 50),
             ("TCGA-AA-0001", "BRCA", 1, 101),          # identical duplicate of patient 1 (event 1, time 101)
             ("TCGA-AA-0002", "BRCA", 1, 999),          # conflicting duplicate of patient 2 -> both dropped
             ("TCGA-BB-0001", "LUAD", 1, 10)]           # other cohort
    rows, fields = _rows(spec)
    pids = sorted({r["bcr_patient_barcode"] for r in rows})
    d = sp.prepare_endpoint("BRCA", "PFI", _inv_all(pids), rows, fields, _cfg())
    a = d.audit
    dropped = json.loads(a["n_dropped"])
    assert dropped["missing_time"] == 1 and dropped["nonpositive_time"] == 2 and dropped["missing_or_invalid_event"] == 2
    assert dropped["duplicate_identical"] == 1 and dropped["duplicate_conflict"] == 1
    assert "TCGA-AA-0002" not in d.patient_ids and "TCGA-BB-0001" not in d.patient_ids
    assert a["n_valid"] == len(d.patient_ids) == 29 and a["n_patients_cdr"] == 35
    assert set(d.event) <= {0, 1} and (d.time > 0).all()


def test_endpoint_missing_columns_and_only_common_patients():
    rows, fields = _rows([(f"TCGA-AA-{i:04d}", "BRCA", i % 2, 100 + i) for i in range(50)])
    d = sp.prepare_endpoint("BRCA", "DSS", _inv_all([r["bcr_patient_barcode"] for r in rows]), rows, fields, _cfg())
    assert d.eligibility == "excluded" and d.reason.startswith("endpoint_columns_missing")
    pids = [r["bcr_patient_barcode"] for r in rows]
    inv = _inv_all(pids[:30])                      # only 30 patients present in BOTH representations
    d = sp.prepare_endpoint("BRCA", "PFI", inv, rows, fields, _cfg())
    assert d.audit["n_valid"] == 30 and d.audit["n_patients_cdr"] == 50 and d.audit["n_with_both"] == 30


def test_low_event_exclusion_recorded_with_reason():
    n = 200
    spec = [(f"TCGA-AA-{i:04d}", "BRCA", 1 if i < 19 else 0, 100 + i) for i in range(n)]
    rows, fields = _rows(spec)
    d = sp.prepare_endpoint("BRCA", "PFI", _inv_all([s[0] for s in spec]), rows, fields, _cfg())
    assert d.eligibility == "excluded" and "19 < 20" in d.reason and not d.runnable
    spec[19] = (spec[19][0], "BRCA", 1, 119)
    rows, fields = _rows(spec)
    assert sp.prepare_endpoint("BRCA", "PFI", _inv_all([s[0] for s in spec]), rows, fields, _cfg()).eligibility == "secondary_low_power"


# ---------------------------------------------------------------- inventory / aggregation / pairing
def test_inventory_tumour_only_mean_pooling_and_common_slides(tmp_path):
    _make_store(tmp_path, n=12)
    cache = tmp_path / "caches" / "wsi_eaf" / "tcga_v1"
    # a slide only in Full must be excluded from BOTH representations (same slide list)
    _write_slide(cache / "titan" / "TCGA-BRCA", "TCGA-BR-0000-01Z-00-DX3.ccc", np.full(6, 1000.0))
    # an incomplete slide is not counted
    _write_slide(cache / "titan" / "TCGA-BRCA", "TCGA-BR-0001-01Z-00-DX2.zzz", np.zeros(6), complete=False)
    cfg = _cfg()
    inv = sp.build_inventory("BRCA", cache, cfg)
    assert all("-11A-" not in s for v in inv.common.values() for _, s in v)
    assert inv.n_slides_full_only == 1 and inv.n_slides_eaf_only == 0
    assert len(inv.common["TCGA-BR-0000"]) == 2 and len(inv.common["TCGA-BR-0001"]) == 1
    rows, fields = sp.read_clinical(tmp_path / "datasets/downstream/wsi_level/tcga_v1_clinical/tcga_cdr_survival.csv")
    data = sp.prepare_endpoint("BRCA", "PFI", inv, rows, fields, cfg)
    Xf, Xe = sp.build_features(data, inv, _load_script().default_load_embedding)
    i = data.patient_ids.index("TCGA-BR-0000")
    a = np.load(cache / "titan" / "TCGA-BRCA" / "TCGA-BR-0000-01Z-00-DX1.aaa.npyd" / "slide_embedding.npy")
    b = np.load(cache / "titan" / "TCGA-BRCA" / "TCGA-BR-0000-01Z-00-DX2.bbb.npyd" / "slide_embedding.npy")
    np.testing.assert_allclose(Xf[i], (a + b) / 2, rtol=1e-6)
    assert Xf.max() < 100 and Xe.shape == Xf.shape                  # normal tissue and Full-only slide absent
    assert data.audit["n_patients_multi_wsi"] == sum(1 for p in data.patient_ids if len(inv.common[p]) > 1) > 0


def test_pairing_mismatch_raises():
    X = np.zeros((3, 2))
    sp.assert_exact_pairing(["a", "b", "c"], ["a", "b", "c"], X, X)
    with pytest.raises(sp.PairingError):
        sp.assert_exact_pairing(["a", "b", "c"], ["a", "c", "b"])
    with pytest.raises(sp.PairingError):
        sp.assert_exact_pairing(["a", "b", "c"], ["a", "b"])
    with pytest.raises(sp.PairingError):
        sp.assert_exact_pairing(["a", "b", "c"], ["a", "b", "c"], X, np.zeros((2, 2)))


def test_unreadable_embedding_is_hard_error_not_one_sided(tmp_path):
    _make_store(tmp_path, n=8, second_slide_every=0)
    cfg = _cfg()
    inv = sp.build_inventory("BRCA", tmp_path / "caches/wsi_eaf/tcga_v1", cfg)
    rows, fields = sp.read_clinical(tmp_path / "datasets/downstream/wsi_level/tcga_v1_clinical/tcga_cdr_survival.csv")
    data = sp.prepare_endpoint("BRCA", "PFI", inv, rows, fields, cfg)
    with pytest.raises(sp.PairingError):
        sp.build_features(data, inv, lambda d, s: None if "src01" in str(d) else np.zeros(6))


# ---------------------------------------------------------------- leakage / folds / train-only
def test_leakage_detection():
    assert sp.assert_no_overlap(["a", "b"], ["c"], "x") == 0
    with pytest.raises(sp.PatientLeakageError):
        sp.assert_no_overlap(["a", "b"], ["b", "c"], "x")
    good = {"patient_overlap": 0, "full_eaf_same_patients": True, "full_eaf_same_folds": True, "skipped": False,
            "scaler_fit_on_train_only": True, "censoring_fit_on_train_only": True, "alpha_selected_without_test": True}
    assert sp.split_audit_ok([good])
    for key, bad in (("patient_overlap", 1), ("full_eaf_same_folds", False), ("full_eaf_same_patients", False), ("scaler_fit_on_train_only", False),
                     ("alpha_selected_without_test", False), ("censoring_fit_on_train_only", False)):
        assert not sp.split_audit_ok([{**good, key: bad}])
    assert not sp.split_audit_ok([])


def _paired_data(n=150, seed=21, signal=1.5):
    X, t, e = _synthetic_survival(n=n, d=6, seed=seed, signal=signal)
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(n, 5))
    return [f"TCGA-AA-{i:04d}" for i in range(n)], t + 1, e, np.c_[noise, 0.2 * X[:, 0] + 2.0 * rng.normal(size=n)], np.c_[noise, X[:, 0]]


def test_identical_folds_across_representations_and_audit_flags():
    pids, t, e, Xf, Xe = _paired_data()
    out = sp.evaluate_paired_endpoint("T", "PFI", pids, t, e, Xf, Xe, _cfg(), seeds=[1, 2], n_bootstrap=20)
    assert len(out.split_audit) == 2 * 5 and sp.split_audit_ok(out.split_audit)
    assert all(r["full_eaf_same_folds"] and r["full_eaf_same_patients"] and r["patient_overlap"] == 0 for r in out.split_audit)
    by = {}
    for p in out.predictions:
        by.setdefault((p["seed"], p["representation"]), {})[p["patient_id"]] = (p["fold"], p["time"], p["event"])
    for s in (1, 2):
        assert by[(s, "full")] == by[(s, "eaf_keep15")] and len(by[(s, "full")]) == len(pids)


def test_fold_mismatch_between_representations_raises(monkeypatch):
    pids, t, e, Xf, Xe = _paired_data()
    calls = {"n": 0}
    real = ts.make_patient_folds

    def flaky(*a, **k):
        calls["n"] += 1
        return real(*a, **{**k, "seed": k["seed"] + calls["n"] % 2})

    monkeypatch.setattr(ts, "make_patient_folds", flaky)
    with pytest.raises(sp.PairingError):
        sp.evaluate_paired_endpoint("T", "PFI", pids, t, e, Xf, Xe, _cfg(), seeds=[1], n_bootstrap=5)


def test_cox_preprocessing_and_alpha_use_train_only():
    pids, t, e, Xf, _ = _paired_data(n=160)
    tr, te = np.arange(120), np.arange(120, 160)
    cfg = _cfg()
    a = sp.fit_fold(Xf[tr], t[tr], e[tr], Xf[te], cfg, inner_seed=3)
    Xte_alt = Xf[te] * 1000 + 7                          # wildly different test data
    b = sp.fit_fold(Xf[tr], t[tr], e[tr], Xte_alt, cfg, inner_seed=3)
    assert a.alpha == b.alpha and a.scaler_fit_on_train_only and a.alpha_selected_without_test
    # the model is identical: prediction for the same rows is identical
    c = sp.fit_fold(Xf[tr], t[tr], e[tr], Xf[te][:5], cfg, inner_seed=3)
    np.testing.assert_allclose(c.risk, a.risk[:5])
    # and the scaler is the TRAIN one (not the train+test one)
    m = ts.CoxRidge(alpha=a.alpha).fit(Xf[tr], t[tr], e[tr])
    np.testing.assert_allclose(m.mean_, Xf[tr].mean(0))
    assert not np.allclose(m.mean_, Xf.mean(0))


def test_tau_and_ibs_grid_are_train_only():
    rng = np.random.default_rng(0)
    ttr = rng.uniform(10, 500, 200)
    etr = rng.integers(0, 2, 200)
    cfg = _cfg()
    grid, tau_eff, lo, why = sp.ibs_grid_from_train(ttr, etr, cfg)
    km = ts.km_censoring_distribution(ttr, etr.astype(bool))
    assert why == "" and grid[0] == pytest.approx(np.quantile(ttr[etr == 1], 0.10)) and len(grid) == 20
    assert tau_eff == ts.effective_tau(km, float(np.quantile(ttr, 0.75)), cfg.g_floor) and grid[-1] == pytest.approx(tau_eff)
    # the function signature has no test-data input: a test set with later times cannot move the grid
    g2, tau2, _, _ = sp.ibs_grid_from_train(ttr.copy(), etr.copy(), cfg)
    np.testing.assert_array_equal(grid, g2)


def test_pooled_uno_weights_use_train_fold_censoring():
    pids, t, e, Xf, Xe = _paired_data(n=200, seed=22)
    cfg = _cfg()
    out = sp.evaluate_paired_endpoint("T", "PFI", pids, t, e, Xf, Xe, cfg, seeds=[7], n_bootstrap=0)
    folds = ts.make_patient_folds(pids, e, n_folds=5, seed=7)
    k = 2
    tr, te = folds != k, folds == k
    km = ts.km_censoring_distribution(t[tr], e[tr].astype(bool))
    tau_eff = ts.effective_tau(km, float(np.quantile(t[tr], cfg.tau_quantile)), cfg.g_floor)
    w = ts._uno_weights(t[te], e[te].astype(bool), km, tau_eff, cfg.g_floor)
    np.testing.assert_allclose(out.oofs[0].uno_w[te], w)


# ---------------------------------------------------------------- metric plumbing sanity
def test_brier_contributions_reduce_to_brier_scores_and_ibs():
    rng = np.random.default_rng(4)
    ttr, etr = rng.uniform(1, 20, 120), rng.integers(0, 2, 120).astype(bool)
    tte, ete = rng.uniform(1, 20, 40), rng.integers(0, 2, 40).astype(bool)
    grid = np.linspace(3, 10, 7)
    surv = rng.uniform(0, 1, (40, 7))
    terms = sp.brier_contributions(ttr, etr, tte, ete, surv, grid)
    np.testing.assert_allclose(terms.mean(0), ts.brier_scores(ttr, etr, tte, ete, surv, grid))
    ibs = ts.integrated_brier_score(ts.brier_scores(ttr, etr, tte, ete, surv, grid), grid)
    assert sp.integrate_rows(terms, grid).mean() == pytest.approx(ibs)


def test_pooled_point_estimates_match_reference_functions_single_fold():
    rng = np.random.default_rng(5)
    n = 90
    t, e = rng.uniform(1, 50, n), rng.integers(0, 2, n)
    rank = sp.within_fold_rank(rng.normal(size=n))
    oof = sp.SeedOOF(0, np.ones(n, bool), {"full": rank, "eaf": rank[::-1].copy()}, np.zeros(n), np.ones(n, bool),
                     {"full": np.full(n, 0.2), "eaf": np.full(n, 0.1)})
    km = ts.km_censoring_distribution(t, e.astype(bool))
    tau_eff = ts.effective_tau(km, float(np.quantile(t, 0.75)))
    oof.uno_w = ts._uno_weights(t, e.astype(bool), km, tau_eff)
    pb = sp.pooled_paired_bootstrap(t, e, [oof], np.ones((1, n)))
    assert pb.point["harrell_c"]["full"][0] == pytest.approx(ts.harrell_cindex(t, e, rank)[0])
    assert pb.point["uno_c"]["full"][0] == pytest.approx(ts.uno_cindex(t, e, t, e, rank, float(np.quantile(t, 0.75)))[0])
    assert pb.point["ibs"]["eaf"][0] == pytest.approx(0.1)
    # replicate 0 (multiplicities = ones) reproduces the point estimate
    assert pb.boot["harrell_c"]["full"][0, 0] == pytest.approx(pb.point["harrell_c"]["full"][0])


# ---------------------------------------------------------------- skipped folds
def test_fold_skip_reasons_are_machine_readable_and_protocol_unchanged():
    cfg = _cfg()
    t = np.linspace(1, 100, 100)
    e_few = np.zeros(100, int)
    e_few[:9] = 1
    assert sp.fold_status(t, e_few, np.ones(5), cfg)[0] == "train_events_below_min"
    e_ok = np.zeros(100, int)
    e_ok[::5] = 1
    assert sp.fold_status(t, e_ok, np.array([1, 1]), cfg)[0] == "test_events_below_min"
    assert sp.fold_status(t, e_ok, np.ones(3), cfg)[0] == ""
    # all train subjects censored at the first times -> degenerate censoring distribution
    t2 = np.r_[np.arange(1.0, 40), np.full(11, 1000.0)]
    e2 = np.r_[np.zeros(39, int), np.ones(11, int)]
    code, _ = sp.fold_status(t2, e2, np.ones(3), cfg)
    assert code == "degenerate_censoring_train"


def test_endpoint_with_unusable_seed_is_skipped_and_reported():
    pids, t, e, Xf, Xe = _paired_data(n=100, seed=23)
    e = np.zeros(100, int)
    e[:22] = 1                                   # 22 events / 5 folds -> ~4-5 test events; require 5 test events => most folds skipped
    cfg = _cfg(min_test_events=6)
    out = sp.evaluate_paired_endpoint("T", "PFI", pids, t, e, Xf, Xe, cfg, seeds=[1], n_bootstrap=10)
    assert out.bootstrap is None and 1 in out.seeds_skipped and out.seeds_skipped[1].startswith("seed_insufficient_usable_folds")
    assert all(r["skipped"] and r["skip_reason"] for r in out.split_audit) and not out.predictions


# ---------------------------------------------------------------- bootstrap
def _oof_from(t, e, risk_full, risk_eaf, seed=0):
    n = len(t)
    rf, re_ = sp.within_fold_rank(risk_full), sp.within_fold_rank(risk_eaf)
    km = ts.km_censoring_distribution(t, e.astype(bool))
    w = ts._uno_weights(t, e.astype(bool), km, ts.effective_tau(km, float(np.quantile(t, 0.75))))
    return sp.SeedOOF(seed, np.ones(n, bool), {"full": rf, "eaf": re_}, w, np.ones(n, bool), {"full": np.full(n, 0.2), "eaf": np.full(n, 0.2)})


def test_shared_draw_identical_across_representations_and_seeds_and_matches_brute_force():
    X, t, e = _synthetic_survival(n=80, seed=31, signal=1.5)
    rng = np.random.default_rng(31)
    r_f, r_e = rng.normal(size=80), X[:, 0]
    oofs = [_oof_from(t, e, r_f, r_e, seed=s) for s in (1, 2, 3)]      # identical seeds: any difference would betray different draws
    M = sp.draw_patient_weights(80, 15, np.random.default_rng(0))
    pb = sp.pooled_paired_bootstrap(t, e, oofs, M)
    for rep in ("full", "eaf"):
        np.testing.assert_array_equal(pb.boot["harrell_c"][rep][0], pb.boot["harrell_c"][rep][1])
        np.testing.assert_array_equal(pb.boot["uno_c"][rep][1], pb.boot["uno_c"][rep][2])
    # brute-force: literally resample patient indices (multiplicity row b) for BOTH representations
    b = 4
    idx = np.repeat(np.arange(80), M[b].astype(int))
    for rep, r in (("full", oofs[0].rank["full"]), ("eaf", oofs[0].rank["eaf"])):
        assert pb.boot["harrell_c"][rep][0, b] == pytest.approx(ts.harrell_cindex(t[idx], e[idx], r[idx])[0])
        # Uno with FIXED per-patient weights (censoring model not re-estimated)
        w = oofs[0].uno_w[idx]
        W = w[:, None] * (t[idx][:, None] < t[idx][None, :])
        conc = (r[idx][:, None] > r[idx][None, :]) + 0.5 * (r[idx][:, None] == r[idx][None, :])
        assert pb.boot["uno_c"][rep][0, b] == pytest.approx((W * conc).sum() / W.sum())


def test_bootstrap_ci_covers_known_synthetic_delta_and_null_is_zero():
    X, t, e = _synthetic_survival(n=250, seed=32, signal=1.5)
    rng = np.random.default_rng(32)
    good, bad = X[:, 0], rng.normal(size=250)
    oof = _oof_from(t, e, bad, good)
    M = sp.draw_patient_weights(250, 300, np.random.default_rng(1))
    pb = sp.pooled_paired_bootstrap(t, e, [oof], M)
    s = sp.summarise_delta(pb, "uno_c")
    assert s["delta_mean"] > 0.1 and s["ci_low"] < s["delta_mean"] < s["ci_high"] and s["ci_low"] > 0
    assert s["n_bootstrap_valid"] == 300 and s["n_bootstrap_invalid"] == 0
    null = sp.summarise_delta(sp.pooled_paired_bootstrap(t, e, [_oof_from(t, e, good, good)], M), "harrell_c")
    assert null["delta_mean"] == 0 and null["ci_low"] == 0 == null["ci_high"]


def test_bootstrap_records_invalid_replicates_with_reasons():
    t = np.arange(1.0, 41.0)
    e = np.zeros(40, int)
    e[:3] = 1
    rng = np.random.default_rng(0)
    oof = _oof_from(t, e, rng.normal(size=40), rng.normal(size=40))
    M = np.ones((3, 40))
    M[0, :3] = 0                                # replicate 0: no events at all
    M[1, 3:] = 0                                # replicate 1: only events -> no comparable pairs beyond ... (ties/none later)
    M[1, 2] = 0
    pb = sp.pooled_paired_bootstrap(t, e, [oof], M)
    s = sp.summarise_delta(pb, "harrell_c")
    reasons = json.loads(s["invalid_reasons"])
    assert s["n_bootstrap_invalid"] >= 1 and reasons.get("zero_events_in_resample", 0) >= 1
    assert s["n_bootstrap_valid"] + s["n_bootstrap_invalid"] == 3
    # IBS not computable when no patient contributes
    oof2 = _oof_from(t, e, rng.normal(size=40), rng.normal(size=40))
    oof2.ibs_covered[:] = False
    pb2 = sp.pooled_paired_bootstrap(t, e, [oof2], np.ones((2, 40)))
    s2 = sp.summarise_delta(pb2, "ibs")
    assert s2["n_bootstrap_invalid"] == 2 and "ibs_not_computable" in s2["invalid_reasons"]


def test_seeds_are_averaged_per_replicate_not_independent():
    X, t, e = _synthetic_survival(n=120, seed=33, signal=1.0)
    rng = np.random.default_rng(33)
    oofs = [_oof_from(t, e, rng.normal(size=120), X[:, 0] + rng.normal(size=120), seed=s) for s in (1, 2)]
    M = sp.draw_patient_weights(120, 30, np.random.default_rng(2))
    pb = sp.pooled_paired_bootstrap(t, e, oofs, M)
    s = sp.summarise_delta(pb, "harrell_c")
    d_seed = pb.boot["harrell_c"]["eaf"] - pb.boot["harrell_c"]["full"]
    np.testing.assert_allclose(np.sort(s["replicate_deltas"]), np.sort(d_seed.mean(0)))
    assert len(s["replicate_deltas"]) == 30                                  # one value per replicate, not per (seed, replicate)


def test_ibs_delta_direction_semantics():
    assert sp.METRIC_DIRECTION == {"uno_c": "higher_is_better", "harrell_c": "higher_is_better", "ibs": "lower_is_better"}
    assert sp.delta_favours_eaf("ibs", -0.01) and not sp.delta_favours_eaf("ibs", 0.01)
    assert sp.delta_favours_eaf("uno_c", 0.01) and not sp.delta_favours_eaf("uno_c", -0.01)
    assert not sp.delta_favours_eaf("uno_c", 0.0) and not sp.delta_favours_eaf("ibs", float("nan"))
    pids, t, e, Xf, Xe = _paired_data(n=140, seed=24, signal=2.0)
    out = sp.evaluate_paired_endpoint("T", "PFI", pids, t, e, Xf, Xe, _cfg(), seeds=[1], n_bootstrap=20)
    data = sp.EndpointData("T", "PFI", "primary", pids, t, e, {}, {"n_valid": 140, "n_events": int(e.sum()), "event_rate": e.mean()}, "primary", "")
    _, dr = sp.outcome_rows(data, out, _cfg())
    by = {r["metric"]: r for r in dr}
    assert by["uno_c"]["metric_tier"] == "primary" and by["ibs"]["delta_direction"] == "lower_is_better"
    for m, r in by.items():
        assert r["delta_favours_eaf"] == ((r["delta_mean"] < 0) if m == "ibs" else (r["delta_mean"] > 0))


# ---------------------------------------------------------------- provenance / flags
def test_clinical_provenance_and_validation_flags(tmp_path):
    clin = tmp_path / "tcga_cdr_survival.csv"
    clin.write_text("a\n1\n")
    ok, info = sp.check_clinical_provenance(clin, "tcga_cdr_provenance.json")
    assert not ok and "missing" in info["reason"]
    (tmp_path / "tcga_cdr_provenance.json").write_text(json.dumps({"sha256": "0" * 64}))
    assert not sp.check_clinical_provenance(clin, "tcga_cdr_provenance.json")[0]
    (tmp_path / "tcga_cdr_provenance.json").write_text(json.dumps({"sha256": sp.file_sha256(clin)}))
    assert sp.check_clinical_provenance(clin, "tcga_cdr_provenance.json")[0]
    assert sp.read_metrics_validation(None)[0] is False
    assert sp.read_metrics_validation(tmp_path / "nope.json")[0] is False
    rep = tmp_path / "v.json"
    rep.write_text(json.dumps({"all_within_tolerance": "yes"}))
    assert sp.read_metrics_validation(rep)[0] is False                      # only a literal true counts
    rep.write_text(json.dumps({"all_within_tolerance": False}))
    assert sp.read_metrics_validation(rep)[0] is False
    rep.write_text(json.dumps({"all_within_tolerance": True}))
    assert sp.read_metrics_validation(rep)[0] is True


def test_sksurv_backend_agrees_with_numpy_when_installed():
    pytest.importorskip("sksurv")
    be = sp.resolve_backend("auto")
    assert be.name == "sksurv" and be.label.startswith("sksurv ")
    X, t, e = _synthetic_survival(n=200, seed=41)
    tr, te = slice(0, 140), slice(140, 200)
    h, u = be.per_fold(t[tr], e[tr], t[te], e[te], X[te, 0], float(np.quantile(t[tr], 0.75)), ts.G_FLOOR)
    h_np, _ = ts.harrell_cindex(t[te], e[te], X[te, 0])
    assert h == pytest.approx(h_np) and be.max_abs_diff < 1e-6 and not be.fallbacks


def test_numpy_backend_label():
    assert sp.resolve_backend("numpy").label == "numpy"


# ---------------------------------------------------------------- CLI: dry-run, full run, markers
def _load_script():
    path = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "evaluate_tcga_survival.py"
    spec = importlib.util.spec_from_file_location("evaluate_tcga_survival", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_dry_run_prints_eligibility_and_writes_nothing(tmp_path, capsys):
    _make_store(tmp_path, cohorts=("BRCA", "COAD", "READ"))
    mod = _load_script()
    out_root = tmp_path / "out"
    rc = mod.main(["--data-root", str(tmp_path), "--out-root", str(out_root), "--dry-run", "--cohorts", "BRCA", "CRC", "--endpoints", "PFI", "DSS"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "Nothing written" in text
    lines = {(ln.split("\t")[0], ln.split("\t")[1]): ln.split("\t") for ln in text.splitlines() if ln.startswith(("BRCA\t", "CRC(COAD+READ)\t"))}
    assert lines[("BRCA", "PFI")][11] in ("primary", "secondary_low_power")
    assert lines[("BRCA", "DSS")][11] == "excluded"                        # DSS empty in the synthetic table
    assert lines[("CRC(COAD+READ)", "PFI")][6] == "220"                     # COAD + READ pooled only in the labelled CRC analysis
    assert not out_root.exists() and not (tmp_path / "results").exists()


def test_cli_missing_clinical_file_exits(tmp_path):
    mod = _load_script()
    with pytest.raises(SystemExit):
        mod.main(["--data-root", str(tmp_path), "--dry-run"])


def test_cli_full_run_outputs_schema_flags_and_complete_marker_last(tmp_path):
    _make_store(tmp_path, cohorts=("BRCA",))
    mod = _load_script()
    out_root = tmp_path / "out"
    assert mod.main(_fast_args(tmp_path, out_root)) == 0
    run = next(out_root.iterdir())
    assert run.name.endswith("__full_vs_eaf_keep15")
    for name in ("survival_audit.csv", "task_results.csv", "paired_deltas.csv", "exclusions.csv", "split_audit.csv", "predictions.csv",
                 "run_provenance.json", "RUN_COMPLETE.json", "metrics_per_fold.csv"):
        assert (run / name).is_file(), name
    marker = json.loads((run / "RUN_COMPLETE.json").read_text())
    assert marker["status"] == "complete" and marker["audit_ok"] is True and marker["patient_pairing_ok"] is True
    assert marker["clinical_provenance_ok"] is True and marker["survival_metrics_validated"] is False       # never assumed
    assert marker["seeds"] == [42, 43] and marker["representation"] == "eaf_keep15" and marker["n_cohort_endpoints_run"] == 2
    assert marker["n_excluded"] == 1 and marker["metrics_backend"] in ("numpy",) or marker["metrics_backend"].startswith("sksurv")
    # RUN_COMPLETE is the last file written
    mt = {p.name: p.stat().st_mtime_ns for p in run.iterdir()}
    assert mt["RUN_COMPLETE.json"] >= max(mt.values())
    rd = lambda n: list(csv.DictReader(open(run / n)))  # noqa: E731
    d = rd("paired_deltas.csv")
    assert set(d[0]) >= {"cohort", "endpoint", "eligibility", "metric", "metric_tier", "mean_full", "mean_eaf", "delta_mean", "delta_direction",
                         "delta_favours_eaf", "ci_low", "ci_high", "n_seeds", "n_patients", "n_events", "n_bootstrap_valid", "n_bootstrap_invalid", "invalid_reasons"}
    assert {(r["endpoint"], r["metric"]) for r in d} == {(ep, m) for ep in ("PFI", "OS") for m in ("uno_c", "harrell_c", "ibs")}
    uno = next(r for r in d if r["metric"] == "uno_c" and r["endpoint"] == "PFI")
    assert float(uno["delta_mean"]) > 0 and float(uno["ci_low"]) < float(uno["delta_mean"]) < float(uno["ci_high"]) and uno["n_seeds"] == "2"
    assert next(r for r in d if r["metric"] == "ibs")["delta_direction"] == "lower_is_better"
    tr = rd("task_results.csv")
    assert set(tr[0]) >= {"cohort", "endpoint", "eligibility", "representation", "metric", "mean_over_seeds", "sd_across_seeds", "n_seeds", "n_patients",
                          "n_events", "event_rate", "n_folds_used", "n_folds_skipped"}
    assert {r["representation"] for r in tr} == {"full", "eaf_keep15"}
    sa = rd("split_audit.csv")
    assert all(r["patient_overlap"] == "0" and r["full_eaf_same_folds"] == "True" for r in sa) and len(sa) == 2 * 5 * 2
    assert {r["endpoint"] for r in rd("exclusions.csv")} == {"DSS"}  # DSS empty -> no valid patients
    audit = rd("survival_audit.csv")
    pfi = next(r for r in audit if r["endpoint"] == "PFI")
    assert int(pfi["n_valid"]) == int(pfi["n_with_both"]) == 110 and int(pfi["n_patients_multi_wsi"]) == 22
    pred = rd("predictions.csv")
    assert set(pred[0]) >= {"cohort", "endpoint", "seed", "fold", "patient_id", "representation", "risk", "time", "event"}
    prov = json.loads((run / "run_provenance.json").read_text())
    assert prov["seeds"] == [42, 43] and len(prov["config_sha256"]) == 64 and prov["clinical_sha256"] and prov["clinical_provenance_ok"] is True
    assert set(prov["cache_roots"]) == {"full", "eaf_keep15"} and prov["metrics_backend"]["pooled_and_bootstrap"].startswith("numpy")
    assert "git_sha" in prov


def test_cli_validated_report_true_sets_flag(tmp_path):
    _make_store(tmp_path, n=90)
    mod = _load_script()
    rep = tmp_path / "metric_validation.json"
    rep.write_text(json.dumps({"all_within_tolerance": True}))
    out_root = tmp_path / "out"
    args = ["--data-root", str(tmp_path), "--out-root", str(out_root), "--seeds", "42", "--n-bootstrap", "20", "--cohorts", "BRCA", "--endpoints", "PFI",
            "--metrics-validated-report", str(rep)]
    assert mod.main(args) == 0
    marker = json.loads((next(out_root.iterdir()) / "RUN_COMPLETE.json").read_text())
    assert marker["survival_metrics_validated"] is True


def test_cli_bad_provenance_hash_flags_false(tmp_path):
    path = _make_store(tmp_path, n=90)
    (path.parent / "tcga_cdr_provenance.json").write_text(json.dumps({"sha256": "f" * 64}))
    mod = _load_script()
    out_root = tmp_path / "out"
    assert mod.main(["--data-root", str(tmp_path), "--out-root", str(out_root), "--seeds", "42", "--n-bootstrap", "20", "--cohorts", "BRCA",
                     "--endpoints", "PFI"]) == 0
    assert json.loads((next(out_root.iterdir()) / "RUN_COMPLETE.json").read_text())["clinical_provenance_ok"] is False


def test_cli_failure_writes_run_aborted_and_no_complete(tmp_path):
    _make_store(tmp_path, n=90)
    mod = _load_script()
    out_root = tmp_path / "out"
    args = mod.build_parser().parse_args(["--data-root", str(tmp_path), "--out-root", str(out_root), "--seeds", "42", "--n-bootstrap", "10",
                                          "--cohorts", "BRCA", "--endpoints", "PFI"])

    def boom(d, s):
        raise RuntimeError("disk on fire")

    with pytest.raises(RuntimeError):
        mod.evaluate(args, load_embedding=boom)
    run = next(out_root.iterdir())
    assert (run / "RUN_ABORTED.json").is_file() and not (run / "RUN_COMPLETE.json").exists()
    assert "disk on fire" in json.loads((run / "RUN_ABORTED.json").read_text())["reason"]


def test_cli_pairing_failure_aborts(tmp_path):
    _make_store(tmp_path, n=90)
    mod = _load_script()
    out_root = tmp_path / "out"
    args = mod.build_parser().parse_args(["--data-root", str(tmp_path), "--out-root", str(out_root), "--seeds", "42", "--n-bootstrap", "10",
                                          "--cohorts", "BRCA", "--endpoints", "PFI"])
    with pytest.raises(sp.PairingError):
        mod.evaluate(args, load_embedding=lambda d, s: None if "src01" in str(d) else np.zeros(6))
    run = next(out_root.iterdir())
    assert (run / "RUN_ABORTED.json").is_file() and not (run / "RUN_COMPLETE.json").exists()


def test_cli_run_dir_never_overwritten(tmp_path, monkeypatch):
    _make_store(tmp_path, n=90)
    mod = _load_script()
    out_root = tmp_path / "out"
    args = ["--data-root", str(tmp_path), "--out-root", str(out_root), "--seeds", "42", "--n-bootstrap", "10", "--cohorts", "BRCA", "--endpoints", "PFI"]
    assert mod.main(args) == 0
    (existing,) = list(out_root.iterdir())

    class _Fixed:
        @staticmethod
        def now(tz=None):
            from datetime import datetime as _dt
            return _dt.strptime(existing.name.split("__")[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=tz)

    monkeypatch.setattr(mod, "datetime", _Fixed)
    with pytest.raises(FileExistsError):
        mod.main(args)
    assert (existing / "RUN_COMPLETE.json").is_file()


# ==========================================================================
# Metric convention: sksurv (default) vs legacy
# ==========================================================================
def test_default_convention_is_sksurv_and_invalid_rejected():
    assert ts.DEFAULT_CONVENTION == "sksurv" and ts.CONVENTIONS == ("sksurv", "legacy")
    assert ts.DOCUMENTED_DEVIATIONS and "tau" in ts.DOCUMENTED_DEVIATIONS[0]
    with pytest.raises(ValueError):
        ts.harrell_cindex([1, 2], [1, 0], [1.0, 0.0], convention="nope")


def test_c1_tied_event_censored_pair_reproducer():
    t, e, r = [1, 1, 2], [1, 0, 1], [2, 1, 0]
    # sksurv: (0,1) tied-time event/censored pair is comparable; (0,2), (1,-) ... comparable pairs: (0,1), (0,2)
    c, n = ts.harrell_cindex(t, e, r)
    assert n == 2.0 and c == 1.0 and (c, n) == ts.harrell_cindex(t, e, r, convention="sksurv")
    # legacy: only (0,2) and (2,-)... tied pair dropped
    c_l, n_l = ts.harrell_cindex(t, e, r, convention="legacy")
    assert n_l == 1.0 and c_l == 1.0
    # make the tied pair discordant to see the difference in the value
    c2, n2 = ts.harrell_cindex(t, e, [1, 2, 0])
    c2l, n2l = ts.harrell_cindex(t, e, [1, 2, 0], convention="legacy")
    assert (n2, n2l) == (2.0, 1.0) and c2 == pytest.approx(0.5) and c2l == 1.0


def test_c2_censoring_km_risk_set_reproducer():
    t, e = [1, 1, 2, 3], [1, 0, 0, 1]
    times, G = ts.km_censoring_distribution(t, e)                       # sksurv: risk set n(t) - d(t)
    assert list(times) == [1, 2, 3] and G == pytest.approx([2 / 3, 1 / 3, 1 / 3])
    assert G == pytest.approx(ts.km_censoring_distribution(t, e, "sksurv")[1])
    _, G_l = ts.km_censoring_distribution(t, e, convention="legacy")    # legacy: n(t)
    assert G_l == pytest.approx([0.75, 0.375, 0.375])


def test_c5_risk_tolerance_only_in_sksurv_convention():
    t, e = [1.0, 2.0], [1, 1]
    r = [1.0 + 5e-9, 1.0]
    assert ts.harrell_cindex(t, e, r)[0] == 0.5                          # within 1e-8: tied
    assert ts.harrell_cindex(t, e, r, convention="legacy")[0] == 1.0     # exact equality only
    assert ts.harrell_cindex(t, e, [1.0 + 1e-6, 1.0])[0] == 1.0


def test_legacy_uno_and_brier_reproduce_old_km_and_pairs():
    t, e, r = np.array([1.0, 1.0, 2.0, 3.0]), np.array([1, 0, 0, 1]), np.array([4.0, 1.0, 2.0, 3.0])
    c_sk, d_sk, _ = ts.uno_cindex(t, e, t, e, r, tau=10.0, g_floor=0.0)
    c_lg, d_lg, _ = ts.uno_cindex(t, e, t, e, r, tau=10.0, g_floor=0.0, convention="legacy")
    G_sk, G_lg = [1.0, 2 / 3, 1 / 3], [1.0, 0.75, 0.375]
    # anchor 0 (t=1, G(1)=2/3 vs .75): later = {1 (tied, censored), 2, 3} vs {2, 3}; anchor 3 (t=3) has no later subject
    assert d_sk == pytest.approx(3 / (2 / 3) ** 2) and d_lg == pytest.approx(2 / 0.75 ** 2)
    assert c_sk == 1.0 and c_lg == 1.0
    S = np.full((4, 1), 0.5)
    b_sk = ts.brier_scores(t, e, t, e, S, np.array([1.5]))
    b_lg = ts.brier_scores(t, e, t, e, S, np.array([1.5]), convention="legacy")
    assert b_sk[0] != pytest.approx(b_lg[0])


def test_paper_path_functions_use_sksurv_convention_by_default():
    """protocol bootstrap engine == sksurv-convention brute force on data with heavy ties."""
    rng = np.random.default_rng(3)
    n = 60
    t = rng.integers(1, 8, n).astype(float)
    e = rng.integers(0, 2, n)
    rank = sp.within_fold_rank(rng.integers(0, 5, n).astype(float))
    km = ts.km_censoring_distribution(t, e.astype(bool))
    w = ts._uno_weights(t, e.astype(bool), km, ts.effective_tau(km, float(np.quantile(t, 0.75)), 0.0), 0.0)
    oof = sp.SeedOOF(0, np.ones(n, bool), {"full": rank, "eaf": rank}, w, np.ones(n, bool), {"full": np.zeros(n), "eaf": np.zeros(n)})
    pb = sp.pooled_paired_bootstrap(t, e, [oof], np.ones((1, n)))
    assert pb.point["harrell_c"]["full"][0] == pytest.approx(ts.harrell_cindex(t, e, rank)[0], abs=1e-12)
    assert pb.point["harrell_c"]["full"][0] != pytest.approx(ts.harrell_cindex(t, e, rank, convention="legacy")[0], abs=1e-6)
    num = den = 0.0
    for i in np.flatnonzero(e):
        later = (t > t[i]) | ((t == t[i]) & (e == 0))
        num += w[i] * ((rank[later] < rank[i]).sum() + 0.5 * (rank[later] == rank[i]).sum())
        den += w[i] * later.sum()
    assert pb.point["uno_c"]["full"][0] == pytest.approx(num / den, abs=1e-12)


def _fixture_cases():
    path = Path(__file__).resolve().parents[1] / "fixtures" / "survival_reference" / "concordance_brier.json"
    if not path.exists():
        pytest.skip("reference fixtures missing")
    return json.loads(path.read_text())["cases"]


def test_default_convention_matches_stored_sksurv_exactly_including_tied_cases():
    for c in _fixture_cases():
        d = {k: np.asarray(v) for k, v in c["inputs"].items()}
        sk = c["sksurv"]
        assert ts.harrell_cindex(d["time"], d["event"], d["risk"])[0] == pytest.approx(sk["harrell"]["cindex"], abs=1e-9), c["name"]
        for tname, ref in sk["uno"].items():
            if "error" in ref:
                continue
            tau = float("inf") if ref["tau_requested"] is None else ref["tau_requested"]
            got, _, tau_eff = ts.uno_cindex(d["train_time"], d["train_event"], d["time"], d["event"], d["risk"], tau, g_floor=0.0)
            assert got == pytest.approx(ref["cindex"], abs=1e-9), (c["name"], tname)
        tmax = d["train_time"].max()
        tq = np.minimum(d["time"], tmax)
        np.testing.assert_allclose(ts.eval_censoring_G(ts.km_censoring_distribution(d["train_time"], d["train_event"]), tq),
                                   sk["G_at_test_time_clipped"], atol=1e-9, rtol=0)
        if "brier" in sk:
            b = sk["brier"]
            idx = np.asarray(b["test_index"], dtype=int)
            grid, S = np.asarray(b["grid"]), np.asarray(b["surv"])
            bs = ts.brier_scores(d["train_time"], d["train_event"], d["time"][idx], d["event"][idx], S, grid, g_floor=0.0)
            np.testing.assert_allclose(bs, b["brier"], atol=1e-9, rtol=0)
            assert ts.integrated_brier_score(bs, grid) == pytest.approx(b["ibs"], abs=1e-9), c["name"]


def test_run_provenance_and_marker_report_convention_and_deviations(tmp_path):
    _make_store(tmp_path, n=90)
    mod = _load_script()
    out_root = tmp_path / "out"
    assert mod.main(["--data-root", str(tmp_path), "--out-root", str(out_root), "--seeds", "42", "--n-bootstrap", "10", "--cohorts", "BRCA",
                     "--endpoints", "PFI"]) == 0
    run = next(out_root.iterdir())
    for name in ("run_provenance.json", "RUN_COMPLETE.json"):
        d = json.loads((run / name).read_text())
        assert d["metrics_convention"] == "sksurv" and d["documented_deviations"] == list(ts.DOCUMENTED_DEVIATIONS)
        assert any("tau" in x for x in d["documented_deviations"])
