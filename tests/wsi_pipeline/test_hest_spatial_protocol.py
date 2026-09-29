"""Synthetic tests for src.wsi_pipeline.hest_spatial_protocol (tmp_path only, never the real store)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.wsi_pipeline import hest_spatial_protocol as hp
from src.wsi_pipeline import spatial_metrics as sm

REPO = Path(__file__).resolve().parents[2]
REAL_CONFIG = REPO / "configs" / "evaluation" / "hest_spatial_v1.toml"
PROGRAMS = ["immune_activation", "stromal_ecm"]
N_GENES_PER_PROGRAM = 8


# ------------------------------------------------------------------ synthetic dataset
def make_dataset(root: Path, *, seed: int = 0, break_eaf_ids: bool = False) -> Path:
    """128-section-like miniature: 12 'breast' patients (8/2/2) + 10 'kidney' patients (6/2/2)."""
    rng = np.random.default_rng(seed)
    d = root / "dataset"
    d.mkdir(parents=True, exist_ok=True)
    layout = [("hest_breast_idc", "B", ["train"] * 8 + ["validation"] * 2 + ["test"] * 2),
              ("hest_kidney_rcc_visium", "K", ["train"] * 6 + ["validation"] * 2 + ["test"] * 2)]
    rows, latent = [], []
    p2s = {}
    for cohort, tag, splits in layout:
        for i, split in enumerate(splits):
            pid = f"{cohort}:{tag}{i:02d}"
            p2s[pid] = split
            for s in range(2 if i % 3 == 0 else 1):
                slide = f"{tag}{i:02d}s{s}"
                gx, gy = np.meshgrid(np.arange(6), np.arange(6))
                for x, y in zip(gx.ravel(), gy.ravel()):
                    rows.append(dict(spot_id=f"{slide}:{x}x{y}", slide_id=slide, patient_id=pid, cohort=cohort,
                                     split=split, x=int(x) * 100 + 7, y=int(y) * 100 + 3, niche="",
                                     patch_store="", patch_index=0))
                    latent.append([np.sin(x / 2.0 + i) + 0.3 * rng.normal(), np.cos(y / 2.0 - i) + 0.3 * rng.normal()])
    spots = pd.DataFrame(rows)
    spots.to_csv(d / "spots.csv", index=False)
    (d / "split.json").write_text(json.dumps({"seed": 42, "patient_to_split": p2s}))
    n = len(spots)
    lat = np.array(latent)
    genes = [f"ENSG{k:011d}" for k in range(1, 41)]
    lam = np.full((n, 40), 2.0)
    lam[:, :N_GENES_PER_PROGRAM] = np.exp(1.0 + 0.8 * lat[:, [0]])
    lam[:, N_GENES_PER_PROGRAM:2 * N_GENES_PER_PROGRAM] = np.exp(1.0 + 0.8 * lat[:, [1]])
    counts = rng.poisson(lam).astype(np.float32)
    np.savez_compressed(d / "expression.npz", expression=counts, genes=np.array(genes), spot_id=spots.spot_id.to_numpy().astype(str))
    (d / "programs.gmt").write_text(
        "# synthetic\n"
        + "immune_activation\tsrc\t" + "\t".join(genes[:N_GENES_PER_PROGRAM]) + "\n"
        + "stromal_ecm\tsrc\t" + "\t".join(genes[N_GENES_PER_PROGRAM:2 * N_GENES_PER_PROGRAM]) + "\n")
    emb_ids = spots.spot_id.to_numpy().astype(str)
    W = rng.normal(size=(2, 16))
    full = (lat @ W + 0.5 * rng.normal(size=(n, 16))).astype(np.float32)
    eaf = (lat @ W + 0.7 * rng.normal(size=(n, 16))).astype(np.float32)
    order = rng.permutation(n)                                   # exercise id-based alignment
    np.savez(d / "full.npz", spot_id=emb_ids[order], embeddings=full[order])
    eaf_ids = emb_ids.copy()
    if break_eaf_ids:
        eaf_ids = eaf_ids[:-3]
        eaf = eaf[:-3]
    np.savez(d / "eaf.npz", spot_id=eaf_ids, embeddings=eaf)
    (d / "eaf_prov.json").write_text(json.dumps({"checkpoint": str(d / "nonexistent.pt"), "checkpoint_sha256": "x"}))
    text = REAL_CONFIG.read_text()
    for key, fn in dict(spots="spots.csv", expression="expression.npz", split="split.json", gmt="programs.gmt",
                        full_embeddings="full.npz", eaf_embeddings="eaf.npz", eaf_export_provenance="eaf_prov.json").items():
        text = re.sub(rf'^{key} = ".*"$', f'{key} = "{d / fn}"', text, flags=re.M)
    text = text.replace("n_bootstrap = 2000", "n_bootstrap = 60")
    cfg_path = root / "hest_spatial_test.toml"
    cfg_path.write_text(text)
    return cfg_path


@pytest.fixture()
def cfg_path(tmp_path):
    return make_dataset(tmp_path)


@pytest.fixture()
def data(cfg_path):
    cfg = hp.load_config(cfg_path)
    return cfg, hp.load_inputs(cfg, log=lambda m: None)


def cohort_arrays(cfg, data, key):
    sub = hp.cohort_view(data.spots, cfg["cohorts"][key]["spots_cohort"], data.patient_to_split)
    rows = sub["_row"].to_numpy()
    return sub, {"full": data.Xfull[rows], "eaf": data.Xeaf[rows]}, data.expr[rows]


# ------------------------------------------------------------------ splits and guards
def test_patient_disjoint_hard_error():
    hp.assert_patient_disjoint(["a", "b"], ["c"])
    with pytest.raises(hp.ProtocolError, match="patient overlap"):
        hp.assert_patient_disjoint(["a", "b"], ["b", "c"])


def test_run_split_raises_on_patient_overlap(data):
    cfg, d = data
    sub, X, expr = cohort_arrays(cfg, d, "breast")
    pats = sub.patient_id.to_numpy()
    train = (sub.split == "train").to_numpy()
    overlap_eval = np.isin(pats, [pats[train][0]])         # a TRAIN patient used as eval
    with pytest.raises(hp.ProtocolError, match="patient overlap"):
        hp.run_split(X, expr, d.genes, d.signatures, PROGRAMS, pats, train, {"test": overlap_eval})


def test_random_spot_split_guard(data):
    cfg, d = data
    bad = d.spots.copy()
    idx = bad.index[bad.cohort == "hest_breast_idc"][:5]
    bad.loc[idx[0], "split"] = "test"                        # one spot of a train patient leaks to test
    with pytest.raises(hp.ProtocolError, match="random spot-level split"):
        hp.assert_no_random_spot_split(bad[bad.cohort == "hest_breast_idc"])
    with pytest.raises(hp.ProtocolError, match="random spot-level split"):
        hp.cohort_view(bad, "hest_breast_idc", d.patient_to_split)


def test_split_json_disagreement_raises(data):
    cfg, d = data
    p2s = dict(d.patient_to_split)
    victim = next(k for k, v in p2s.items() if v == "train" and "breast" in k)
    p2s[victim] = "test"
    with pytest.raises(hp.ProtocolError, match="split.json disagrees"):
        hp.cohort_view(d.spots, "hest_breast_idc", p2s)


def test_breast_only_and_kidney_separate_no_pooling(data):
    cfg, d = data
    b = hp.cohort_view(d.spots, "hest_breast_idc", d.patient_to_split)
    k = hp.cohort_view(d.spots, "hest_kidney_rcc_visium", d.patient_to_split)
    assert set(b.cohort) == {"hest_breast_idc"} and set(k.cohort) == {"hest_kidney_rcc_visium"}
    assert not set(b.patient_id) & set(k.patient_id)
    assert {s: b.patient_id[b.split == s].nunique() for s in ("train", "validation", "test")} == \
        {"train": 8, "validation": 2, "test": 2}
    assert {s: k.patient_id[k.split == s].nunique() for s in ("train", "validation", "test")} == \
        {"train": 6, "validation": 2, "test": 2}
    out = hp.Collected()
    sub, X, expr = cohort_arrays(cfg, d, "breast")
    hp.analyse_cohort("breast", sub, X, expr, d.genes, d.signatures, cfg, analyses=list(hp.ANALYSES), programs=PROGRAMS,
                      pairing=d.pairing, n_bootstrap=30, out=out, log=lambda m: None)
    preds = pd.concat(out.predictions)
    assert set(preds.cohort) == {"breast"}
    assert not preds.patient_id.str.contains("kidney").any()
    prim = preds[preds.analysis == hp.PRIMARY_ANALYSIS]
    assert set(prim.patient_id) == set(b.patient_id[b.split == "test"])            # test patients only
    cv = preds[preds.analysis == hp.CV_ANALYSIS]
    assert set(cv.patient_id) == set(b.patient_id)                                 # every breast patient, once
    assert all(r["cohort"] == "breast" for r in out.paired)


def test_cv_folds_patient_disjoint_deterministic():
    pats = [f"p{i}" for i in range(31)]
    f1 = hp.patient_cv_folds(pats, 5, 42)
    f2 = hp.patient_cv_folds(list(reversed(pats)), 5, 42)
    assert f1 == f2
    assert f1 != hp.patient_cv_folds(pats, 5, 7)
    for tr, te in f1:
        assert not set(tr) & set(te) and set(tr) | set(te) == set(pats)
    assert sorted(p for _, te in f1 for p in te) == sorted(pats)
    with pytest.raises(hp.ProtocolError):
        hp.patient_cv_folds(pats[:3], 5, 42)


# ------------------------------------------------------------------ pairing
def test_pairing_mismatch_raises(tmp_path):
    cfg_path = make_dataset(tmp_path, break_eaf_ids=True)
    cfg = hp.load_config(cfg_path)
    with pytest.raises(hp.PairingError):
        hp.load_inputs(cfg, log=lambda m: None)
    spots = pd.DataFrame(dict(spot_id=list("abc"), patient_id=["p", "p", "q"]))
    assert hp.check_pairing(list("abc"), list("cba"), spots)["full_eaf_same_spots"]
    with pytest.raises(hp.PairingError):
        hp.check_pairing(list("abc"), list("abd"), spots)


# ------------------------------------------------------------------ programs
def test_ensembl_gmt_coverage_rule_and_train_only_stats():
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(10)]
    expr = rng.normal(size=(50, 10))
    expr[:, 0] = 1.0                                         # constant in train -> unusable
    sigs = {"p_ok": {"genes": genes[:5]},                    # 4/5 usable = 0.8 -> included (>=)
            "p_bad": {"genes": genes[:4] + ["MISSING"]},     # 3/5 usable = 0.6 -> excluded
            "p_full": {"genes": genes[5:]}}
    sc = hp.fit_program_scorer(expr, genes, sigs, list(sigs), 0.8)
    assert sc.names == ["p_ok", "p_full"]
    assert sc.status["p_ok"]["coverage"] == pytest.approx(0.8)
    assert sc.status["p_bad"]["included"] is False and sc.status["p_bad"]["missing"] == ["MISSING"]
    assert sc.n_fit_rows == 50
    # equals the evaluation.spatial.data definition on the same train rows
    from src.evaluation.spatial.data import program_targets
    t, names, _, _ = program_targets(expr, genes, np.ones(50, bool), sigs, 0.8)
    assert names == sc.names
    assert np.allclose(sc.transform(expr), t)
    # statistics come from the rows passed in only
    other = expr + 100.0
    assert np.allclose(sc.mean, expr.mean(0)) and not np.allclose(sc.transform(other), sc.transform(expr))


def test_read_expression_subset_streams_like_dense(data, cfg_path):
    cfg, d = data
    ex = hp.read_expression_subset(hp.expand_env(cfg["inputs"]["expression"]), d.genes[:3] + ["NOPE"], chunk_rows=7)
    with np.load(hp.expand_env(cfg["inputs"]["expression"])) as z:
        dense, genes = z["expression"], list(z["genes"])
    assert ex["genes"] == d.genes[:3]
    assert np.allclose(ex["counts"], dense[:, [genes.index(g) for g in ex["genes"]]])
    assert np.allclose(ex["totals"], dense.sum(1))


# ------------------------------------------------------------------ train-only fitting
def test_train_only_fit_invariant_to_test_rows_and_recorded_args(data, monkeypatch):
    cfg, d = data
    sub, X, expr = cohort_arrays(cfg, d, "breast")
    pats = sub.patient_id.to_numpy()
    train = (sub.split == "train").to_numpy()
    test = (sub.split == "test").to_numpy()
    calls = []
    real = hp.fit_ridge_select_alpha

    def spy(Xtr, ytr, groups, *a, **k):
        calls.append((len(Xtr), set(map(str, groups))))
        return real(Xtr, ytr, groups, *a, **k)

    monkeypatch.setattr(hp, "fit_ridge_select_alpha", spy)
    clean = hp.run_split(X, expr, d.genes, d.signatures, PROGRAMS, pats, train, {"test": test})
    rng = np.random.default_rng(1)
    Xp = {r: v.copy() for r, v in X.items()}
    for r in Xp:                                             # poison the TEST rows (features and expression)
        Xp[r][test] = rng.normal(size=Xp[r][test].shape) * 1e3
    ep = expr.copy()
    ep[test] = rng.normal(size=ep[test].shape) * 1e3
    poisoned = hp.run_split(Xp, ep, d.genes, d.signatures, PROGRAMS, pats, train, {"test": test})
    train_pats = set(pats[train])
    assert calls and all(n == int(train.sum()) and g == train_pats for n, g in calls)   # ridge saw train rows only
    assert np.array_equal(clean.scorer.mean, poisoned.scorer.mean)                       # program stats: train only
    assert np.array_equal(clean.y_train, poisoned.y_train)
    for key, fit in clean.fits.items():
        other = poisoned.fits[key]
        assert fit.alpha == other.alpha                                                  # alpha: train CV only
        assert np.array_equal(fit.scaler.mean_, other.scaler.mean_)                      # scaler: train only
        assert np.array_equal(fit.oof_prediction, other.oof_prediction)
    assert clean.audit["scaler_fit_on_train_only"] and clean.audit["alpha_selected_on_train_only"]
    assert clean.audit["program_stats_fit_on_train_only"]
    assert not np.allclose(clean.preds[("stromal_ecm", "full")]["test"], poisoned.preds[("stromal_ecm", "full")]["test"])


def test_alpha_selected_by_train_grouped_cv_from_frozen_grid(data):
    cfg, d = data
    sub, X, expr = cohort_arrays(cfg, d, "breast")
    pats = sub.patient_id.to_numpy()
    train = (sub.split == "train").to_numpy()
    out = hp.run_split(X, expr, d.genes, d.signatures, PROGRAMS, pats, train, {"test": (sub.split == "test").to_numpy()})
    direct = sm.fit_ridge_select_alpha(X["full"][train], out.y_train[:, 0], pats[train], sm.DEFAULT_ALPHAS, 5)
    assert out.fits[(PROGRAMS[0], "full")].alpha == direct.alpha in sm.DEFAULT_ALPHAS
    assert out.fits[(PROGRAMS[0], "full")].n_splits == 5


# ------------------------------------------------------------------ informativeness
def _info(cfg, d, X, sub, expr):
    out = hp.Collected()
    hp.analyse_cohort("breast", sub, X, expr, d.genes, d.signatures, cfg, analyses=[hp.PRIMARY_ANALYSIS], programs=PROGRAMS,
                      pairing=d.pairing, n_bootstrap=30, out=out, log=lambda m: None)
    return {r["program"]: r["informativeness"] for r in out.program_summary}, out


def test_weak_signal_uses_full_only(data):
    cfg, d = data
    sub, X, expr = cohort_arrays(cfg, d, "breast")
    base, _ = _info(cfg, d, X, sub, expr)
    assert set(base.values()) == {hp.INFORMATIVE}            # synthetic Full embeddings carry the signal
    rng = np.random.default_rng(3)
    X_eaf_changed = {"full": X["full"], "eaf": rng.normal(size=X["eaf"].shape).astype(np.float32)}
    assert _info(cfg, d, X_eaf_changed, sub, expr)[0] == base                     # never from EAF / delta
    X_full_noise = {"full": rng.normal(size=X["full"].shape).astype(np.float32), "eaf": X["eaf"]}
    weak, out = _info(cfg, d, X_full_noise, sub, expr)
    assert set(weak.values()) == {hp.WEAK}                                       # decided by Full alone
    assert {r["program"] for r in out.exclusions if r["informativeness_class"] == hp.WEAK} == set(PROGRAMS)
    assert all(r["informativeness"] == hp.WEAK for r in out.paired)              # rows kept, only label differs
    assert len(out.paired) == len(PROGRAMS) * 8


# ------------------------------------------------------------------ schemas
def test_paired_rows_contract_and_labels(data):
    cfg, d = data
    sub, X, expr = cohort_arrays(cfg, d, "breast")
    _, out = _info(cfg, d, X, sub, expr)
    df = pd.DataFrame(out.paired)
    contract = ["program", "level", "metric", "metric_tier", "mean_full", "mean_eaf", "delta_mean", "delta_direction",
                "delta_favours_eaf", "ci_low", "ci_high", "n_patients", "n_slides", "n_spots", "n_bootstrap_valid",
                "n_bootstrap_invalid", "invalid_reasons", "informativeness", "cohort", "analysis"]
    assert set(contract) <= set(df)
    assert set(df.level) == {"tile"}
    assert {"pearson", "rmse", "edge_rmse", "moran_abs_error", "hotspot_auroc", "spearman", "edge_rmse_grad",
            "hotspot_auroc_thr"} == set(df.metric)
    tiers = df.groupby("metric").metric_tier.first().to_dict()
    assert tiers["pearson"] == tiers["hotspot_auroc"] == "primary" and tiers["spearman"] == "secondary"
    for r in df.itertuples():
        exp = sm.delta_labels("hotspot_auroc_q" if r.metric == "hotspot_auroc" else r.metric, r.delta_mean)
        assert r.delta_direction == exp["delta_direction"]
        assert r.delta_mean == pytest.approx(r.mean_eaf - r.mean_full)
    assert (df.n_patients == 2).all() and (df.ci_reliability == "wide_unstable_few_patients").all()
    assert (df.n_distinct_patient_resamples >= 1).all() and (df.n_distinct_patient_resamples <= 3).all()   # C(3,2)=3 multisets of 2 draws
    tasks = pd.DataFrame(out.tasks)
    assert set(tasks.representation) == {"full", "eaf"} and (tasks.n_seeds == 1).all() and tasks.sd_across_seeds.isna().all()
    assert set(pd.DataFrame(out.split_audit).columns) >= set(hp.SPLIT_AUDIT_FLAGS) | {"patient_overlap", "n_train_patients"}
    assert hp.split_audit_ok(out.split_audit)
    q = pd.concat(out.qualitative)
    assert list(q.columns[:0]) == [] and {"slide_id", "program", "x", "y", "y_true", "pred_full", "pred_eaf"} <= set(q)
    counts = sub[sub.split == "test"].groupby("slide_id").size().sort_index()
    assert q.slide_id.nunique() == 1 and q.slide_id.iloc[0] in counts.index          # deterministic pre-registered slide


def test_split_audit_ok_fails_on_any_violation():
    row = dict(patient_overlap=0, **{f: True for f in hp.SPLIT_AUDIT_FLAGS})
    assert hp.split_audit_ok([row])
    assert not hp.split_audit_ok([{**row, "patient_overlap": 1}])
    assert not hp.split_audit_ok([{**row, "scaler_fit_on_train_only": False}])
    assert not hp.split_audit_ok([])


# ------------------------------------------------------------------ metrics self-check
def test_metrics_self_check_passes_and_detects_breakage(monkeypatch):
    res = hp.metrics_self_check()
    assert res["passed"] and len(res["checks"]) >= 6
    assert {"moran_3x3_grid_vs_bruteforce", "pearson_vs_numpy_corrcoef", "hotspot_auroc_vs_sklearn"} <= {c["name"] for c in res["checks"]}
    monkeypatch.setattr(sm, "_auroc", lambda pos, score: 0.5)
    assert not hp.metrics_self_check()["passed"]


def test_config_frozen_values():
    cfg = hp.load_config(REAL_CONFIG)
    assert cfg["protocol"]["level"] == "tile" and cfg["protocol"]["primary_cohort"] == "breast"
    assert cfg["programs"]["names"] == PROGRAMS and cfg["programs"]["min_signature_coverage"] == 0.8
    assert cfg["bootstrap"]["n_bootstrap"] == 2000 and cfg["analyses"]["secondary_patient_cv"]["n_folds"] == 5
    assert cfg["informativeness"]["min_cv_pearson"] == 0.30 and cfg["informativeness"]["min_ci_low"] == 0.10
    assert cfg["inputs"]["gmt"].endswith("immune_stromal_programs_v1_ensembl.gmt")
    assert tuple(cfg["probe"]["alphas"]) == sm.DEFAULT_ALPHAS
