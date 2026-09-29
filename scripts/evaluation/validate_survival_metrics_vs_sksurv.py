#!/usr/bin/env python
"""Validate the repo's NumPy survival metrics against scikit-survival (reference).

Run INSIDE an isolated environment that has scikit-survival (it is NOT in eaf_env)::

    python -m venv $ENV && $ENV/bin/pip install scikit-survival pandas
    EAF_WSI_ROOT=/data2/home/vcivale/data/WSI $ENV/bin/python \
        scripts/evaluation/validate_survival_metrics_vs_sksurv.py

The repo module ``src/wsi_pipeline/tcga_survival.py`` is loaded BY PATH (the
``src.wsi_pipeline`` package ``__init__`` pulls in h5py, which the isolated env
does not need), so only numpy is required for the repo side.

What is compared (per synthetic case; all deterministic):

* Harrell C            : ``harrell_cindex``            vs ``concordance_index_censored``
* Uno C (IPCW)         : ``uno_cindex(g_floor=0)``     vs ``concordance_index_ipcw``
* Brier / IBS (IPCW)   : ``brier_scores`` / ``integrated_brier_score`` vs ``brier_score`` / ``integrated_brier_score``
* Censoring KM         : ``km_censoring_distribution`` vs ``CensoringDistributionEstimator``
* Cox ridge            : ``cox_neg_loglik_and_grad`` / ``CoxRidge`` vs ``CoxPHSurvivalAnalysis``
                         (penalty map alpha_sksurv = n * alpha_repo) and ``CoxnetSurvivalAnalysis``

Every disagreement above ``TOL`` is classified: EXPLAINED if an independent
NumPy re-implementation of the *documented sksurv convention* (see
``CONVENTIONS``) reproduces sksurv to <= TOL, else UNEXPLAINED (= potential bug).

Outputs: ``$EAF_WSI_ROOT/results/audits/tcga_survival/metric_validation.{json,md}``
and frozen fixtures ``tests/fixtures/survival_reference/*.json``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TOL = 1e-9          # "agree" threshold for metric values (task asks ~1e-6; we are stricter)
GEN_VERSION = 1

CONVENTIONS = {
    "C1_tied_time_event_vs_censored": (
        "Pairs (i,j) with event_i=1, censored_j, time_i == time_j: sksurv treats them as COMPARABLE "
        "(`_iter_comparable`: `mask[i:end] = censored_at_same_time`) and includes them in the "
        "denominator; the repo requires strict time_i < time_j and drops them. Affects Harrell and Uno "
        "whenever an event and a censoring share a time in the TEST set."
    ),
    "C2_censoring_km_tied_times": (
        "Censoring Kaplan-Meier at a time t with d_t events and c_t censorings: sksurv "
        "(`kaplan_meier_estimator(reverse=True)`: `n_at_risk -= n_events`) uses risk set n(t) - d_t, "
        "G *= 1 - c_t/(n(t)-d_t); the repo uses n(t) (all subjects with time >= t), "
        "G *= 1 - c_t/n(t). Equal when no event/censoring share a train time. Propagates into "
        "Uno weights and Brier weights. (The repo docstring says 'events at t precede censoring at t' "
        "but its code is the Gill/'censoring-at-risk includes event-at-t' form, the opposite of sksurv.)"
    ),
    "C3_g_floor": (
        "Repo default g_floor=0.05 drops pairs/time points with G<0.05 and truncates tau to the last "
        "time with G>=0.05; sksurv has no floor. Comparisons use g_floor=0 (strict) and tau = the "
        "repo's own returned tau_eff; the default-floor value is reported separately."
    ),
    "C4_tau": (
        "Both keep events with time < tau (strict). sksurv tau=None raises ValueError if any test time "
        "exceeds the largest train time when the last train observation is an event; the repo has no "
        "tau=None (use float('inf'); effective_tau caps at the last train time with G>=floor)."
    ),
    "C5_risk_tie_tolerance": (
        "sksurv treats |risk_i - risk_j| <= 1e-8 as tied (0.5); the repo uses exact equality."
    ),
    "C6_brier_time_range": (
        "sksurv brier_score requires all times within [min(test time), max(test time)); the repo has "
        "no such check. Repo clamps G(t)>=1e-12, sksurv maps G==0 to inf weight (=> 0 contribution)."
    ),
    "C7_cox_penalty": (
        "Repo objective: -(1/n) loglik_Breslow(w) + (alpha_repo/2)||w||^2. sksurv CoxPH: "
        "-(1/n) loglik + (alpha_sk/(2n))||w||^2  =>  alpha_sk = n * alpha_repo. "
        "Coxnet (glmnet-style): -(1/n) loglik + alpha_cn*(l1_ratio*|w|_1 + (1-l1_ratio)/2*||w||^2); "
        "l1_ratio must be >0, so a near-ridge fit uses l1_ratio=1e-3, alpha_cn = alpha_repo/(1-l1_ratio) "
        "(a residual L1 term of relative size l1_ratio remains, so Coxnet is compared on ranks only). "
        "Both use Breslow ties; sksurv does not standardise (repo standardises internally, so inputs "
        "here are pre-standardised and the repo standardisation is the identity)."
    ),
}


# ----------------------------------------------------------------------------- repo loading
def load_repo_module():
    """Load src/wsi_pipeline/tcga_survival.py without executing package __init__ (h5py)."""
    for name, path in (("src", REPO / "src"), ("src.wsi_pipeline", REPO / "src" / "wsi_pipeline")):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(path)]
            sys.modules[name] = pkg
    spec = importlib.util.spec_from_file_location("src.wsi_pipeline.tcga_survival", REPO / "src/wsi_pipeline/tcga_survival.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["src.wsi_pipeline.tcga_survival"] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- synthetic data
def gen_survival(rng, n, cens_frac, tie_time, tie_risk, signal=1.0, near_tie=False, time_scale=1.0):
    x = rng.normal(size=n)
    T = rng.exponential(size=n) * np.exp(-signal * x) * time_scale
    c = cens_frac / (1.0 - cens_frac)
    C = rng.exponential(scale=1.0 / c, size=n) * time_scale
    time = np.minimum(T, C)
    event = (T <= C).astype(int)
    if tie_time:
        time = np.ceil(time * 4.0 / time_scale) * 0.25 * time_scale
    time = np.maximum(time, 1e-3)
    risk = x + 0.3 * rng.normal(size=n)
    if tie_risk:
        risk = np.round(risk * 1.5)
    if near_tie:
        risk = np.round(risk * 1.5) + 5e-9 * rng.integers(0, 2, size=n)
    return time, event, risk


def concordance_cases():
    """Deterministic case list. fixture=True cases are frozen into tests/fixtures."""
    cases = []
    seed = 1000
    for n in (30, 500):
        for cens in (0.1, 0.4, 0.7):
            for tie_time in (False, True):
                for tie_risk in (False, True):
                    seed += 1
                    fixture = (n == 30) or (n == 500 and cens in (0.1, 0.7) and tie_time == tie_risk)
                    cases.append(dict(name=f"n{n}_cens{int(cens*100)}_tt{int(tie_time)}_tr{int(tie_risk)}", n=n, cens=cens,
                                      tie_time=tie_time, tie_risk=tie_risk, seed=seed, fixture=fixture))
    seed += 1
    cases.append(dict(name="n500_cens40_near_tie_risk", n=500, cens=0.4, tie_time=False, tie_risk=False, near_tie=True, seed=seed, fixture=True))
    seed += 1
    cases.append(dict(name="n30_test_beyond_train", n=30, cens=0.3, tie_time=False, tie_risk=False, test_scale=2.5, seed=seed, fixture=True))
    seed += 1
    cases.append(dict(name="n500_test_beyond_train", n=500, cens=0.3, tie_time=False, tie_risk=False, test_scale=2.5, seed=seed, fixture=False))
    return cases


def build_case(spec):
    rng = np.random.default_rng(spec["seed"])
    n = spec["n"]
    kw = dict(near_tie=spec.get("near_tie", False))
    tr = gen_survival(rng, n, spec["cens"], spec["tie_time"], spec["tie_risk"], **kw)
    te = gen_survival(rng, n, spec["cens"], spec["tie_time"], spec["tie_risk"], time_scale=spec.get("test_scale", 1.0), **kw)
    return dict(train_time=tr[0], train_event=tr[1], time=te[0], event=te[1], risk=te[2])


# ----------------------------------------------------------------------------- sksurv-convention re-implementations (NumPy only)
def km_cens_sk(time, event):
    """Censoring KM under sksurv convention (risk set n(t) - d_t). Returns (uniq_t, G)."""
    time = np.asarray(time, float)
    event = np.asarray(event).astype(bool)
    uniq = np.unique(time)
    G = np.empty(len(uniq))
    g = 1.0
    for k, t in enumerate(uniq):
        n_t = np.count_nonzero(time >= t)
        d = np.count_nonzero((time == t) & event)
        c = np.count_nonzero((time == t) & ~event)
        denom = n_t - d
        if c > 0 and denom > 0:
            g *= 1.0 - c / denom
        G[k] = g
    return uniq, G


def eval_G(km, t):
    times, G = km
    t = np.asarray(t, float)
    idx = np.searchsorted(times, t, side="right") - 1
    return np.where(idx >= 0, G[np.clip(idx, 0, None)], 1.0)


def _pair_sums(time, event, risk, w_i, count_tied_censored):
    """sum_ij w_i * 1[event_i] * comparable(i,j) * concord(i,j); denominators too."""
    n = len(time)
    num = den = 0.0
    for i in range(n):
        if not event[i]:
            continue
        later = time > time[i]
        if count_tied_censored:
            later = later | ((time == time[i]) & ~event.astype(bool))
        r = risk[later]
        tied = np.abs(r - risk[i]) <= 1e-8          # sksurv tied_tol (C5)
        num += w_i[i] * (((r < risk[i]) & ~tied).sum() + 0.5 * tied.sum())
        den += w_i[i] * later.sum()
    return num, den


def harrell_sk_convention(time, event, risk):
    e = np.asarray(event).astype(bool)
    num, den = _pair_sums(np.asarray(time, float), e, np.asarray(risk, float), np.ones(len(time)), True)
    return num / den, den


def uno_sk_convention(train_time, train_event, time, event, risk, tau):
    time = np.asarray(time, float)
    e = np.asarray(event).astype(bool)
    km = km_cens_sk(train_time, train_event)
    keep = time < tau
    G = eval_G(km, time)
    w = np.where(keep & e, 1.0 / np.maximum(G, 1e-300) ** 2, 0.0)
    num, den = _pair_sums(time, e, np.asarray(risk, float), w, True)
    return num / den, den


def brier_sk_convention(train_time, train_event, time, event, surv, grid):
    time = np.asarray(time, float)
    e = np.asarray(event).astype(bool)
    km = km_cens_sk(train_time, train_event)
    Gi = eval_G(km, time)
    out = []
    for k, t in enumerate(grid):
        Gt = float(eval_G(km, t))
        case = (time <= t) & e
        ctrl = time > t
        out.append(np.mean(np.where(case, surv[:, k] ** 2 / Gi, 0.0) + np.where(ctrl, (1 - surv[:, k]) ** 2 / Gt, 0.0)))
    return np.array(out)


# ----------------------------------------------------------------------------- comparison helpers
def structured(sksurv_util, event, time):
    return sksurv_util.Surv.from_arrays(event=np.asarray(event).astype(bool), time=np.asarray(time, float))


def status(diff_raw, diff_adj):
    if diff_raw is None or np.isnan(diff_raw):
        return "n/a"
    if diff_raw <= TOL:
        return "AGREE"
    if diff_adj is not None and diff_adj <= TOL:
        return "EXPLAINED_CONVENTION"
    return "UNEXPLAINED"


def surv_matrix(risk, time, grid):
    """Valid survival curves S_i(t) = exp(-exp(lp_i) * t / median(time)), lp = standardised risk."""
    lp = (risk - risk.mean()) / (risk.std() + 1e-12) * 0.7
    return np.exp(-np.exp(lp)[:, None] * (np.asarray(grid)[None, :] / np.median(time)))


def run_concordance_brier(ts, sks, cases, fixture_out):
    from sksurv import metrics as skm
    from sksurv import util as sku
    from sksurv.nonparametric import CensoringDistributionEstimator

    rows, fixtures, reproducer_hits = [], [], []
    np.seterr(divide="ignore", invalid="ignore")
    for spec in cases:
        d = build_case(spec)
        trt, tre, t, e, r = d["train_time"], d["train_event"], d["time"], d["event"], d["risk"]
        y_tr, y_te = structured(sku, tre, trt), structured(sku, e, t)
        fx = dict(name=spec["name"], spec={k: v for k, v in spec.items() if k != "fixture"}, inputs={k: v.tolist() for k, v in d.items()}, sksurv={})
        tie_cens_pairs = int(sum(np.count_nonzero((t == t[i]) & (e == 0)) for i in range(len(t)) if e[i]))
        km_train_event_ties = bool(np.any([(np.count_nonzero((trt == u) & (tre == 1)) > 0) and (np.count_nonzero((trt == u) & (tre == 0)) > 0) for u in np.unique(trt)]))
        base = dict(case=spec["name"], n=spec["n"], cens=spec["cens"], tie_time=spec["tie_time"], tie_risk=spec["tie_risk"],
                    extra_tied_event_censored_test_pairs=tie_cens_pairs, train_has_event_censor_tie_time=km_train_event_ties)

        # ---- censoring KM (G at test times)
        km_repo = ts.km_censoring_distribution(trt, tre)
        G_repo = ts.eval_censoring_G(km_repo, t)
        cde = CensoringDistributionEstimator().fit(y_tr)
        with np.errstate(all="ignore"):
            try:
                G_sk = cde.predict_proba(np.minimum(t, trt.max()))
                G_repo_c = ts.eval_censoring_G(km_repo, np.minimum(t, trt.max()))
                G_adj = eval_G(km_cens_sk(trt, tre), np.minimum(t, trt.max()))
                rows.append(dict(base, metric="censoring_G", tau=None, repo=float(G_repo_c.mean()), sksurv=float(G_sk.mean()),
                                 abs_diff=float(np.abs(G_repo_c - G_sk).max()), abs_diff_after_convention=float(np.abs(G_adj - G_sk).max()),
                                 status=status(np.abs(G_repo_c - G_sk).max(), np.abs(G_adj - G_sk).max()), note="max abs diff of G(t) over test times (times clipped to train max)"))
                fx["sksurv"]["G_at_test_time_clipped"] = G_sk.tolist()
            except Exception as ex:  # pragma: no cover
                rows.append(dict(base, metric="censoring_G", status="SKSURV_ERROR", note=repr(ex)))

        # ---- Harrell
        c_repo, den_repo = ts.harrell_cindex(t, e, r)
        try:
            c_sk, conc, disc, tied_r, tied_t = skm.concordance_index_censored(e.astype(bool), t, r)
            c_adj, _ = harrell_sk_convention(t, e, r)
            fx["sksurv"]["harrell"] = dict(cindex=float(c_sk), concordant=int(conc), discordant=int(disc), tied_risk=int(tied_r), tied_time=int(tied_t))
            raw = abs(c_repo - c_sk)
            # C5: near-tie risk (within 1e-8) is a convention difference of its own
            near = spec.get("near_tie", False)
            rows.append(dict(base, metric="harrell_c", tau=None, repo=float(c_repo), sksurv=float(c_sk), abs_diff=float(raw),
                             abs_diff_after_convention=float(abs(c_adj - c_sk)),
                             status=status(raw, abs(c_adj - c_sk)),
                             note=("C5 risk tie tolerance 1e-8" if near else f"repo den={den_repo:.0f} sksurv den={conc+disc+tied_r}")))
        except Exception as ex:
            rows.append(dict(base, metric="harrell_c", status="SKSURV_ERROR", note=repr(ex)))

        # ---- Uno with several taus
        taus = {"q50": np.quantile(np.concatenate([trt, t]), 0.5), "q75": np.quantile(np.concatenate([trt, t]), 0.75),
                "q95": np.quantile(np.concatenate([trt, t]), 0.95), "inf": float("inf")}
        fx["sksurv"]["uno"] = {}
        for tname, tau in taus.items():
            c_repo_u, den_u, tau_eff = ts.uno_cindex(trt, tre, t, e, r, tau, g_floor=0.0)
            try:
                c_sk_u = skm.concordance_index_ipcw(y_tr, y_te, r, tau=tau_eff)[0]
                c_adj_u, _ = uno_sk_convention(trt, tre, t, e, r, tau_eff)
                raw = abs(c_repo_u - c_sk_u)
                rows.append(dict(base, metric="uno_c_ipcw", tau=f"{tname}->tau_eff={tau_eff:.6g}", repo=float(c_repo_u), sksurv=float(c_sk_u), abs_diff=float(raw),
                                 abs_diff_after_convention=float(abs(c_adj_u - c_sk_u)), status=status(raw, abs(c_adj_u - c_sk_u)),
                                 note="g_floor=0"))
                fx["sksurv"]["uno"][tname] = dict(tau_requested=None if np.isinf(tau) else float(tau), tau_used=float(tau_eff), cindex=float(c_sk_u))
                # default floor (documented C3): informational
                c_def, _, tau_def = ts.uno_cindex(trt, tre, t, e, r, tau)
                if tname == "q75":
                    c_sk_def = skm.concordance_index_ipcw(y_tr, y_te, r, tau=tau_def)[0]
                    rows.append(dict(base, metric="uno_c_ipcw_default_floor", tau=f"{tname}->tau_eff={tau_def:.6g}", repo=float(c_def), sksurv=float(c_sk_def),
                                     abs_diff=float(abs(c_def - c_sk_def)), abs_diff_after_convention=None,
                                     status=("AGREE" if abs(c_def - c_sk_def) <= TOL else
                                             "EXPLAINED_CONVENTION" if abs(c_def - c_repo_u) <= TOL and abs(tau_def - tau_eff) <= TOL else "INFO_C3_G_FLOOR"),
                                     note="repo default g_floor=0.05 (sksurv has none); EXPLAINED = floor inactive, gap is C1/C2 (see strict row)"))
            except Exception as ex:
                st = "INFO_NO_REFERENCE_EMPTY_TAU_WINDOW" if (np.isnan(c_repo_u) and "0 sample" in str(ex)) else "SKSURV_ERROR"
                rows.append(dict(base, metric="uno_c_ipcw", tau=f"{tname}", repo=float(c_repo_u), status=st,
                                 note="no test event with time<tau: sksurv raises on the empty selection, repo returns NaN; " + repr(ex)[:100]))
                fx["sksurv"]["uno"][tname] = dict(tau_requested=None if np.isinf(tau) else float(tau), tau_used=float(tau_eff), error=repr(ex)[:160])
        # tau=None case only informative
        try:
            skm.concordance_index_ipcw(y_tr, y_te, r, tau=None)
            none_note = "ok"
        except Exception as ex:
            none_note = f"sksurv tau=None raises {type(ex).__name__}: {str(ex)[:70]}"
        if spec.get("test_scale"):
            rows.append(dict(base, metric="uno_tau_None", status="INFO_C4_TAU", note=none_note))
            fx["sksurv"]["uno_tau_None"] = none_note

        # ---- Brier / IBS
        # C6b: sksurv raises if ANY test time exceeds the largest train time (KM undefined there);
        # both implementations are therefore fed the same filtered test set (time <= max train time).
        keep_b = t <= trt.max()
        tb, eb, rb = t[keep_b], e[keep_b], r[keep_b]
        y_te_b = structured(sku, eb, tb)
        km = ts.km_censoring_distribution(trt, tre)
        grid, why = ts.ibs_time_grid(tb, eb, km, float(np.quantile(np.concatenate([trt, t]), 0.75)))
        if grid is None:
            rows.append(dict(base, metric="brier_ibs", status="SKIPPED", note=f"repo ibs_time_grid: {why}"))
        else:
            grid = grid[grid < tb.max()]
            grid = grid[grid >= tb.min()]
            if len(grid) < 2:
                rows.append(dict(base, metric="brier_ibs", status="SKIPPED", note="grid outside test follow-up range (C6)"))
            else:
                S = surv_matrix(rb, tb, grid)
                bs_repo = ts.brier_scores(trt, tre, tb, eb, S, grid, g_floor=0.0)
                ibs_repo = ts.integrated_brier_score(bs_repo, grid)
                try:
                    times_sk, bs_sk = skm.brier_score(y_tr, y_te_b, S, grid)
                    ibs_sk = skm.integrated_brier_score(y_tr, y_te_b, S, grid)
                    bs_adj = brier_sk_convention(trt, tre, tb, eb, S, grid)
                    ibs_adj = float(np.trapezoid(bs_adj, grid) / (grid[-1] - grid[0]))
                    raw_b = float(np.abs(bs_repo - bs_sk).max())
                    rows.append(dict(base, metric="brier_score_max_over_grid", tau=f"grid[{grid[0]:.4g},{grid[-1]:.4g}]x{len(grid)}", repo=float(bs_repo.mean()), sksurv=float(bs_sk.mean()),
                                     abs_diff=raw_b, abs_diff_after_convention=float(np.abs(bs_adj - bs_sk).max()), status=status(raw_b, float(np.abs(bs_adj - bs_sk).max())), note="max |BS_repo(t)-BS_sk(t)| over grid"))
                    raw_i = abs(ibs_repo - ibs_sk)
                    rows.append(dict(base, metric="integrated_brier_score", tau=f"grid[{grid[0]:.4g},{grid[-1]:.4g}]x{len(grid)}", repo=float(ibs_repo), sksurv=float(ibs_sk),
                                     abs_diff=float(raw_i), abs_diff_after_convention=float(abs(ibs_adj - ibs_sk)), status=status(raw_i, abs(ibs_adj - ibs_sk)), note="g_floor=0"))
                    fx["sksurv"]["brier"] = dict(test_index=np.flatnonzero(keep_b).tolist(), grid=grid.tolist(), surv=S.tolist(), brier=bs_sk.tolist(), ibs=float(ibs_sk))
                except Exception as ex:
                    rows.append(dict(base, metric="brier_ibs", status="SKSURV_ERROR", note=repr(ex)[:160]))
        if spec["fixture"]:
            fixtures.append(fx)
    return rows, fixtures


# ----------------------------------------------------------------------------- Cox
def gen_cox(rng, n, d, cens_frac, tie_time, signal=0.8):
    X = rng.normal(size=(n, d))
    beta = np.zeros(d)
    beta[: max(1, d // 3)] = signal * rng.choice([-1, 1], size=max(1, d // 3))
    T = rng.exponential(size=n) * np.exp(-(X @ beta))
    c = cens_frac / (1 - cens_frac)
    C = rng.exponential(scale=1 / c, size=n)
    time = np.minimum(T, C)
    event = (T <= C).astype(int)
    if tie_time:
        time = np.ceil(time * 5) / 5
    time = np.maximum(time, 1e-3)
    Z = (X - X.mean(0)) / X.std(0)
    return Z, time, event


def cox_cases():
    out, seed = [], 5000
    for n, d in ((30, 3), (100, 8), (500, 10)):
        for tie in (False, True):
            for a in (0.01, 0.1, 1.0):
                seed += 1
                out.append(dict(name=f"cox_n{n}_d{d}_tie{int(tie)}_a{a}", n=n, d=d, tie_time=tie, alpha_repo=a, seed=seed, cens=0.4,
                                fixture=(n in (30, 100)) and (a in (0.01, 1.0))))
    return out


def run_cox(ts, cases):
    from scipy.stats import spearmanr
    from sksurv import metrics as skm
    from sksurv import util as sku
    from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
    from sksurv.linear_model.coxph import CoxPHOptimizer

    rows, fixtures = [], []
    L1R = 1e-3
    for spec in cases:
        rng = np.random.default_rng(spec["seed"])
        Z, time, event = gen_cox(rng, spec["n"], spec["d"], spec["cens"], spec["tie_time"])
        n, a = spec["n"], spec["alpha_repo"]
        y = structured(sku, event, time)
        w_probe = rng.normal(size=spec["d"]) * 0.3
        base = dict(case=spec["name"], n=n, alpha_repo=a, alpha_sksurv=n * a, tie_time=spec["tie_time"])

        # objective equivalence at a fixed w (no optimiser involved)
        opt = CoxPHOptimizer(Z, event.astype(bool), time, np.full(spec["d"], n * a), "breslow")
        sk_loss = float(opt.nlog_likelihood(w_probe))
        rp_loss, rp_grad = ts.cox_neg_loglik_and_grad(w_probe, Z, time, event, alpha=a)
        rows.append(dict(base, metric="cox_objective_at_probe_w", repo=rp_loss, sksurv=sk_loss, abs_diff=abs(rp_loss - sk_loss), abs_diff_after_convention=None,
                         status="AGREE" if abs(rp_loss - sk_loss) <= TOL else "UNEXPLAINED", note="alpha_sk = n*alpha_repo"))
        sk_grad = np.asarray(opt.gradient(w_probe)) if hasattr(opt, "gradient") else None
        if sk_grad is not None:
            rows.append(dict(base, metric="cox_gradient_at_probe_w", repo=float(np.linalg.norm(rp_grad)), sksurv=float(np.linalg.norm(sk_grad)),
                             abs_diff=float(np.abs(rp_grad - sk_grad).max()), abs_diff_after_convention=None,
                             status="AGREE" if np.abs(rp_grad - sk_grad).max() <= 1e-8 else "UNEXPLAINED", note="max |grad diff|; values shown are norms"))

        # fitted models
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cox = CoxPHSurvivalAnalysis(alpha=n * a, ties="breslow", n_iter=200, tol=1e-12).fit(Z, y)
            cnet = CoxnetSurvivalAnalysis(l1_ratio=L1R, alphas=[a / (1 - L1R)], normalize=False, max_iter=200000, tol=1e-9).fit(Z, y)
        repo = ts.CoxRidge(alpha=a, max_iter=2000).fit(Z, time, event, standardize=False)
        risk_sk, risk_rp = cox.predict(Z), repo.predict_risk(Z)
        rho = float(spearmanr(risk_sk, risk_rp)[0])
        # same (sksurv) C-index function for both risks: isolates the MODEL difference from convention C1
        c_sk = skm.concordance_index_censored(event.astype(bool), time, risk_sk)[0]
        c_rp = skm.concordance_index_censored(event.astype(bool), time, risk_rp)[0]
        c_rp_repo_fn = ts.harrell_cindex(time, event, risk_rp)[0]
        _, g_at_sk = ts.cox_neg_loglik_and_grad(cox.coef_, Z, time, event, alpha=a)
        rows.append(dict(base, metric="cox_ridge_coef_maxabs_diff", repo=None, sksurv=None, abs_diff=float(np.abs(repo.coef_ - cox.coef_).max()),
                         abs_diff_after_convention=None, status="AGREE" if np.abs(repo.coef_ - cox.coef_).max() <= 1e-4 else "UNEXPLAINED",
                         note=f"tol 1e-4 (L-BFGS gtol); repo converged={repo.converged_}; |grad_repo at sksurv coef|={np.linalg.norm(g_at_sk):.2e}"))
        rows.append(dict(base, metric="cox_ridge_risk_spearman", repo=rho, sksurv=1.0, abs_diff=1 - rho, abs_diff_after_convention=None,
                         status="AGREE" if 1 - rho <= 1e-6 else "UNEXPLAINED", note="rank corr of linear predictors"))
        rows.append(dict(base, metric="cox_ridge_harrell_c_train", repo=float(c_rp), sksurv=float(c_sk), abs_diff=abs(c_rp - c_sk), abs_diff_after_convention=None,
                         status="AGREE" if abs(c_rp - c_sk) <= 1e-4 else "UNEXPLAINED", note="C of each model's own risk on the data; tol 1e-4"))
        risk_cn = cnet.predict(Z)[:, 0] if cnet.predict(Z).ndim == 2 else cnet.predict(Z)
        rho_cn = float(spearmanr(risk_cn, risk_rp)[0])
        c_cn = skm.concordance_index_censored(event.astype(bool), time, risk_cn)[0]
        rows.append(dict(base, metric="coxnet_ridgelike_risk_spearman", repo=rho_cn, sksurv=1.0, abs_diff=1 - rho_cn, abs_diff_after_convention=None,
                         status="AGREE" if 1 - rho_cn <= 1e-3 else "INFO_C7_L1_RESIDUAL", note=f"l1_ratio={L1R}, alpha_cn=alpha_repo/(1-l1_ratio); tol 1e-3"))
        rows.append(dict(base, metric="coxnet_ridgelike_harrell_c_train", repo=float(c_rp), sksurv=float(c_cn), abs_diff=abs(c_rp - c_cn), abs_diff_after_convention=None,
                         status="AGREE" if abs(c_rp - c_cn) <= 5e-3 else "INFO_C7_L1_RESIDUAL", note="tol 5e-3"))
        if spec["fixture"]:
            fixtures.append(dict(name=spec["name"], spec={k: v for k, v in spec.items() if k != "fixture"}, inputs=dict(Z=Z.tolist(), time=time.tolist(), event=event.tolist(), w_probe=w_probe.tolist()),
                                 sksurv=dict(alpha_sksurv=float(n * a), coxph_coef=cox.coef_.tolist(), coxph_risk=risk_sk.tolist(), coxph_harrell_c=float(c_sk),
                                             probe_nll_penalised=sk_loss, coxnet_l1_ratio=L1R, coxnet_alpha=float(a / (1 - L1R)), coxnet_coef=np.asarray(cnet.coef_).ravel().tolist(),
                                             coxnet_risk=np.asarray(risk_cn).tolist(), coxnet_harrell_c=float(c_cn))))
    return rows, fixtures


# ----------------------------------------------------------------------------- minimal reproducers
def reproducers(ts, sks):
    from sksurv import metrics as skm
    from sksurv import util as sku
    from sksurv.nonparametric import CensoringDistributionEstimator
    out = {}
    t, e, r = [1.0, 1.0, 2.0], [1, 0, 1], [2.0, 1.0, 0.0]
    out["C1_harrell_event_and_censor_tie_time"] = dict(
        time=t, event=e, risk=r, repo=list(ts.harrell_cindex(t, e, r)), sksurv=[float(skm.concordance_index_censored(np.array(e, bool), np.array(t), np.array(r))[0]),
        int(sum(skm.concordance_index_censored(np.array(e, bool), np.array(t), np.array(r))[1:4]))],
        note="repo=(C, n_pairs); sksurv=(C, n_pairs incl. tied-time pair). Pair (event@1, censored@1) is comparable in sksurv only.")
    tt, te_ = [1.0, 1.0, 2.0, 3.0], [1, 0, 0, 1]
    km_repo = ts.km_censoring_distribution(tt, te_)
    cde = CensoringDistributionEstimator().fit(sku.Surv.from_arrays(np.array(te_, bool), np.array(tt)))
    out["C2_censoring_KM_tied_times"] = dict(
        time=tt, event=te_, repo_G=km_repo[1].tolist(), sksurv_G=cde.predict_proba(np.array(km_repo[0])).tolist(), times=km_repo[0].tolist(),
        note="At t=1: n=4, d=1, c=1. repo G=1-1/4=0.75; sksurv G=1-1/(4-1)=0.6667.")
    return out


# ----------------------------------------------------------------------------- reporting
def write_reports(out_dir, versions, rows, reproducer, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    by_metric = {}
    for r in rows:
        m = r["metric"]
        d = by_metric.setdefault(m, dict(n=0, max_abs_diff=0.0, max_abs_diff_after_convention=0.0, statuses={}))
        d["n"] += 1
        if r.get("abs_diff") is not None and np.isfinite(r["abs_diff"]):
            d["max_abs_diff"] = max(d["max_abs_diff"], r["abs_diff"])
        if r.get("abs_diff_after_convention") is not None:
            d["max_abs_diff_after_convention"] = max(d["max_abs_diff_after_convention"], r["abs_diff_after_convention"])
        d["statuses"][r["status"]] = d["statuses"].get(r["status"], 0) + 1
    report = dict(versions=versions, tolerance=TOL, status_counts=counts, summary_by_metric=by_metric, conventions=CONVENTIONS, reproducers=reproducer, rows=rows)
    (out_dir / "metric_validation.json").write_text(json.dumps(report, indent=1, default=float))
    md = ["# TCGA survival metrics vs scikit-survival", "", f"Versions: `{json.dumps(versions)}`", f"Tolerance (AGREE): {TOL:g}.  Status counts: `{counts}`", "",
          "## Summary by metric", "", "| metric | n cases | max abs diff | max abs diff after sksurv-convention re-impl | statuses |", "|---|---|---|---|---|"]
    for m, d in by_metric.items():
        md.append(f"| {m} | {d['n']} | {d['max_abs_diff']:.3g} | {d['max_abs_diff_after_convention']:.3g} | {d['statuses']} |")
    md += ["", "## Conventions", ""] + [f"* **{k}**: {v}" for k, v in CONVENTIONS.items()]
    md += ["", "## Minimal reproducers", "", "```json", json.dumps(reproducer, indent=1), "```", "", "## Per-case table", "",
           "| case | metric | tau/grid | repo | sksurv | abs diff | after-convention diff | status |", "|---|---|---|---|---|---|---|---|"]
    def f(x):
        return "" if x is None else (f"{x:.10g}" if isinstance(x, float) else str(x))
    for r in rows:
        md.append(f"| {r['case']} | {r['metric']} | {r.get('tau') or ''} | {f(r.get('repo'))} | {f(r.get('sksurv'))} | {f(r.get('abs_diff'))} | {f(r.get('abs_diff_after_convention'))} | {r['status']} |")
    (out_dir / "metric_validation.md").write_text("\n".join(md) + "\n")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = os.environ.get("EAF_WSI_ROOT")
    ap.add_argument("--out-dir", type=Path, default=(Path(root) / "results/audits/tcga_survival") if root else None)
    ap.add_argument("--fixtures-dir", type=Path, default=REPO / "tests/fixtures/survival_reference")
    ap.add_argument("--no-fixtures", action="store_true")
    args = ap.parse_args()
    if args.out_dir is None:
        ap.error("set EAF_WSI_ROOT or pass --out-dir")
    try:
        import sksurv
    except ImportError:
        sys.exit("scikit-survival not importable: run inside the isolated env (see module docstring)")
    import scipy
    ts = load_repo_module()
    versions = dict(scikit_survival=sksurv.__version__, numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0], generator_version=GEN_VERSION)
    try:
        import sklearn
        versions["scikit_learn"] = sklearn.__version__
    except ImportError:
        pass

    rows, fx_c = run_concordance_brier(ts, sksurv, concordance_cases(), None)
    rows_cox, fx_cox = run_cox(ts, cox_cases())
    rows += rows_cox
    repro = reproducers(ts, sksurv)
    counts = write_reports(args.out_dir, versions, rows, repro, args)
    print("status counts:", counts)
    bad = [r for r in rows if r["status"] in ("UNEXPLAINED", "SKSURV_ERROR")]
    for r in bad[:30]:
        print("  ", r["status"], r["case"], r["metric"], r.get("tau"), r.get("abs_diff"), r.get("note"))
    if not args.no_fixtures:
        args.fixtures_dir.mkdir(parents=True, exist_ok=True)
        meta = dict(versions=versions, tolerance=TOL, note="Frozen sksurv reference outputs; regenerate with scripts/evaluation/validate_survival_metrics_vs_sksurv.py inside the isolated sksurv env.")
        (args.fixtures_dir / "concordance_brier.json").write_text(json.dumps(dict(meta=meta, cases=fx_c), default=float))
        (args.fixtures_dir / "cox.json").write_text(json.dumps(dict(meta=meta, cases=fx_cox), default=float))
    print("report:", args.out_dir / "metric_validation.md")


if __name__ == "__main__":
    main()
