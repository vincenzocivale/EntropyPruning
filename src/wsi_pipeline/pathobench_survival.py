"""PathoBench-panel survival tasks: Full vs EAF on the OFFICIAL PathoBench folds.

This module re-uses the frozen ``tcga_survival_v1`` machinery UNCHANGED
(``tcga_survival`` metrics / L2-Cox head / inner-CV alpha, and the protocol
helpers of ``tcga_survival_protocol``: train-only tau + censoring, IBS grid,
within-fold rank pooling, shared-draw paired bootstrap). Nothing is tuned on
PathoBench; the only difference to the TCGA benchmark is that the folds are
GIVEN (official split file, ``k=all.tsv``) instead of being drawn per seed, and
that a case may be held out in several folds (Monte-Carlo splits).

Public API
----------
``survival_eligibility(n_events, config=None) -> str``
    ``'excluded'`` (< min_events_excluded, 20), ``'secondary_low_power'``
    (20..39) or ``'primary'`` (>= min_events_primary, 40); thresholds from the
    config (same rule as ``tcga_survival_protocol.classify_event_eligibility``).

``run_survival_task(task, feats_full, feats_eaf, times, events, case_ids, folds,
                    *, seeds, n_bootstrap, config=None, backend=None,
                    run_excluded=False) -> dict``

Inputs (all aligned, one row per CASE; the caller mean-pools slides per case
identically for both representations; slides are never independent units):

* ``feats_full`` / ``feats_eaf``  (n, d) float arrays
* ``times`` (n,) follow-up in days (> 0); ``events`` (n,) 1 = event observed
* ``case_ids`` (n,) unique strings
* ``folds``: list of ``(train_idx, test_idx)`` integer index arrays into the
  case arrays, exactly as in the official split (train/test disjoint within a
  fold; 5-fold: every case tested once; repeated/Monte-Carlo: a case may be
  tested in several folds, or in none). The SAME folds are used for Full and
  EAF and are never reshuffled.
* ``seeds``: only the inner-CV alpha selection is random (``inner_seed = seed +
  fold_position``); each seed is one repeat of the whole analysis on the same
  official folds. ``n_bootstrap`` (0 disables the bootstrap; frozen default
  2000 in the TCGA config); ``config`` = ``SurvivalConfig`` (default: the
  frozen ``configs/registry/tcga_survival.toml``).

Returned dict (representation keys are ``'full'`` and ``'eaf'``; metric keys
``'uno_c'`` (primary, higher better), ``'harrell_c'`` (higher better),
``'ibs'`` (lower better)):

``task``, ``n_cases``, ``n_events`` (all cases), ``n_folds``, ``seeds``,
``seeds_used``, ``n_cases_tested`` and ``n_events_tested`` (union of test
folds), ``eligibility`` (dict: ``label`` from ``survival_eligibility`` on
``n_events_tested`` + ``n_events`` + thresholds), ``metrics_convention``
(``'sksurv'``), ``metrics_backend`` (dict: name, label, version, max_abs_diff,
n_checked, fallbacks), ``documented_deviations``, ``n_bootstrap``.

``per_fold``: list of rows, one per (seed, fold, representation, metric):
``task, seed, fold, representation, metric, value, status ('ok'|'skipped'),
reason, tau_eff, alpha, cox_converged, n_train, n_test, n_train_events,
n_test_events``. A fold that is skipped as a whole (protocol rule) has NO
per_fold rows and appears in ``skipped``.

``pooled``: rows ``task, representation, metric, mean_over_seeds,
sd_across_seeds, per_seed (list), n_seeds, n_cases_covered, n_events_covered``.
Pooled out-of-fold value per seed: risks are rank-normalised WITHIN each fold
to [0, 1]; a case held out in several folds gets the MEAN of its normalised
ranks (and mean IPCW weight / mean integrated Brier contribution); IPCW
quantities come from the censoring model of the case's own train fold.
Metric: exactly ``pooled_paired_bootstrap`` on the original data.

``mean_over_folds``: rows ``task, representation, metric, mean, sd_across_folds,
n_values, n_folds_used, n_folds_attempted`` (over all usable (seed, fold)).

``paired_deltas``: rows ``task, metric, metric_tier, mean_full, mean_eaf,
delta_mean`` (= EAF - Full), ``delta_direction`` ('higher_is_better' /
'lower_is_better'), ``delta_favours_eaf`` (IBS: negative delta favours EAF),
``ci_low, ci_high`` (percentile, ``ci_level``), ``ci_level, n_bootstrap,
n_bootstrap_valid, n_bootstrap_invalid, invalid_reasons`` (JSON dict, reasons:
zero_events_in_resample, no_comparable_pairs,
no_ipcw_pairs_degenerate_censoring, ibs_not_computable, non_finite_value),
``n_seeds, n_cases_covered``. ONE case resample per replicate is shared by
Full, EAF and all seeds; the replicate delta is the mean over seeds; the
per-fold censoring model / tau are fixed (not re-estimated on the resample).
If the bootstrap is disabled or no seed is usable the CI is NaN.

``oof_risks``: rows ``task, case_id, seed, fold, representation, risk (raw
linear predictor), risk_rank_in_fold, alpha`` for every held-out case in every
usable fold.

``skipped``: machine-readable rows ``task, scope ('task'|'seed'|'fold'|
'metric'), seed, fold, representation, metric, reason, detail``. Reasons:
``excluded_low_events`` (task, unless ``run_excluded``), ``no_usable_seed``,
``seed_insufficient_usable_folds``, ``train_events_below_min``,
``test_events_below_min``, ``degenerate_censoring_train``,
``empty_test_fold``, ``ibs_test_events_in_window_below_min`` (IBS only),
``no_comparable_pairs`` / ``no_ipcw_pairs`` (a C-index only). The protocol is
never modified dynamically: a fold failing a rule is skipped, not repaired.

``run_excluded=True`` runs tasks labelled ``excluded`` anyway (default: they
return only the ``skipped`` row ``excluded_low_events``). ``return_internals=True``
adds the non-JSON keys ``_bootstrap`` and ``_bootstrap_weights``. The result is
otherwise JSON-serialisable except numpy scalars in ``case_id`` (str already).

``split_audit``: rows per (seed, fold) with sizes, event counts, patient
overlap (must be 0), ``full_eaf_same_folds`` (True by construction, checked),
``skipped`` / ``skip_reason``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from src.wsi_pipeline import tcga_survival as ts
from src.wsi_pipeline import tcga_survival_protocol as sp
from src.wsi_pipeline.repeated_cv_bootstrap import draw_patient_weights

REPS = sp.REPS
METRICS = sp.METRICS
SKIP_EXCLUDED = "excluded_low_events"


class PathoBenchSurvivalError(sp.SurvivalProtocolError):
    pass


def survival_eligibility(n_events: int, config: sp.SurvivalConfig | None = None) -> str:
    """'excluded' (<20 events) / 'secondary_low_power' (20-39) / 'primary' (>=40); thresholds from config."""
    cfg = config or sp.load_survival_config()
    return sp.classify_event_eligibility(int(n_events), cfg)


def _validate_inputs(feats_full, feats_eaf, times, events, case_ids, folds):
    Xf = np.asarray(feats_full, dtype=float)
    Xe = np.asarray(feats_eaf, dtype=float)
    t = np.asarray(times, dtype=float)
    e = np.asarray(events).astype(int)
    ids = [str(c) for c in case_ids]
    n = len(ids)
    if len(set(ids)) != n:
        raise sp.PairingError("duplicate case ids: pass ONE row per case (pool slides per case before calling)")
    if Xf.ndim != 2 or Xe.ndim != 2 or Xf.shape[0] != n or Xe.shape[0] != n or t.shape != (n,) or e.shape != (n,):
        raise sp.PairingError("features/times/events/case_ids not aligned")
    if not np.all(np.isfinite(t)) or (t <= 0).any():
        raise PathoBenchSurvivalError("times must be finite and > 0")
    if not set(np.unique(e)) <= {0, 1}:
        raise PathoBenchSurvivalError("events must be 0/1")
    if not (np.all(np.isfinite(Xf)) and np.all(np.isfinite(Xe))):
        raise PathoBenchSurvivalError("non-finite features")
    fl = []
    for k, (tr, te) in enumerate(folds):
        tr, te = np.asarray(tr, dtype=int), np.asarray(te, dtype=int)
        if len(tr) and (tr.min() < 0 or tr.max() >= n) or len(te) and (te.min() < 0 or te.max() >= n):
            raise PathoBenchSurvivalError(f"fold {k}: index out of range")
        sp.assert_no_overlap(np.asarray(ids, dtype=object)[tr], np.asarray(ids, dtype=object)[te], f"fold {k}")
        fl.append((tr, te))
    if not fl:
        raise PathoBenchSurvivalError("no folds")
    return Xf, Xe, t, e, ids, fl


def _skip(task, scope, reason, detail="", seed=None, fold=None, representation="", metric=""):
    return {"task": task, "scope": scope, "seed": seed, "fold": fold, "representation": representation, "metric": metric,
            "reason": reason, "detail": detail}


def run_survival_task(task: str, feats_full, feats_eaf, times, events, case_ids, folds, *, seeds: Sequence[int],
                      n_bootstrap: int | None = None, config: sp.SurvivalConfig | None = None,
                      backend: sp.MetricsBackend | None = None, run_excluded: bool = False,
                      return_internals: bool = False) -> dict:
    cfg = config or sp.load_survival_config()
    backend = backend or sp.MetricsBackend("numpy")
    nb = cfg.n_bootstrap if n_bootstrap is None else int(n_bootstrap)
    seeds = [int(s) for s in seeds]
    Xf, Xe, time, event, ids, folds = _validate_inputs(feats_full, feats_eaf, times, events, case_ids, folds)
    Xs = {"full": Xf, "eaf": Xe}
    n, K = len(ids), len(folds)
    tested = np.zeros(n, bool)
    for _, te in folds:
        tested[te] = True
    n_ev_tested = int(event[tested].sum())
    label = survival_eligibility(n_ev_tested, cfg)
    result: dict = {
        "task": task, "n_cases": n, "n_events": int(event.sum()), "n_folds": K, "seeds": seeds, "seeds_used": [],
        "n_cases_tested": int(tested.sum()), "n_events_tested": n_ev_tested,
        "eligibility": {"label": label, "n_events_tested": n_ev_tested, "min_events_excluded": cfg.min_events_excluded,
                        "min_events_primary": cfg.min_events_primary},
        "metrics_convention": ts.DEFAULT_CONVENTION, "metrics_backend": {}, "documented_deviations": list(ts.DOCUMENTED_DEVIATIONS),
        "n_bootstrap": nb, "per_fold": [], "pooled": [], "mean_over_folds": [], "paired_deltas": [], "oof_risks": [],
        "skipped": [], "split_audit": [],
    }

    def finish():
        result["metrics_backend"] = {"name": backend.name, "label": backend.label, "version": backend.version,
                                     "max_abs_diff": backend.max_abs_diff, "n_checked": backend.n_checked, "fallbacks": list(backend.fallbacks)}
        return result

    if label == "excluded" and not run_excluded:
        result["skipped"].append(_skip(task, "task", SKIP_EXCLUDED, f"{n_ev_tested} events among tested cases < {cfg.min_events_excluded}"))
        return finish()

    fold_values: dict[tuple[str, str], list[float]] = {(r, m): [] for r in REPS for m in METRICS}
    fold_attempted = 0
    oofs: list[sp.SeedOOF] = []
    P = np.asarray(ids, dtype=object)
    for seed in seeds:
        status = {}
        for k, (tr, te) in enumerate(folds):
            if len(te) == 0:
                status[k] = ("empty_test_fold", "0 test cases")
            else:
                status[k] = sp.fold_status(time[tr], event[tr], event[te], cfg)
        n_usable = sum(1 for v in status.values() if not v[0])
        seed_ok = n_usable >= cfg.min_usable_folds_per_seed
        if not seed_ok:
            result["skipped"].append(_skip(task, "seed", "seed_insufficient_usable_folds",
                                           f"{n_usable} < {cfg.min_usable_folds_per_seed}", seed=seed))
        cnt = np.zeros(n)              # number of usable folds in which a case was held out
        icnt = np.zeros(n)             # ... with IBS computable
        oof = sp.SeedOOF(seed, np.zeros(n, bool), {r: np.zeros(n) for r in REPS}, np.zeros(n), np.zeros(n, bool), {r: np.zeros(n) for r in REPS})
        for k, (tr, te) in enumerate(folds):
            code, detail = status[k]
            skipped = bool(code or not seed_ok)
            result["split_audit"].append({
                "task": task, "seed": seed, "fold": k, "n_train_cases": len(tr), "n_test_cases": len(te),
                "n_train_events": int(event[tr].sum()), "n_test_events": int(event[te].sum()), "case_overlap": 0,
                "full_eaf_same_folds": True, "skipped": skipped, "skip_reason": code or ("seed_excluded" if not seed_ok else ""),
                "skip_detail": detail})
            if code:
                result["skipped"].append(_skip(task, "fold", code, detail, seed=seed, fold=k))
            if skipped:
                continue
            fold_attempted += 1
            ttr, etr, tte, ete = time[tr], event[tr], time[te], event[te]
            km = ts.km_censoring_distribution(ttr, etr.astype(bool))
            tau_q = float(np.quantile(ttr, cfg.tau_quantile))
            tau_eff = ts.effective_tau(km, tau_q, cfg.g_floor)
            grid, _, _, _ = sp.ibs_grid_from_train(ttr, etr, cfg)
            n_win = int(np.count_nonzero(ete.astype(bool) & (tte >= grid[0]) & (tte <= grid[-1])))
            ibs_reason = "" if n_win >= cfg.ibs_min_test_events_in_window else \
                f"{n_win} < {cfg.ibs_min_test_events_in_window}"
            cnt[te] += 1
            oof.covered[te] = True
            oof.uno_w[te] += ts._uno_weights(tte, ete.astype(bool), km, tau_eff, cfg.g_floor)
            if not ibs_reason:
                icnt[te] += 1
                oof.ibs_covered[te] = True
            for rep in REPS:
                fit = sp.fit_fold(Xs[rep][tr], ttr, etr, Xs[rep][te], cfg, inner_seed=seed + k)
                rank = sp.within_fold_rank(fit.risk)
                oof.rank[rep][te] += rank
                h, u = backend.per_fold(ttr, etr, tte, ete, fit.risk, tau_q, cfg.g_floor)
                common = {"task": task, "seed": seed, "fold": k, "representation": rep, "tau_eff": tau_eff, "alpha": fit.alpha,
                          "cox_converged": fit.converged, "n_train": len(tr), "n_test": len(te),
                          "n_train_events": int(etr.sum()), "n_test_events": int(ete.sum())}
                for i, ix in enumerate(te):
                    result["oof_risks"].append({"task": task, "case_id": P[ix], "seed": seed, "fold": k, "representation": rep,
                                                "risk": float(fit.risk[i]), "risk_rank_in_fold": float(rank[i]), "alpha": fit.alpha})
                for m, v in (("harrell_c", h), ("uno_c", u)):
                    ok = bool(np.isfinite(v))
                    why = "" if ok else ("no_comparable_pairs" if m == "harrell_c" else "no_ipcw_pairs")
                    result["per_fold"].append({**common, "metric": m, "value": float(v), "status": "ok" if ok else "skipped", "reason": why})
                    if ok:
                        fold_values[(rep, m)].append(float(v))
                    else:
                        result["skipped"].append(_skip(task, "metric", why, "", seed=seed, fold=k, representation=rep, metric=m))
                if ibs_reason:
                    result["per_fold"].append({**common, "metric": "ibs", "value": float("nan"), "status": "skipped",
                                               "reason": "ibs_test_events_in_window_below_min"})
                    result["skipped"].append(_skip(task, "metric", "ibs_test_events_in_window_below_min", ibs_reason,
                                                   seed=seed, fold=k, representation=rep, metric="ibs"))
                else:
                    terms = sp.brier_contributions(ttr, etr.astype(bool), tte, ete.astype(bool), fit.surv_fn(grid), grid)
                    contrib = sp.integrate_rows(terms, grid)
                    oof.ibs_contrib[rep][te] += contrib
                    result["per_fold"].append({**common, "metric": "ibs", "value": float(contrib.mean()), "status": "ok", "reason": ""})
                    fold_values[(rep, "ibs")].append(float(contrib.mean()))
        if seed_ok:
            with np.errstate(invalid="ignore", divide="ignore"):
                for rep in REPS:
                    oof.rank[rep] = np.where(cnt > 0, oof.rank[rep] / np.maximum(cnt, 1), np.nan)
                    oof.ibs_contrib[rep] = np.where(icnt > 0, oof.ibs_contrib[rep] / np.maximum(icnt, 1), np.nan)
                oof.uno_w = np.where(cnt > 0, oof.uno_w / np.maximum(cnt, 1), 0.0)
            oofs.append(oof)
            result["seeds_used"].append(seed)

    if not oofs:
        result["skipped"].append(_skip(task, "task", "no_usable_seed", "no seed had enough usable folds"))
        return finish()

    M = draw_patient_weights(n, nb, sp.bootstrap_rng(cfg, task, "survival")) if nb > 0 else np.zeros((0, n))
    pb = sp.pooled_paired_bootstrap(time, event, oofs, M)
    cov = np.any([o.covered for o in oofs], axis=0)
    n_cov, n_ev_cov = int(cov.sum()), int(event[cov].sum())
    for m in METRICS:
        for rep in REPS:
            v = pb.point[m][rep]
            result["pooled"].append({
                "task": task, "representation": rep, "metric": m, "mean_over_seeds": float(np.nanmean(v)),
                "sd_across_seeds": float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else float("nan"),
                "per_seed": [float(x) for x in v], "n_seeds": len(oofs), "n_cases_covered": n_cov, "n_events_covered": n_ev_cov})
            vals = np.asarray(fold_values[(rep, m)], dtype=float)
            result["mean_over_folds"].append({
                "task": task, "representation": rep, "metric": m, "mean": float(vals.mean()) if len(vals) else float("nan"),
                "sd_across_folds": float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"), "n_values": len(vals),
                "n_folds_used": len(vals), "n_folds_attempted": fold_attempted})
        s = sp.summarise_delta(pb, m, cfg.ci_level)
        result["paired_deltas"].append({
            "task": task, "metric": m, "metric_tier": sp.METRIC_TIER[m], "mean_full": s["mean_full"], "mean_eaf": s["mean_eaf"],
            "delta_mean": s["delta_mean"], "delta_direction": sp.METRIC_DIRECTION[m],
            "delta_favours_eaf": sp.delta_favours_eaf(m, s["delta_mean"]), "ci_low": s["ci_low"], "ci_high": s["ci_high"],
            "ci_level": cfg.ci_level, "n_bootstrap": nb, "n_bootstrap_valid": s["n_bootstrap_valid"],
            "n_bootstrap_invalid": s["n_bootstrap_invalid"], "invalid_reasons": s["invalid_reasons"],
            "n_seeds": len(oofs), "n_cases_covered": n_cov})
    if return_internals:                 # in-memory only (NOT JSON serialisable)
        result["_bootstrap"] = pb        # PooledBootstrap (point / boot / reasons per metric x rep x seed)
        result["_bootstrap_weights"] = M  # (B, n) shared case multiplicities: identical for Full and EAF
    return finish()
