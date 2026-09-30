"""Prediction preservation between Full and EAF held-out predictions (CPU only, numpy/pandas, no torch).

Uses ONLY the stored ``predictions.csv`` of a finished PathoBench panel run: per-sample scores are rebuilt exactly as the
panel evaluator does (``pathobench_hardening.load_task_data``: mean over the folds a sample was tested in, i.e. the pooled
out-of-fold score for k-fold tasks and the per-case mean over held-out folds for Monte-Carlo tasks; multiclass score = the
';'-joined probability vector). Every scalar is computed through ONE weighted code path ``PairAnalyzer.stats(W)``: the point
estimate uses W = 1, the case-clustered bootstrap uses multiplicity weights drawn with the panel's own RNG scheme (one draw
shared by Full and EAF), so the delta-AUROC replicates coincide with the panel's.

Conventions: delta = EAF - Full. Binary score = P(class 1) (class 1 = last sorted class), decision = score >= 0.5.
Binary margin m = (2y-1)(s-0.5); multiclass margin m = p_true - max_{c != true} p_c; margin shift = m_EAF - m_Full.
Multiclass correlations are computed per class on P(class c) and macro-averaged (plus correlation of the max probability).
Net inversion fraction = P(pair correct in Full & wrong in EAF) - P(pair wrong in Full & correct in EAF) over
(positive, negative) pairs (multiclass: one-vs-rest per class, macro-averaged); with no ties
AUROC_Full - AUROC_EAF equals it exactly, ties are accounted for by the tie-adjusted identity that is asserted.
"""
from __future__ import annotations

from src.wsi_pipeline.cpu_only import enforce_cpu_only

enforce_cpu_only()

import hashlib
import json
import subprocess
import sys
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.wsi_pipeline import pathobench_hardening as ph
from src.wsi_pipeline import pathobench_panel as pp
from src.wsi_pipeline.repeated_cv_bootstrap import draw_patient_weights

REPO_ROOT = Path(__file__).resolve().parents[2]
REPS = ("full", "eaf_keep15")
FROZEN_TASKS = ("bracs/slidelevel_coarse", "bracs/slidelevel_fine", "mut_het_rcc/BAP1_mutation", "mut_het_rcc/PBRM1_mutation",
                "mut_het_rcc/SETD2_mutation", "ucla_lung/progression_regression")
RESULT_SUBPATH = Path("results") / "analysis" / "prediction_preservation"
MULTICLASS_TOL = 5e-4
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
CSV_COLUMNS = ["task", "family", "task_type", "n_cases", "n_samples", "metric", "value", "ci_low", "ci_high", "note"]
SHIFT_COLUMNS = ["task", "case_id", "sample_id", "y_true", "s_full", "s_eaf", "abs_shift", "margin_full", "margin_eaf", "margin_shift",
                 "pred_full", "pred_eaf", "changed"]
# descriptive thresholds used ONLY to pick a wording template (not a statistical test)
DESC_AUROC_LOSS = -0.01
DESC_BA_SIMILAR = 0.02
DESC_CHANGED_SIMILAR = 0.10


class PreservationError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ data
@dataclass
class PairData:
    task_id: str
    classes: list
    y: np.ndarray            # class index (n,)
    Pf: np.ndarray           # (n, K) Full probabilities
    Pe: np.ndarray           # (n, K) EAF probabilities
    cases: np.ndarray
    sample_ids: np.ndarray

    @property
    def K(self) -> int:
        return len(self.classes)

    @property
    def n(self) -> int:
        return len(self.y)


def load_pair_data(pred: pd.DataFrame, dataset: str, task: str, reps: Sequence[str] = REPS) -> PairData:
    td = ph.load_task_data(pred, dataset, task, tuple(reps))
    g = pred[(pred["dataset"].astype(str) == dataset) & (pred["task"].astype(str) == task)]
    sids = np.array(sorted(set(g["sample_id"].astype(str))))
    if len(sids) != len(td.y):
        raise PreservationError(f"{td.task_id}: sample-id count {len(sids)} != reconstructed {len(td.y)}")
    first = g.drop_duplicates("sample_id").set_index(g.drop_duplicates("sample_id")["sample_id"].astype(str)).loc[sids]
    if not np.array_equal(first["case_id"].astype(str).to_numpy(), td.cases):
        raise PreservationError(f"{td.task_id}: case ids misaligned with reconstructed scores")
    classes = pp.sort_classes([str(v) for v in g["y_true"].unique()])
    P = td.proba
    return PairData(td.task_id, classes, td.y, P[reps[0]], P[reps[1]], td.cases, sids)


def _midrank_matrix(s: np.ndarray) -> np.ndarray:
    """L[j, i] = 1[s_j < s_i] + 0.5 1[s_j == s_i]; a weighted midrank is (W @ L)[i] + 0.5."""
    return (s[:, None] < s[None, :]).astype(float) + 0.5 * (s[:, None] == s[None, :])


def _margin(P: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    if K == 2:
        return (2.0 * y - 1.0) * (P[:, 1] - 0.5)
    ptrue = P[np.arange(len(y)), y]
    other = P.copy()
    other[np.arange(len(y)), y] = -np.inf
    return ptrue - other.max(1)


def _decision(P: np.ndarray, K: int, threshold: float = 0.5) -> np.ndarray:
    return (P[:, 1] >= threshold).astype(int) if K == 2 else P.argmax(1)


# ------------------------------------------------------------------------------------------------ analyzer
class PairAnalyzer:
    """All statistics as functions of case-multiplicity weights W (B, n)."""

    def __init__(self, d: PairData, threshold: float = 0.5):
        self.d, K, y = d, d.K, d.y
        self.K, self.y, self.n = K, y, d.n
        self.chan = [1] if K == 2 else list(range(K))
        self.pred_f, self.pred_e = _decision(d.Pf, K, threshold), _decision(d.Pe, K, threshold)
        self.m_f, self.m_e = _margin(d.Pf, y, K), _margin(d.Pe, y, K)
        self.dm = self.m_e - self.m_f
        self.abs_shift = np.abs(d.Pe[:, 1] - d.Pf[:, 1]) if K == 2 else 0.5 * np.abs(d.Pe - d.Pf).sum(1)
        self.onehot = np.stack([(y == c).astype(float) for c in range(K)], axis=1)
        corr = [(d.Pf[:, c], d.Pe[:, c]) for c in self.chan]
        if K > 2:
            corr.append((d.Pf.max(1), d.Pe.max(1)))
        self.corr = [(a, b, _midrank_matrix(a), _midrank_matrix(b)) for a, b in corr]
        self.pairs, self.disc = [], []
        for c in self.chan:
            a, b = d.Pf[:, c], d.Pe[:, c]
            pos, neg = np.flatnonzero(y == c), np.flatnonzero(y != c)
            ff = np.where(a[pos][:, None] > a[neg][None, :], 1.0, np.where(a[pos][:, None] == a[neg][None, :], 0.5, 0.0))
            ee = np.where(b[pos][:, None] > b[neg][None, :], 1.0, np.where(b[pos][:, None] == b[neg][None, :], 0.5, 0.0))
            self.pairs.append((pos, neg, ff, ee, ((ff == 1) & (ee == 0)).astype(float), ((ff == 0) & (ee == 1)).astype(float)))
            self.disc.append(((a[:, None] - a[None, :]) * (b[:, None] - b[None, :]) < 0).astype(float))

    # -- weighted helpers
    @staticmethod
    def _pearson(W, sw, x, y):
        def wm(v):
            return (W @ v if v.ndim == 1 else (W * v).sum(1)) / sw
        mx, my = wm(x), wm(y)
        cov = wm(x * y) - mx * my
        vx, vy = wm(x * x) - mx * mx, wm(y * y) - my * my
        with np.errstate(divide="ignore", invalid="ignore"):
            return cov / np.sqrt(vx * vy)

    def stats(self, W: np.ndarray) -> dict[str, np.ndarray]:
        W = np.atleast_2d(np.asarray(W, dtype=float))
        sw = W.sum(1)
        K, out = self.K, {}
        with np.errstate(divide="ignore", invalid="ignore"):
            cw = W @ self.onehot
            valid = (cw > 0).all(1)
            pear, spear = [], []
            for a, b, La, Lb in self.corr:
                pear.append(self._pearson(W, sw, a, b))
                spear.append(self._wrank_pearson(W, sw, La, Lb))
            if K == 2:
                out["pearson"], out["spearman"] = pear[0], spear[0]
            else:
                out["pearson_macro_over_classes"] = np.mean(pear[:-1], axis=0)
                out["spearman_macro_over_classes"] = np.mean(spear[:-1], axis=0)
                out["pearson_maxprob"], out["spearman_maxprob"] = pear[-1], spear[-1]
            wm = lambda x: W @ x / sw  # noqa: E731
            out["mean_abs_shift"] = wm(self.abs_shift)
            out["mean_margin_full"], out["mean_margin_eaf"] = wm(self.m_f), wm(self.m_e)
            out["mean_margin_shift"] = wm(self.dm)
            out["frac_margin_shift_pos"], out["frac_margin_shift_neg"] = wm((self.dm > 0).astype(float)), wm((self.dm < 0).astype(float))
            cf, ce = self.pred_f == self.y, self.pred_e == self.y
            ch = self.pred_f != self.pred_e
            out["frac_changed"] = wm(ch.astype(float))
            out["frac_correct_to_wrong"] = wm((ch & cf).astype(float))
            out["frac_wrong_to_correct"] = wm((ch & ce).astype(float))
            out["frac_wrong_to_wrong"] = wm((ch & ~cf & ~ce).astype(float))
            out["accuracy_full"], out["accuracy_eaf"] = wm(cf.astype(float)), wm(ce.astype(float))
            out["accuracy_delta"] = out["accuracy_eaf"] - out["accuracy_full"]
            for tag, pr in (("full", self.pred_f), ("eaf", self.pred_e)):
                tp = np.stack([W @ ((self.y == c) & (pr == c)).astype(float) for c in range(K)], axis=1)
                out[f"balanced_accuracy_{tag}"] = (tp / cw).mean(1)
            out["balanced_accuracy_delta"] = out["balanced_accuracy_eaf"] - out["balanced_accuracy_full"]
            acc = {k: [] for k in ("af", "ae", "cw", "wc", "disc")}
            for (pos, neg, ff, ee, c10, c01), D in zip(self.pairs, self.disc):
                Wp, Wn = W[:, pos], W[:, neg]
                den = Wp.sum(1) * Wn.sum(1)
                for key, M in (("af", ff), ("ae", ee), ("cw", c10), ("wc", c01)):
                    acc[key].append(((Wp @ M) * Wn).sum(1) / den)
                acc["disc"].append(((W @ D) * W).sum(1) / (sw ** 2 - (W ** 2).sum(1)))
            m = {k: np.mean(v, axis=0) for k, v in acc.items()}
            aname = "auroc" if K == 2 else "macro_auroc_ovr"
            out[f"{aname}_full"], out[f"{aname}_eaf"] = m["af"], m["ae"]
            out[f"{aname}_delta"] = m["ae"] - m["af"]
            out["frac_pairs_full_correct_eaf_wrong"], out["frac_pairs_full_wrong_eaf_correct"] = m["cw"], m["wc"]
            out["net_inversion_fraction"] = m["cw"] - m["wc"]
            out["discordant_pair_fraction"] = m["disc"]
        for k in out:
            out[k] = np.where(valid, out[k], np.nan)
        return out

    def _wrank_pearson(self, W, sw, La, Lb):
        return self._pearson(W, sw, W @ La + 0.5, W @ Lb + 0.5)

    # -- point-only extras
    def quantiles(self) -> dict[str, float]:
        out = {}
        for name, x in (("abs_shift", self.abs_shift), ("margin_shift", self.dm)):
            for q in QUANTILES:
                out[f"{name}_q{int(round(q * 100)):02d}"] = float(np.quantile(x, q))
        out["abs_shift_median"] = out["abs_shift_q50"]
        out["margin_shift_median"] = out["margin_shift_q50"]
        return out

    def identity(self) -> dict[str, float]:
        """AUROC_Full - AUROC_EAF = (P10 - P01) + 0.5 (P1h - Ph1 + Ph0 - P0h), h = tie. Returns macro-averaged terms."""
        rows = []
        for (pos, neg, ff, ee, c10, c01) in self.pairs:
            diff = float((ff - ee).mean())
            net = float(c10.mean() - c01.mean())
            adj = 0.5 * (((ff == 1) & (ee == .5)).mean() - ((ff == .5) & (ee == 1)).mean()
                         + ((ff == .5) & (ee == 0)).mean() - ((ff == 0) & (ee == .5)).mean())
            rows.append((diff, net, float(adj), float((ff == .5).mean()), float((ee == .5).mean())))
        r = np.mean(rows, axis=0)
        return {"auroc_full_minus_eaf": r[0], "net_inversion": r[1], "tie_adjustment": r[2], "tie_frac_full": r[3], "tie_frac_eaf": r[4],
                "residual": float(np.max([abs(a - b - c) for a, b, c, _, _ in rows]))}


def assert_identity(an: PairAnalyzer, atol: float = 1e-12) -> dict[str, float]:
    ident = an.identity()
    if ident["residual"] > atol:
        raise PreservationError(f"{an.d.task_id}: AUROC-difference identity violated (residual {ident['residual']:.3e})")
    pt = an.stats(np.ones((1, an.n)))
    key = "auroc" if an.K == 2 else "macro_auroc_ovr"
    if abs((pt[f"{key}_full"][0] - pt[f"{key}_eaf"][0]) - ident["auroc_full_minus_eaf"]) > 1e-9:
        raise PreservationError(f"{an.d.task_id}: pair-state AUROC difference != weighted-path AUROC difference")
    return ident


# ------------------------------------------------------------------------------------------------ bootstrap
def bootstrap(an: PairAnalyzer, *, n_bootstrap: int, seed: int, chunk: int = 500) -> dict[str, np.ndarray]:
    """Case-clustered bootstrap: resample CASES (all their samples follow), same RNG / chunking as the panel evaluator
    (SeedSequence([seed, crc32(task_id)])). ONE draw is used for Full and EAF (every metric is a joint function of both).
    Invalid replicates (a class lost) are NaN, never dropped here."""
    uniq, pidx = np.unique(an.d.cases.astype(str), return_inverse=True)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(an.d.task_id.encode())]))
    acc: dict[str, list] = {}
    for lo in range(0, n_bootstrap, chunk):
        B = min(chunk, n_bootstrap - lo)
        W = draw_patient_weights(len(uniq), B, rng)[:, pidx]
        for k, v in an.stats(W).items():
            acc.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in acc.items()}


def percentile_ci(x: np.ndarray) -> tuple[float, float, int]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), 0
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi), int(len(x))


# ------------------------------------------------------------------------------------------------ reproduction checks
def check_reproduction(an: PairAnalyzer, task_results: pd.DataFrame, paired: pd.DataFrame, dataset: str, task: str,
                       boot: dict[str, np.ndarray] | None = None, tol: float | None = None) -> dict:
    """Binary: tolerance 1e-6 (stored scores are full-precision). Multiclass: the stored ';'-joined vectors are rounded to 8
    significant digits (evaluator writes f"{v:.8g}"), which creates ties among saturated probabilities, so the tolerance is
    MULTICLASS_TOL (same as pathobench_hardening's repro_atol_multiclass); the observed max difference is recorded."""
    if tol is None:
        tol = 1e-6 if an.K == 2 else MULTICLASS_TOL
    key = "auroc" if an.K == 2 else "macro_auroc_ovr"
    pt = an.stats(np.ones((1, an.n)))
    tr = task_results[(task_results["dataset"].astype(str) == dataset) & (task_results["task"].astype(str) == task)]
    pdl = paired[(paired["dataset"].astype(str) == dataset) & (paired["task"].astype(str) == task)]
    res = {}
    for metric, mine_f, mine_e in ((key, pt[f"{key}_full"][0], pt[f"{key}_eaf"][0]),
                                   ("balanced_accuracy", pt["balanced_accuracy_full"][0], pt["balanced_accuracy_eaf"][0])):
        for rep, mine in ((REPS[0], mine_f), (REPS[1], mine_e)):
            row = tr[(tr["representation"] == rep) & (tr["metric"] == metric)]
            if len(row) != 1:
                raise PreservationError(f"{dataset}/{task}: task_results has {len(row)} rows for {rep}/{metric}")
            ref = float(row["value_pooled"].iloc[0])
            res["max_abs_point_diff"] = max(res.get("max_abs_point_diff", 0.0), abs(ref - mine))
            if not abs(ref - mine) <= tol:
                raise PreservationError(f"{dataset}/{task} {rep} {metric}: reconstructed {mine!r} != task_results {ref!r}")
        prow = pdl[pdl["metric"] == metric]
        if len(prow) != 1:
            raise PreservationError(f"{dataset}/{task}: paired_deltas has {len(prow)} rows for {metric}")
        ref_d, mine_d = float(prow["delta"].iloc[0]), float(mine_e - mine_f)
        if not abs(ref_d - mine_d) <= tol:
            raise PreservationError(f"{dataset}/{task} {metric}: reconstructed delta {mine_d!r} != paired_deltas {ref_d!r}")
        res[f"{metric}_delta_diff"] = abs(ref_d - mine_d)
        res["tolerance"] = tol
    res["auroc_reproduced"] = True
    if boot is not None:
        lo, hi, nv = percentile_ci(boot[f"{key}_delta"])
        prow = pdl[pdl["metric"] == key]
        rl, rh = float(prow["ci_low"].iloc[0]), float(prow["ci_high"].iloc[0])
        res["ci_replay_matches_panel"] = bool(abs(lo - rl) <= tol and abs(hi - rh) <= tol)
        res["ci_replay"] = [lo, hi]
        res["ci_panel"] = [rl, rh]
        res["n_valid_replay"] = nv
    return res


# ------------------------------------------------------------------------------------------------ description
def describe(task_id: str, v: dict) -> tuple[str, str]:
    """Plain-language DESCRIPTIVE reading from the point values (thresholds pick a template only; no test, no causal claim)."""
    dA = v["auroc_delta"] if "auroc_delta" in v else v["macro_auroc_ovr_delta"]
    dB, ch, net = v["balanced_accuracy_delta"], v["frac_changed"], v["net_inversion_fraction"]
    if dA <= DESC_AUROC_LOSS:
        if abs(dB) <= DESC_BA_SIMILAR and ch <= DESC_CHANGED_SIMILAR:
            label = "ranking_loss_decisions_similar"
        else:
            label = "ranking_loss_with_decision_change"
    elif dA >= -DESC_AUROC_LOSS:
        label = "ranking_gain"
    else:
        label = "ranking_unchanged"
    head = {"ranking_loss_decisions_similar": "AUROC is lower with EAF while the thresholded decisions stay close to Full's",
            "ranking_loss_with_decision_change": "AUROC is lower with EAF and the thresholded decisions also move appreciably",
            "ranking_gain": "AUROC is higher with EAF",
            "ranking_unchanged": "AUROC is essentially unchanged"}[label]
    corr = v.get("spearman", v.get("spearman_macro_over_classes"))
    text = (f"{task_id}: {head}. {'AUROC' if 'auroc_delta' in v else 'macro OvR AUROC'} change {dA:+.4f} (EAF-Full), balanced-accuracy change {dB:+.4f}; {ch * 100:.1f}% of samples change "
            f"predicted class ({v['frac_correct_to_wrong'] * 100:.1f}% correct->wrong, {v['frac_wrong_to_correct'] * 100:.1f}% wrong->correct, "
            f"{v['frac_wrong_to_wrong'] * 100:.1f}% wrong->wrong); net pair-inversion fraction {net:+.4f} "
            f"({v['frac_pairs_full_correct_eaf_wrong'] * 100:.2f}% of pairs ordered correctly only by Full, "
            f"{v['frac_pairs_full_wrong_eaf_correct'] * 100:.2f}% only by EAF); Full-EAF Spearman {corr:.3f}; mean margin shift "
            f"{v['mean_margin_shift']:+.4f}. Descriptive only: no causal attribution and no test over tasks.")
    return label, text


# ------------------------------------------------------------------------------------------------ files
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def source_unchanged(before: dict, after: dict) -> bool:
    return before == after


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _fmt_score(P: np.ndarray, K: int) -> list:
    return [repr(float(p[1])) for p in P] if K == 2 else [";".join(f"{x:.8g}" for x in p) for p in P]


def per_case_frame(d: PairData, an: PairAnalyzer) -> pd.DataFrame:
    cl = np.array(d.classes)
    return pd.DataFrame({"task": d.task_id, "case_id": d.cases, "sample_id": d.sample_ids, "y_true": cl[d.y],
                         "s_full": _fmt_score(d.Pf, d.K), "s_eaf": _fmt_score(d.Pe, d.K), "abs_shift": an.abs_shift,
                         "margin_full": an.m_f, "margin_eaf": an.m_e, "margin_shift": an.dm, "pred_full": cl[an.pred_f],
                         "pred_eaf": cl[an.pred_e], "changed": (an.pred_f != an.pred_e).astype(int)})[SHIFT_COLUMNS]


def _note(metric: str, K: int) -> str:
    n = {"pearson": "Pearson of P(class 1), Full vs EAF", "spearman": "Spearman of P(class 1), Full vs EAF",
         "mean_abs_shift": "mean |s_EAF - s_Full|" if K == 2 else "mean total variation = mean L1(P_EAF,P_Full)/2",
         "net_inversion_fraction": "P(pair correct in Full & wrong in EAF) - P(reverse); >0 = Full orders more pairs correctly" + ("" if K == 2 else "; OvR macro"),
         "discordant_pair_fraction": "fraction of sample pairs ordered oppositely by Full and EAF (ties not discordant; self-pairs of duplicated bootstrap cases excluded)",
         "frac_changed": "predicted class differs (binary: threshold 0.5; multiclass: argmax)",
         "mean_margin_shift": "margin m_EAF - m_Full; >0 = EAF further on the correct side"}
    if K > 2:
        n.update({"pearson_macro_over_classes": "per-class Pearson of P(class c), macro-averaged",
                  "spearman_macro_over_classes": "per-class Spearman of P(class c), macro-averaged",
                  "pearson_maxprob": "Pearson of max class probability", "spearman_maxprob": "Spearman of max class probability"})
    if metric.endswith("_delta"):
        return "EAF - Full; " + n.get(metric, "")
    return n.get(metric, "")


# ------------------------------------------------------------------------------------------------ orchestration
def analyze_task(pred: pd.DataFrame, task_results: pd.DataFrame, paired: pd.DataFrame, task_id: str, *, n_bootstrap: int, seed: int,
                 tol: float | None = None, strict_ci: bool = True):
    dataset, task = task_id.split("/", 1)
    d = load_pair_data(pred, dataset, task)
    an = PairAnalyzer(d)
    ident = assert_identity(an)
    boot = bootstrap(an, n_bootstrap=n_bootstrap, seed=seed)
    repro = check_reproduction(an, task_results, paired, dataset, task, boot, tol)
    if strict_ci and not repro["ci_replay_matches_panel"]:
        raise PreservationError(f"{task_id}: bootstrap replay of the AUROC-delta CI {repro['ci_replay']} != panel {repro['ci_panel']}")
    point = {k: float(v[0]) for k, v in an.stats(np.ones((1, an.n))).items()}
    prow = paired[(paired["dataset"].astype(str) == dataset) & (paired["task"].astype(str) == task)].iloc[0]
    rows = []
    n_cases = int(len(set(d.cases)))
    for k, val in point.items():
        lo, hi, nv = percentile_ci(boot[k])
        rows.append({"task": task_id, "family": prow["family"], "task_type": prow["task_type"], "n_cases": n_cases, "n_samples": d.n,
                     "metric": k, "value": val, "ci_low": lo, "ci_high": hi,
                     "note": (_note(k, d.K) + "; " if _note(k, d.K) else "") + f"95% case-clustered percentile CI, {nv}/{n_bootstrap} valid replicates"})
    for k, val in {**an.quantiles(), "tie_frac_pairs_full": ident["tie_frac_full"], "tie_frac_pairs_eaf": ident["tie_frac_eaf"],
                   "auroc_identity_tie_adjustment": ident["tie_adjustment"], "auroc_identity_residual": ident["residual"]}.items():
        rows.append({"task": task_id, "family": prow["family"], "task_type": prow["task_type"], "n_cases": n_cases, "n_samples": d.n,
                     "metric": k, "value": float(val), "ci_low": float("nan"), "ci_high": float("nan"),
                     "note": "point estimate only (no CI)"})
    label, text = describe(task_id, point)
    summary = {"task": task_id, "family": prow["family"], "task_type": prow["task_type"], "n_cases": n_cases, "n_samples": d.n,
               "classes": d.classes, "point": point, "quantiles": an.quantiles(), "identity": ident, "reproduction": repro,
               "ci95": {k: list(percentile_ci(boot[k])[:2]) for k in point}, "reading_label": label, "reading": text}
    return rows, summary, per_case_frame(d, an)


def run(source_run: Path, out_base: Path, *, tasks: Sequence[str] = FROZEN_TASKS, n_bootstrap: int = 2000, seed: int = 42,
        timestamp: str | None = None, strict_ci: bool = True) -> Path:
    source_run, out_base = Path(source_run), Path(out_base)
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = out_base / ts
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        before = ph.sha256_tree(source_run)
        files = {f: sha256_file(source_run / f) for f in ("predictions.csv", "paired_deltas.csv", "task_results.csv")}
        pred = pd.read_csv(source_run / "predictions.csv", dtype=str)
        tr = pd.read_csv(source_run / "task_results.csv")
        pdl = pd.read_csv(source_run / "paired_deltas.csv")
        all_rows, summaries, frames = [], {}, []
        for t in tasks:
            rows, summ, fr = analyze_task(pred, tr, pdl, t, n_bootstrap=n_bootstrap, seed=seed, strict_ci=strict_ci)
            all_rows += rows
            summaries[t] = summ
            frames.append(fr)
        pd.DataFrame(all_rows)[CSV_COLUMNS].to_csv(out_dir / "prediction_preservation.csv", index=False)
        pd.concat(frames).to_csv(out_dir / "per_case_shifts.csv", index=False)
        (out_dir / "prediction_preservation_summary.json").write_text(json.dumps(
            {"convention": "delta = EAF - Full; descriptive only", "tasks": summaries}, indent=2, default=float))
        after = ph.sha256_tree(source_run)
        unchanged = source_unchanged(before, after)
        if not unchanged:
            raise PreservationError("source run changed during the analysis")
        (out_dir / "run_provenance.json").write_text(json.dumps(
            {"schema": "eaf.prediction_preservation_run.v1", "git_sha": git_sha(), "source_run": str(source_run),
             "source_sha256": files, "source_tree_sha256_before": before, "representations": list(REPS), "tasks": list(tasks),
             "n_bootstrap": n_bootstrap, "bootstrap_seed": seed, "bootstrap_rng": "SeedSequence([seed, crc32(task_id)]); panel scheme, chunk 500",
             "command": " ".join(sys.argv), "started_from_module": __name__}, indent=2))
        (out_dir / "RUN_COMPLETE.json").write_text(json.dumps(
            {"status": "complete", "completed_utc": utc_now(), "cpu_only": True, "gpu_used": False, "torch_imported": "torch" in sys.modules,
             "source_run_unchanged": True, "auroc_reproduced": all(s["reproduction"]["auroc_reproduced"] for s in summaries.values()),
             "ci_replay_matches_panel": all(s["reproduction"].get("ci_replay_matches_panel", False) for s in summaries.values()),
             "n_tasks": len(tasks), "out_dir": str(out_dir)}, indent=2))
    except BaseException as exc:  # noqa: BLE001
        (out_dir / "RUN_ABORTED.json").write_text(json.dumps({"status": "aborted", "aborted_utc": utc_now(), "error": repr(exc)}, indent=2))
        raise
    return out_dir
