"""Post-hoc hardening of the finished PathoBench panel run (CPU only, numpy/pandas, no torch).

Recomputes the SAME case-clustered shared-draw paired bootstrap of the frozen evaluator from predictions.csv,
keeping the replicates for bootstrap p-values, BH/Holm (secondary), effect sizes, retention and a mechanical
heterogeneity classification. Never modifies the source run.
"""
from __future__ import annotations

from src.wsi_pipeline.cpu_only import enforce_cpu_only

enforce_cpu_only()

import hashlib
import json
import tomllib
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.wsi_pipeline import pathobench_panel as pp
from src.wsi_pipeline.repeated_cv_bootstrap import draw_patient_weights, weighted_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "registry" / "pathobench_hardening.toml"
CONCLUSION = "PathoBench shows heterogeneous task-specific retention rather than a systematic performance collapse."
CLASSES = ("uncertain_wide_ci", "preserved", "modest_degradation", "large_degradation", "positive_delta", "large_positive_delta")


class HardeningError(RuntimeError):
    pass


def load_config(path: Path | None = None) -> dict:
    p = Path(path or DEFAULT_CONFIG)
    b = p.read_bytes()
    d = tomllib.loads(b.decode())
    d["_sha256"] = hashlib.sha256(b).hexdigest()
    return d


# ------------------------------------------------------------------------------- source integrity
def sha256_tree(root: Path) -> dict[str, str]:
    out = {}
    for f in sorted(Path(root).rglob("*")):
        if f.is_file():
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for blk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(blk)
            out[str(f.relative_to(root))] = h.hexdigest()
    return out


# ------------------------------------------------------------------------------- multiplicity
def bh_qvalues(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def holm_adjusted(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def bootstrap_pvalue(d: np.ndarray) -> float:
    """p = min(1, 2*min((#{d<=0}+1)/(B+1), (#{d>=0}+1)/(B+1))) over valid replicates (B = len(d))."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    B = len(d)
    if B == 0:
        return float("nan")
    le = (np.sum(d <= 0) + 1) / (B + 1)
    ge = (np.sum(d >= 0) + 1) / (B + 1)
    return float(min(1.0, 2 * min(le, ge)))


# ------------------------------------------------------------------------------- retention / classes
def retention(auc_full: float, auc_eaf: float, min_above: float = 0.10) -> tuple[float, str]:
    if not np.isfinite(auc_full) or not np.isfinite(auc_eaf):
        return float("nan"), "R_not_interpretable"
    if auc_full - 0.5 < min_above - 1e-12:
        return float("nan"), "R_not_interpretable:full_too_close_to_chance"
    return (auc_eaf - 0.5) / (auc_full - 0.5), "R_reported"


def retention_ci(a: np.ndarray, b: np.ndarray, min_above: float = 0.10) -> tuple[float, float, int, int]:
    """percentile CI of R* over replicates with AUROC_Full* - 0.5 >= min_above. -> lo, hi, n_used, n_dropped"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    fin = np.isfinite(a) & np.isfinite(b)
    ok = fin & (a - 0.5 >= min_above - 1e-12)
    n_drop = int(fin.sum() - ok.sum())
    if ok.sum() == 0:
        return float("nan"), float("nan"), 0, n_drop
    r = (b[ok] - 0.5) / (a[ok] - 0.5)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return float(lo), float(hi), int(ok.sum()), n_drop


def classify_heterogeneity(delta: float, lo: float, hi: float, narrow: float = 0.06, large: float = 0.10, tol: float = 1e-12) -> str:
    w = hi - lo
    if lo <= tol and hi >= -tol:
        return "uncertain_wide_ci" if w > narrow + tol else "preserved"
    if hi < -tol:
        return "large_degradation" if delta <= -large + tol else "modest_degradation"
    return "large_positive_delta" if delta >= large - tol else "positive_delta"


def rank_abs(delta: Sequence[float]) -> np.ndarray:
    return pd.Series(np.abs(np.asarray(delta, float))).rank(ascending=False, method="min").to_numpy().astype(int)


def cancellation(deltas: Sequence[float]) -> dict:
    d = np.asarray(deltas, float)
    s_abs, abs_s = float(np.abs(d).sum()), float(abs(d.sum()))
    return {"sum_abs_delta": s_abs, "abs_sum_delta": abs_s, "cancellation_gap": s_abs - abs_s,
            "cancellation_fraction": (s_abs - abs_s) / s_abs if s_abs > 0 else 0.0,
            "signed_effects_cancel": bool(len(d) > 1 and (d > 0).any() and (d < 0).any() and abs_s < 0.5 * s_abs)}


def conclusion_check(classes: Sequence[str], lo: Sequence[float], hi: Sequence[float]) -> dict:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    no_large = "large_degradation" not in set(classes)
    all_neg = bool(len(hi) and (hi < 0).all())
    all_pos = bool(len(lo) and (lo > 0).all())
    return {"no_large_degradation": no_large, "all_same_sign_ci_excluding_zero": all_neg or all_pos,
            "all_negative_excluding_zero": all_neg, "all_positive_excluding_zero": all_pos,
            "conclusion_supported": bool(no_large and not (all_neg or all_pos))}


# ------------------------------------------------------------------------------- bootstrap replay
@dataclass
class TaskData:
    task_id: str
    y: np.ndarray            # class index
    proba: dict[str, np.ndarray]   # rep -> (n, K)
    cases: np.ndarray
    K: int


def load_task_data(pred: pd.DataFrame, dataset: str, task: str, reps: tuple[str, str]) -> TaskData:
    """Rebuild pooled per-sample probabilities exactly as the evaluator (mean over the folds a sample was tested in)."""
    g = pred[(pred["dataset"].astype(str) == dataset) & (pred["task"].astype(str) == task)]
    if g.empty:
        raise HardeningError(f"no predictions for {dataset}/{task}")
    classes = pp.sort_classes([str(v) for v in g["y_true"].unique()])
    K = len(classes)
    cmap = {c: i for i, c in enumerate(classes)}
    out, ref = {}, None
    for rep in reps:
        r = g[g["representation"] == rep]
        if r.empty:
            raise HardeningError(f"{dataset}/{task}: no rows for representation {rep}")
        sc = np.array([[float(x) for x in str(s).split(";")] for s in r["y_score"]])
        if K == 2 and sc.shape[1] == 1:
            sc = np.stack([1 - sc[:, 0], sc[:, 0]], axis=1)
        if sc.shape[1] != K:
            raise HardeningError(f"{dataset}/{task}: score width {sc.shape[1]} != K={K}")
        df = pd.DataFrame(sc, columns=range(K))
        df["sample_id"] = r["sample_id"].astype(str).to_numpy()
        m = df.groupby("sample_id", sort=True).mean()
        meta = r.drop_duplicates("sample_id").set_index(r.drop_duplicates("sample_id")["sample_id"].astype(str)).loc[m.index]
        info = (meta["case_id"].astype(str).to_numpy(), np.array([cmap[str(v)] for v in meta["y_true"]]))
        if ref is None:
            ref = (m.index.to_numpy(), info)
        elif not (np.array_equal(ref[0], m.index.to_numpy()) and np.array_equal(ref[1][0], info[0]) and np.array_equal(ref[1][1], info[1])):
            raise HardeningError(f"{dataset}/{task}: Full and EAF predictions cover different samples/cases/labels")
        out[rep] = m.to_numpy()
    return TaskData(f"{dataset}/{task}", ref[1][1], out, ref[1][0], K)


def headline_metric(K: int) -> str:
    return "macro_auroc_ovr" if K > 2 else "auroc"


def _metrics(td: TaskData, rep: str, W: np.ndarray, metrics: Sequence[str]) -> dict[str, np.ndarray]:
    if td.K == 2:
        return weighted_metrics(td.y, td.proba[rep][:, 1], W, metrics)
    return pp.weighted_multiclass_metrics(td.y, td.proba[rep], W, td.K, metrics)[0]


def replay_bootstrap(td: TaskData, reps: tuple[str, str], metrics: Sequence[str], *, n_bootstrap: int, seed: int,
                     chunk: int = 500) -> dict[str, dict[str, np.ndarray]]:
    """Same RNG / draws / chunking as pp.clustered_shared_draw_bootstrap; returns per metric
    {'full','eaf','delta'} arrays of length n_bootstrap (NaN = invalid replicate, NOT dropped)."""
    a, b = reps
    uniq, pidx = np.unique(td.cases.astype(str), return_inverse=True)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(td.task_id.encode())]))
    acc = {m: {"full": [], "eaf": []} for m in metrics}
    for lo in range(0, n_bootstrap, chunk):
        B = min(chunk, n_bootstrap - lo)
        W = draw_patient_weights(len(uniq), B, rng)[:, pidx]
        ma, mb = _metrics(td, a, W, metrics), _metrics(td, b, W, metrics)
        for m in metrics:
            acc[m]["full"].append(ma[m])
            acc[m]["eaf"].append(mb[m])
    out = {}
    for m in metrics:
        f, e = np.concatenate(acc[m]["full"]), np.concatenate(acc[m]["eaf"])
        out[m] = {"full": f, "eaf": e, "delta": e - f}
    return out


def point_values(td: TaskData, reps: tuple[str, str], metrics: Sequence[str]) -> dict[str, dict[str, float]]:
    ones = np.ones((1, len(td.y)))
    return {m: {"full": float(_metrics(td, reps[0], ones, [m])[m][0]), "eaf": float(_metrics(td, reps[1], ones, [m])[m][0])} for m in metrics}


# ------------------------------------------------------------------------------- main computation
def compute(run_dir: Path, cfg: dict, panel_cfg=None) -> dict:
    run_dir = Path(run_dir)
    panel_cfg = panel_cfg or pp.load_panel_config()
    reps = panel_cfg.rep_names
    H = cfg["hardening"]
    n_boot, seed = panel_cfg.n_bootstrap, panel_cfg.bootstrap_seed
    return compute_from_frames(pd.read_csv(run_dir / "predictions.csv", dtype=str), pd.read_csv(run_dir / "paired_deltas.csv"),
                               cfg, reps=reps, n_bootstrap=n_boot, seed=seed, tasks=H["tasks"])


def compute_from_frames(pred: pd.DataFrame, paired: pd.DataFrame, cfg: dict, *, reps: tuple[str, str], n_bootstrap: int, seed: int,
                        tasks: Sequence[str]) -> dict:
    het, ret, mult = cfg["heterogeneity"], cfg["retention"], cfg["multiplicity"]
    H = cfg["hardening"]
    min_above = float(ret["min_full_above_chance"])
    rows, repro, tol_d, tol_c = [], [], float(H["repro_atol_delta"]), float(H["repro_atol_ci"])
    for tid in tasks:
        ds, task = tid.split("/", 1)
        td = load_task_data(pred, ds, task, reps)
        head = headline_metric(td.K)
        metrics = ["macro_auroc_ovr"] if td.K > 2 else ["auroc", "auprc"]
        rep = replay_bootstrap(td, reps, metrics, n_bootstrap=n_bootstrap, seed=seed)
        pts = point_values(td, reps, metrics)
        # --- evaluator cross-check: bit-level replicate equality with the frozen code path
        y_ = td.y
        ref = pp.clustered_shared_draw_bootstrap(y_, td.proba[reps[0]], td.proba[reps[1]], td.cases, td.K, metrics=metrics,
                                                 n_bootstrap=n_bootstrap, seed=seed, task_id=tid)
        for m in metrics:
            mine = rep[m]["delta"]
            mine = mine[np.isfinite(mine)]
            if len(mine) != len(ref[m].delta_reps) or not np.allclose(mine, ref[m].delta_reps, atol=1e-12, rtol=0):
                raise HardeningError(f"{tid} {m}: replayed replicates differ from the evaluator's bootstrap")
        for m in metrics:
            src = paired[(paired["dataset"].astype(str) == ds) & (paired["task"].astype(str) == task) & (paired["metric"] == m)]
            if len(src) != 1:
                raise HardeningError(f"{tid} {m}: not found exactly once in paired_deltas.csv")
            s = src.iloc[0]
            d = rep[m]["delta"]
            dv = d[np.isfinite(d)]
            lo, hi = pp.percentile_ci(dv)
            diffs = {"mean_full": abs(pts[m]["full"] - float(s["mean_full"])), "mean_eaf": abs(pts[m]["eaf"] - float(s["mean_eaf"])),
                     "delta": abs(pts[m]["eaf"] - pts[m]["full"] - float(s["delta"])),
                     "ci_low": abs(lo - float(s["ci_low"])), "ci_high": abs(hi - float(s["ci_high"]))}
            tm = float(H.get("repro_atol_multiclass", 5e-4)) if td.K > 2 else None
            ok = all(v <= (tm if tm is not None else (tol_c if k.startswith("ci") else tol_d)) for k, v in diffs.items())
            repro.append({"task": tid, "metric": m, "ok": ok, "max_abs_diff": max(diffs.values())})
            if not ok:
                raise HardeningError(f"{tid} {m}: recomputed values do not reproduce paired_deltas.csv: {diffs}")
            primary = (m == head)
            row = {"task": tid, "dataset": ds, "task_name": task, "family": str(s["family"]),
                   "type": "multiclass" if td.K > 2 else "binary", "metric": m,
                   "bh_family": mult["family_primary"] if primary else mult["family_auprc"],
                   "mean_full": float(s["mean_full"]), "mean_eaf": float(s["mean_eaf"]), "delta": float(s["delta"]),
                   "ci_low": float(s["ci_low"]), "ci_high": float(s["ci_high"]),
                   "ci_width": float(s["ci_high"]) - float(s["ci_low"]),
                   "boot_sd": float(np.std(dv, ddof=1)), "n_valid_replicates": int(len(dv)), "n_invalid_replicates": int(len(d) - len(dv)),
                   "p_boot": bootstrap_pvalue(dv), "n_test_cases": int(len(set(td.cases)))}
            row["delta_over_boot_sd"] = row["delta"] / row["boot_sd"] if row["boot_sd"] > 0 else float("nan")
            row["ratio_eaf_over_full"] = row["mean_eaf"] / row["mean_full"] if row["mean_full"] else float("nan")
            row.update({"R": float("nan"), "R_ci_low": float("nan"), "R_ci_high": float("nan"), "R_n_replicates_used": 0,
                        "R_n_replicates_dropped": 0, "heterogeneity_class": ""})
            if primary:
                if td.K > 2:
                    row["R_status"] = "R_not_defined_multiclass"
                else:
                    r, st = retention(row["mean_full"], row["mean_eaf"], min_above)
                    row["R"], row["R_status"] = r, st
                    if st == "R_reported":
                        lo_r, hi_r, nu, nd = retention_ci(rep[m]["full"], rep[m]["eaf"], min_above)
                        row.update({"R_ci_low": lo_r, "R_ci_high": hi_r, "R_n_replicates_used": nu, "R_n_replicates_dropped": nd})
                row["heterogeneity_class"] = classify_heterogeneity(row["delta"], row["ci_low"], row["ci_high"],
                                                                    float(het["narrow_ci_width"]), float(het["large_effect"]), float(het["tolerance"]))
            else:
                row["R_status"] = "not_applicable_auprc"
            rows.append(row)
    df = pd.DataFrame(rows)
    df["q_bh"] = np.nan
    df["q_holm"] = np.nan
    for fam, g in df.groupby("bh_family"):
        df.loc[g.index, "q_bh"] = bh_qvalues(g["p_boot"].to_numpy())
        df.loc[g.index, "q_holm"] = holm_adjusted(g["p_boot"].to_numpy())
    alpha = float(mult["alpha"])
    df["reject_bh_0.05"] = df["q_bh"] < alpha
    df["reject_holm_0.05"] = df["q_holm"] < alpha
    df["rank_abs_delta"] = 0
    prim = df["bh_family"] == mult["family_primary"]
    df.loc[prim, "rank_abs_delta"] = rank_abs(df.loc[prim, "delta"])
    return {"table": df, "reproduction": repro, "bh_family_sizes": {k: int(v) for k, v in df.groupby("bh_family").size().items()}}


def family_table(df: pd.DataFrame, primary_family: str) -> pd.DataFrame:
    p = df[df["bh_family"] == primary_family]
    rows = []
    for fam, g in p.groupby("family", sort=False):
        c = cancellation(g["delta"])
        rows.append({"family": fam, "n_tasks": len(g), "tasks": ";".join(g["task"]), "mean_delta": g["delta"].mean(),
                     "median_delta": g["delta"].median(), "min_delta": g["delta"].min(), "max_delta": g["delta"].max(),
                     "n_ci_excludes_zero": int(((g["ci_low"] > 0) | (g["ci_high"] < 0)).sum()),
                     "classes": ";".join(f"{t}={k}" for t, k in zip(g["task_name"], g["heterogeneity_class"])), **c})
    rows.append({"family": "ALL_TASKS_DIAGNOSTIC_ONLY", "n_tasks": len(p), "tasks": ";".join(p["task"]), "mean_delta": float("nan"),
                 "median_delta": float("nan"), "min_delta": p["delta"].min(), "max_delta": p["delta"].max(),
                 "n_ci_excludes_zero": int(((p["ci_low"] > 0) | (p["ci_high"] < 0)).sum()),
                 "classes": "", **cancellation(p["delta"])})
    return pd.DataFrame(rows)


TASK_COLS = ["task", "family", "type", "metric", "bh_family", "mean_full", "mean_eaf", "delta", "ci_low", "ci_high", "ci_width", "boot_sd",
             "delta_over_boot_sd", "p_boot", "q_bh", "q_holm", "reject_bh_0.05", "reject_holm_0.05", "rank_abs_delta", "R", "R_ci_low",
             "R_ci_high", "R_status", "R_n_replicates_used", "R_n_replicates_dropped", "ratio_eaf_over_full", "heterogeneity_class",
             "n_valid_replicates", "n_invalid_replicates", "n_test_cases"]

EXPECTED = {"bracs/slidelevel_coarse": "preserved", "bracs/slidelevel_fine": "modest_degradation",
            "mut_het_rcc/BAP1_mutation": "modest_degradation|large_degradation", "mut_het_rcc/PBRM1_mutation": "preserved",
            "mut_het_rcc/SETD2_mutation": "positive_delta|large_positive_delta", "ucla_lung/progression_regression": "uncertain_wide_ci"}


def make_summary(res: dict, cfg: dict, *, source_run: str, source_unchanged: bool, config_path: str) -> dict:
    df = res["table"]
    prim = df[df["bh_family"] == cfg["multiplicity"]["family_primary"]]
    chk = conclusion_check(list(prim["heterogeneity_class"]), prim["ci_low"], prim["ci_high"])
    fam = family_table(df, cfg["multiplicity"]["family_primary"])
    agree = {r.task: {"mechanical": r.heterogeneity_class, "expected": EXPECTED.get(r.task), "agrees": r.heterogeneity_class in EXPECTED.get(r.task, "").split("|")}
             for r in prim.itertuples()}
    return {"hardening_id": cfg["hardening"]["hardening_id"], "source_run": source_run, "source_run_unchanged": source_unchanged,
            "config": config_path, "config_sha256": cfg["_sha256"], "cpu_only": True, "gpu_used": False,
            "frozen_rules": {k: cfg[k] for k in ("pvalue", "multiplicity", "retention", "heterogeneity", "conclusion", "cancellation")},
            "bh_family_sizes": res["bh_family_sizes"], "reproduces_source_ci": all(r["ok"] for r in res["reproduction"]),
            "reproduction": res["reproduction"],
            "mechanical_classification": {r.task: r.heterogeneity_class for r in prim.itertuples()},
            "orchestrator_expectation_check": agree, "conclusion_string": cfg["conclusion"]["string"],
            "conclusion_check": chk, "conclusion_supported": chk["conclusion_supported"],
            "family_cancellation": json.loads(fam.to_json(orient="records")),
            "survivors_bh_0.05": {f: list(df[(df["bh_family"] == f) & df["reject_bh_0.05"]]["task"]) for f in res["bh_family_sizes"]},
            "survivors_holm_0.05": {f: list(df[(df["bh_family"] == f) & df["reject_holm_0.05"]]["task"]) for f in res["bh_family_sizes"]},
            "multiplicity_label": cfg["multiplicity"]["status"] + ": " + cfg["multiplicity"]["note"]}


def _fmt(x, n=3):
    return "NA" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{n}f}"


def summary_markdown(res: dict, summ: dict, cfg: dict) -> str:
    df = res["table"]
    prim = df[df["bh_family"] == cfg["multiplicity"]["family_primary"]]
    L = ["# PathoBench hardening: Full vs EAF (keep15)", "",
         "Delta = EAF - Full (AUROC; macro-AUROC OvR for multiclass), case-clustered shared-draw paired bootstrap, 2000 replicates.", ""]
    for fam, g in prim.groupby("family", sort=False):
        L.append(f"## {fam}")
        for r in g.itertuples():
            rr = f"; retention R={r.R:.2f} [{r.R_ci_low:.2f}, {r.R_ci_high:.2f}]" if r.R_status == "R_reported" else f"; {r.R_status}"
            mc = " (macro, multiclass)" if r.type == "multiclass" else ""
            L.append(f"- {r.task_name}{mc}: Delta={_fmt(r.delta)} [{_fmt(r.ci_low)}, {_fmt(r.ci_high)}], "
                     f"Delta/SD={r.delta_over_boot_sd:+.2f}, class `{r.heterogeneity_class}`, bootstrap p={r.p_boot:.4f} "
                     f"(BH q={r.q_bh:.3f}, Holm={r.q_holm:.3f}){rr}.")
        c = [x for x in summ["family_cancellation"] if x["family"] == fam][0]
        L.append(f"- Signed effects: sum|Delta|={c['sum_abs_delta']:.3f}, |sum Delta|={c['abs_sum_delta']:.3f}"
                 + (" (signed effects cancel in any average)." if c["signed_effects_cancel"] else "."))
        L.append("")
    L += ["## Multiplicity (secondary, exploratory)", "", summ["multiplicity_label"], "",
          f"BH family sizes: {summ['bh_family_sizes']}. Survivors at q<0.05 (BH): {summ['survivors_bh_0.05']}; (Holm): {summ['survivors_holm_0.05']}.", "",
          "## Heterogeneity rule (frozen before classification)", "", "```", cfg["heterogeneity"]["rule_text"], "```", "",
          "No flat macro across tasks is reported; a positive difference is a difference on this benchmark, not a causal claim.", "",
          "## Conclusion", "", f"{summ['conclusion_string']} (supported by the explicit check: {summ['conclusion_supported']}; {summ['conclusion_check']})", ""]
    return "\n".join(L)
