"""CPU-only, descriptive synthesis of the Full-vs-EAF (keep15) representation / prediction / task-geometry analyses.

No torch, no GPU, no feature extraction: only numpy / scipy / pandas / matplotlib on existing result CSVs.

Two parts
* Task A - tile-count sensitivity: per dataset (never pooled) Spearman of geometry / score-shift quantities against
  log10(n_tiles) with a case-clustered bootstrap CI, quartile-bin summaries and a bottom-quartile-vs-rest comparison.
  ``n_tiles`` is read from the existing per-slide CSVs; ``n_tiles <= 0`` (-1 = unknown) is excluded, never imputed.
* Task B - a six-task relation table joining the frozen-panel deltas, dataset-level geometry, task-level class
  separation and prediction/ranking preservation. Six tasks (three sharing one dataset-level geometry) cannot
  support inference: only descriptive sign flags and ``exploratory_only`` rank correlations (no p-values) are produced.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

N_TASKS = 6
N_BOOT = 2000
SEED = 20260930
FROZEN_TASKS = (
    "bracs/slidelevel_coarse", "bracs/slidelevel_fine", "mut_het_rcc/BAP1_mutation",
    "mut_het_rcc/PBRM1_mutation", "mut_het_rcc/SETD2_mutation", "ucla_lung/progression_regression",
)
TASK_LABELS = {
    "bracs/slidelevel_coarse": "BRACS coarse", "bracs/slidelevel_fine": "BRACS fine",
    "mut_het_rcc/BAP1_mutation": "BAP1", "mut_het_rcc/PBRM1_mutation": "PBRM1",
    "mut_het_rcc/SETD2_mutation": "SETD2", "ucla_lung/progression_regression": "UCLA progression",
}
TASK_DATASET = {
    "bracs": "bracs_v1", "mut_het_rcc": "mut_het_rcc_v1", "ucla_lung": "ucla_lung_v1",
}
DATASET_LABELS = {"bracs_v1": "BRACS", "mut_het_rcc_v1": "Mut-Het-RCC", "ucla_lung_v1": "UCLA"}
DATASET_ORDER = ("bracs_v1", "mut_het_rcc_v1", "ucla_lung_v1")
# result directories that must never be read (aborted / superseded siblings)
IGNORED_DIRS = ("20260930T091415Z", "20260930T091644Z")
# Okabe-Ito
OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000"}
FAMILY_COLOURS = {"morphology": OI["blue"], "molecular": OI["vermillion"], "progression_outcome": OI["green"]}
TASK_COLOURS = {"bracs/slidelevel_coarse": OI["blue"], "bracs/slidelevel_fine": OI["sky"],
                "mut_het_rcc/BAP1_mutation": OI["vermillion"], "mut_het_rcc/PBRM1_mutation": OI["orange"],
                "mut_het_rcc/SETD2_mutation": OI["purple"], "ucla_lung/progression_regression": OI["green"]}

FORBIDDEN_PATTERNS = (r"\bcaus(?:e|es|ed|ing)\b", r"\bexplains?\b", r"\bexplained by\b", r"\bbecause of\b",
                      r"\bdue to\b", r"\bdrives?\b")
_NEGATION = re.compile(r"\b(?:no|not|never|cannot|can't|without|neither|nor)\b", re.I)

CAVEATS = (
    "Descriptive and exploratory only; no hypothesis test is performed and no p-value is reported for any mechanistic quantity.",
    "Six frozen tasks are too few for inference; three of them (BAP1, PBRM1, SETD2) share one dataset-level geometry, so the "
    "six points are not independent.",
    "Dataset-level geometry (CKA, cosine, kNN Jaccard) is computed once per dataset and is therefore identical for the three "
    "Mut-Het-RCC tasks.",
    "The net inversion fraction equals minus the AUROC delta by identity and is not independent evidence.",
    "Rank correlations across the six tasks are exploratory_only; they describe co-occurrence, not a mechanism.",
    "n_tiles is confounded with slide size, tissue amount and label; tile-count associations are descriptive.",
    "Associations between geometry and AUROC are read as 'is associated with' or 'co-occurs with', never as a mechanism.",
)


# ----------------------------------------------------------------------------------------------- generic helpers
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_files(paths: dict[str, Path]) -> dict[str, str]:
    return {k: file_sha256(Path(p)) for k, p in sorted(paths.items())}


def sources_unchanged(before: dict[str, str], after: dict[str, str]) -> bool:
    return before.keys() == after.keys() and all(before[k] == after[k] for k in before)


def assert_not_ignored(path: Path) -> None:
    parts = set(Path(path).resolve().parts)
    bad = parts.intersection(IGNORED_DIRS)
    if bad:
        raise ValueError(f"refusing to read from ignored (aborted/superseded) directory: {sorted(bad)} in {path}")


def resolve_sources(geometry_dir, prediction_dir, task_geometry_dir, panel_run, hardening_dir) -> dict[str, Path]:
    """Explicit file map; every path is checked against the ignored (aborted / superseded) directory names."""
    g, p, t, r, h = (Path(x) for x in (geometry_dir, prediction_dir, task_geometry_dir, panel_run, hardening_dir))
    files = {
        "geometry/embedding_audit.csv": g / "embedding_audit.csv",
        "geometry/global_preservation.csv": g / "global_preservation.csv",
        "geometry/per_slide_global.csv": g / "per_slide_global.csv",
        "geometry/local_topology.csv": g / "local_topology.csv",
        "geometry/per_slide_knn.csv": g / "per_slide_knn.csv",
        "prediction/prediction_preservation.csv": p / "prediction_preservation.csv",
        "prediction/per_case_shifts.csv": p / "per_case_shifts.csv",
        "prediction/prediction_preservation_summary.json": p / "prediction_preservation_summary.json",
        "task_geometry/task_geometry_deltas.csv": t / "task_geometry_deltas.csv",
        "task_geometry/task_geometry_summary.json": t / "task_geometry_summary.json",
        "panel/paired_deltas.csv": r / "paired_deltas.csv",
        "panel/task_results.csv": r / "task_results.csv",
        "hardening/hardening_task_table.csv": h / "hardening_task_table.csv",
    }
    for f in files.values():
        assert_not_ignored(f)
        if not f.is_file():
            raise FileNotFoundError(f)
    return files


def load_tables(files: dict[str, Path]) -> dict[str, pd.DataFrame]:
    return {
        "audit": pd.read_csv(files["geometry/embedding_audit.csv"]),
        "global_pres": pd.read_csv(files["geometry/global_preservation.csv"]),
        "per_slide_global": pd.read_csv(files["geometry/per_slide_global.csv"]),
        "local_topology": pd.read_csv(files["geometry/local_topology.csv"]),
        "per_slide_knn": pd.read_csv(files["geometry/per_slide_knn.csv"]),
        "pred": pd.read_csv(files["prediction/prediction_preservation.csv"]),
        "shifts": pd.read_csv(files["prediction/per_case_shifts.csv"]),
        "task_deltas": pd.read_csv(files["task_geometry/task_geometry_deltas.csv"]),
        "paired": pd.read_csv(files["panel/paired_deltas.csv"]),
        "hardening": pd.read_csv(files["hardening/hardening_task_table.csv"]),
    }


def task_dataset(task: str) -> str:
    return TASK_DATASET[task.split("/")[0]]


# ----------------------------------------------------------------------------------------------- Task A: tile count
def prepare_slide_table(per_slide_global: pd.DataFrame, per_slide_knn: pd.DataFrame, scope: str = "panel_splits") -> pd.DataFrame:
    """One row per slide (given scope) with n_tiles and the per-slide geometry quantities. n_tiles is never invented:
    values <= 0 / NaN (or a disagreement between the two source files) become -1 (unknown)."""
    g = per_slide_global[per_slide_global["scope"] == scope]
    k = per_slide_knn[per_slide_knn["scope"] == scope]
    m = g.merge(k[["slide_id", "dataset", "n_tiles", "jaccard_k5", "jaccard_k10", "jaccard_k20"]],
                on=["slide_id", "dataset"], how="inner", suffixes=("", "_knn"))
    nt = pd.to_numeric(m["n_tiles"], errors="coerce").fillna(-1).astype(float)
    ntk = pd.to_numeric(m["n_tiles_knn"], errors="coerce").fillna(-1).astype(float)
    nt = nt.where(nt == ntk, -1.0)
    m["n_tiles"] = nt.where(nt > 0, -1.0).astype(int)
    keep = ["slide_id", "dataset", "n_tiles", "cosine", "cosine_centred", "mean_rel_distortion",
            "jaccard_k5", "jaccard_k10", "jaccard_k20"]
    return m[keep].reset_index(drop=True)


_SLIDE_SUFFIXES = ("_HandE",)


def add_sample_key(slides: pd.DataFrame, sample_ids) -> pd.DataFrame:
    """sample_key = the per-case-shifts sample_id of each slide: identical to slide_id when it matches (BRACS, Mut-Het-RCC),
    else slide_id with a known stain suffix removed (UCLA: 'S11_HandE' -> 'S11'). Slides with no unique match get NaN
    (never guessed)."""
    ids = set(map(str, sample_ids))
    out = slides.copy()
    sid = out["slide_id"].astype(str)
    stripped = sid.copy()
    for suf in _SLIDE_SUFFIXES:
        stripped = stripped.str.replace(re.escape(suf) + "$", "", regex=True)
    key = sid.where(sid.isin(ids), stripped.where(stripped.isin(ids)))
    out["slide_id"] = sid
    out["sample_key"] = key
    return out


def join_tiles_shifts(slides: pd.DataFrame, shifts: pd.DataFrame) -> pd.DataFrame:
    """Join sample_id (shifts) = slide_id (slides) (with the documented UCLA suffix rule). Unmatched rows are dropped."""
    s = shifts[["task", "case_id", "sample_id", "abs_shift", "margin_shift"]].copy()
    s["sample_id"] = s["sample_id"].astype(str)
    sl = add_sample_key(slides[["slide_id", "dataset", "n_tiles"]], s["sample_id"]).dropna(subset=["sample_key"])
    out = s.merge(sl, left_on="sample_id", right_on="sample_key", how="inner")
    out = out[out["task"].map(task_dataset) == out["dataset"]]
    return out.drop(columns=["slide_id", "sample_key"]).reset_index(drop=True)


def _rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return float("nan")
    return float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy))


def _cluster_index_sampler(groups: np.ndarray):
    codes, uniq = pd.factorize(pd.Series(groups))
    n_g = len(uniq)
    if n_g == len(codes):  # one row per cluster
        def draw(rng):
            return rng.integers(0, n_g, n_g)
        return draw
    idx_by = [np.flatnonzero(codes == i) for i in range(n_g)]

    def draw(rng):
        pick = rng.integers(0, n_g, n_g)
        return np.concatenate([idx_by[i] for i in pick])
    return draw


def cluster_bootstrap(stat_fn, groups, n_boot: int = N_BOOT, seed: int = SEED):
    """stat_fn(idx) -> float on resampled row indices; clusters (cases) are resampled with replacement."""
    draw = _cluster_index_sampler(np.asarray(groups))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = stat_fn(draw(rng))
    ok = vals[np.isfinite(vals)]
    if len(ok) < max(10, n_boot // 2):
        return float("nan"), float("nan"), int(len(ok))
    lo, hi = np.percentile(ok, [2.5, 97.5])
    return float(lo), float(hi), int(len(ok))


def spearman_vs_log_ntiles(n_tiles, values, groups, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = np.log10(np.asarray(n_tiles, dtype=float))
    y = np.asarray(values, dtype=float)
    rho = _rank_corr(x, y)
    lo, hi, nv = cluster_bootstrap(lambda i: _rank_corr(x[i], y[i]), groups, n_boot, seed)
    return {"rho": rho, "ci_low": lo, "ci_high": hi, "n_valid_boot": nv}


def quartile_edges(n_tiles) -> np.ndarray:
    return np.quantile(np.asarray(n_tiles, dtype=float), [0.25, 0.5, 0.75])


def assign_quartile(n_tiles, edges) -> np.ndarray:
    """0 = bottom quartile (n_tiles <= q25) ... 3 = top."""
    return np.searchsorted(np.asarray(edges), np.asarray(n_tiles, dtype=float), side="left")


def trend_label(medians) -> str:
    m = np.asarray(medians, dtype=float)
    if np.isnan(m).any():
        return "undetermined"
    d = np.diff(m)
    if np.all(d == 0):
        return "flat"
    if np.all(d >= 0):
        return "monotone_increasing"
    if np.all(d <= 0):
        return "monotone_decreasing"
    return "non_monotone"


def quartile_bin_summary(df: pd.DataFrame, value_col: str, case_col: str = "case_id") -> list[dict]:
    edges = quartile_edges(df["n_tiles"])
    b = assign_quartile(df["n_tiles"], edges)
    rows, meds = [], []
    for q in range(4):
        sub = df[b == q]
        v = sub[value_col].to_numpy(dtype=float)
        meds.append(float(np.median(v)) if len(v) else float("nan"))
        rows.append({
            "bin": f"Q{q + 1}", "n": int(len(sub)), "n_cases": int(sub[case_col].nunique()) if len(sub) else 0,
            "n_tiles_min": int(sub["n_tiles"].min()) if len(sub) else -1, "n_tiles_max": int(sub["n_tiles"].max()) if len(sub) else -1,
            "n_tiles_median": float(sub["n_tiles"].median()) if len(sub) else float("nan"),
            "median": meds[-1], "q25": float(np.percentile(v, 25)) if len(v) else float("nan"),
            "q75": float(np.percentile(v, 75)) if len(v) else float("nan"),
        })
    lab = trend_label(meds)
    for r in rows:
        r["edges_q25_q50_q75"] = ";".join(f"{e:g}" for e in edges)
        r["trend_across_bins"] = lab
    return rows


def small_vs_rest(df: pd.DataFrame, value_col: str, case_col: str = "case_id", n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    edges = quartile_edges(df["n_tiles"])
    small = (df["n_tiles"].to_numpy(dtype=float) <= edges[0])
    v = df[value_col].to_numpy(dtype=float)

    def stat(i):
        s, vv = small[i], v[i]
        if s.sum() == 0 or (~s).sum() == 0:
            return float("nan")
        return float(np.median(vv[s]) - np.median(vv[~s]))

    lo, hi, _ = cluster_bootstrap(stat, df[case_col].to_numpy(), n_boot, seed)
    return {"q25_edge": float(edges[0]), "n_small": int(small.sum()), "n_rest": int((~small).sum()),
            "median_small": float(np.median(v[small])), "median_rest": float(np.median(v[~small])),
            "median_diff_small_minus_rest": stat(np.arange(len(v))), "ci_low": lo, "ci_high": hi}


GEOMETRY_QUANTITIES = ("cosine", "cosine_centred", "mean_rel_distortion", "jaccard_k5", "jaccard_k10", "jaccard_k20")
SHIFT_QUANTITIES = ("abs_shift", "margin_shift")


def tile_sensitivity(slides: pd.DataFrame, shifts: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Per dataset (never pooled). Geometry quantities on the panel slides; score shifts per task."""
    sens, bins, small, frames, excluded, n_unmatched = [], [], [], {}, {}, {}
    case_of = shifts.assign(sample_id=shifts["sample_id"].astype(str)).drop_duplicates("sample_id").set_index("sample_id")["case_id"]
    for ds in DATASET_ORDER:
        sl = slides[slides["dataset"] == ds].copy()
        if sl.empty:
            continue
        ds_tasks = [t for t in FROZEN_TASKS if task_dataset(t) == ds and (shifts["task"] == t).any()]
        panel_ids = set(shifts.loc[shifts["task"].isin(ds_tasks), "sample_id"].astype(str))
        sl = add_sample_key(sl, panel_ids)
        n_unmatched[ds] = int(sl["sample_key"].isna().sum())
        sl = sl.dropna(subset=["sample_key"])
        sl["case_id"] = sl["sample_key"].map(case_of)
        n_unknown = int((sl["n_tiles"] <= 0).sum())
        sl = sl[sl["n_tiles"] > 0].dropna(subset=["case_id"]).reset_index(drop=True)
        excluded[ds] = n_unknown
        frames[(ds, "dataset_geometry")] = sl
        units = [("dataset_geometry", sl, GEOMETRY_QUANTITIES)]
        joined = join_tiles_shifts(sl.drop(columns=["case_id"]), shifts)
        for t in ds_tasks:
            jt = joined[joined["task"] == t].dropna(subset=["abs_shift", "margin_shift"]).reset_index(drop=True)
            jt["case_id"] = jt["case_id"].astype(str)
            frames[(ds, t)] = jt
            units.append((t, jt, SHIFT_QUANTITIES))
        for scope, df, quants in units:
            for q in quants:
                d = df.dropna(subset=[q])
                r = spearman_vs_log_ntiles(d["n_tiles"], d[q], d["case_id"].to_numpy(), n_boot, seed)
                sens.append({"dataset": ds, "task_or_scope": scope, "quantity": q,
                             "spearman_vs_log10_n_tiles": r["rho"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                             "n": int(len(d)), "n_cases": int(d["case_id"].nunique()),
                             "n_excluded_unknown_n_tiles": n_unknown})
                for row in quartile_bin_summary(d, q):
                    bins.append({"dataset": ds, "task_or_scope": scope, "quantity": q, **row})
                small.append({"dataset": ds, "task_or_scope": scope, "quantity": q, **small_vs_rest(d, q, n_boot=n_boot, seed=seed)})
    return {"sens": pd.DataFrame(sens), "bins": pd.DataFrame(bins), "small": pd.DataFrame(small),
            "frames": frames, "excluded_unknown": excluded, "slides_without_shift_match": n_unmatched}


def tile_findings(sens: pd.DataFrame, small: pd.DataFrame) -> list[str]:
    out = []
    for ds in DATASET_ORDER:
        s = sens[sens["dataset"] == ds]
        if s.empty:
            continue
        parts = []
        for _, r in s.iterrows():
            ex0 = not (r.ci_low <= 0 <= r.ci_high)
            lab = r["quantity"] if r["task_or_scope"] == "dataset_geometry" else f"{TASK_LABELS.get(r['task_or_scope'], r['task_or_scope'])} {r['quantity']}"
            parts.append(f"{lab} rho={r.spearman_vs_log10_n_tiles:+.2f}{'*' if ex0 else ''}")
        out.append(f"{DATASET_LABELS[ds]} (n={int(s['n'].max())}): " + "; ".join(parts) + " (* = 95% case-clustered CI excludes 0).")
    return out


# ----------------------------------------------------------------------------------------------- Task B: relation table
def _val(df: pd.DataFrame, value_col="value", lo_col="ci_low", hi_col="ci_high"):
    if df.empty:
        return (float("nan"),) * 3
    r = df.iloc[0]
    return float(r[value_col]), float(r[lo_col]), float(r[hi_col])


def build_relation_rows(t: dict[str, pd.DataFrame]) -> list[dict]:
    hard, paired, gp, lt, pred, td = t["hardening"], t["paired"], t["global_pres"], t["local_topology"], t["pred"], t["task_deltas"]
    paired = paired.assign(task_full=paired["dataset"] + "/" + paired["task"])
    rows = []
    for task in FROZEN_TASKS:
        ds = task_dataset(task)
        h = hard[(hard["task"] == task) & (hard["bh_family"] == "primary_auroc")].iloc[0]
        d_auc = (float(h["delta"]), float(h["ci_low"]), float(h["ci_high"]))
        pm = paired[(paired["task_full"] == task) & (paired["metric"].isin(["auroc", "macro_auroc_ovr"]))].iloc[0]
        pr = paired[(paired["task_full"] == task) & (paired["metric"] == "auprc")]
        d_prc = (float(pr.iloc[0]["delta"]), float(pr.iloc[0]["ci_low"]), float(pr.iloc[0]["ci_high"])) if len(pr) else (float("nan"),) * 3
        g = gp[(gp["dataset"] == ds) & (gp["scope"] == "panel_splits")].iloc[0]
        k10 = lt[(lt["dataset"] == ds) & (lt["scope"] == "panel_splits") & (lt["k"] == 10) & (lt["metric_space"] == "euclidean") & (lt["metric"] == "jaccard")].iloc[0]
        pt = pred[pred["task"] == task]

        def pv(metric):
            return _val(pt[pt["metric"] == metric])

        tdt = td[td["task"] == task]
        fisher = _val(tdt[(tdt["quantity"] == "fisher_J") & (tdt["scope"] == "pooled")], "delta", "ci_low", "ci_high")
        dpr = _val(tdt[(tdt["quantity"] == "dprime_direction") & (tdt["scope"] == "fold_mean")], "delta", "ci_low", "ci_high")
        multiclass = str(pt["task_type"].iloc[0]).startswith("multiclass")
        pear = pv("pearson_macro_over_classes") if multiclass else pv("pearson")
        spear = pv("spearman_macro_over_classes") if multiclass else pv("spearman")
        net = pv("net_inversion_fraction")
        row = {
            "task": task, "task_label": TASK_LABELS[task], "family": str(pt["family"].iloc[0]), "dataset": ds,
            "auroc_metric": str(pm["metric"]),
            "d_auroc": d_auc[0], "d_auroc_ci_low": d_auc[1], "d_auroc_ci_high": d_auc[2],
            "d_auprc": d_prc[0], "d_auprc_ci_low": d_prc[1], "d_auprc_ci_high": d_prc[2],
            "heterogeneity_class": str(h["heterogeneity_class"]), "q_bh": float(h["q_bh"]),
            "cka": float(g["linear_cka"]), "cka_ci_low": float(g["linear_cka_ci_lo"]), "cka_ci_high": float(g["linear_cka_ci_hi"]),
            "cosine_centred": float(g["cosine_centred_mean"]), "cosine_centred_ci_low": float(g["cosine_centred_ci_lo"]),
            "cosine_centred_ci_high": float(g["cosine_centred_ci_hi"]),
            "cosine": float(g["cosine_mean"]), "cosine_ci_low": float(g["cosine_ci_lo"]), "cosine_ci_high": float(g["cosine_ci_hi"]),
            "knn_jaccard_k10": float(k10["mean"]), "knn_jaccard_k10_ci_low": float(k10["mean_ci_lo"]),
            "knn_jaccard_k10_ci_high": float(k10["mean_ci_hi"]), "knn_chance_k10": float(k10["chance_level"]),
            "geometry_level": "dataset", "geometry_shared_with": [x for x in FROZEN_TASKS if task_dataset(x) == ds and x != task],
            "d_fisher": fisher[0], "d_fisher_ci_low": fisher[1], "d_fisher_ci_high": fisher[2],
            "d_dprime": dpr[0], "d_dprime_ci_low": dpr[1], "d_dprime_ci_high": dpr[2],
            "score_corr_kind": "macro over classes of per-class P(class)" if multiclass else "raw score",
            "score_pearson": pear[0], "score_pearson_ci_low": pear[1], "score_pearson_ci_high": pear[2],
            "score_spearman": spear[0], "score_spearman_ci_low": spear[1], "score_spearman_ci_high": spear[2],
            "discordant_pair_fraction": pv("discordant_pair_fraction")[0],
            "discordant_ci_low": pv("discordant_pair_fraction")[1], "discordant_ci_high": pv("discordant_pair_fraction")[2],
            "net_inversion_fraction": net[0], "net_inversion_ci_low": net[1], "net_inversion_ci_high": net[2],
            "frac_changed": pv("frac_changed")[0], "frac_changed_ci_low": pv("frac_changed")[1], "frac_changed_ci_high": pv("frac_changed")[2],
            "mean_margin_shift": pv("mean_margin_shift")[0], "mean_margin_shift_ci_low": pv("mean_margin_shift")[1],
            "mean_margin_shift_ci_high": pv("mean_margin_shift")[2],
        }
        row.update(sign_flags(row))
        rows.append(row)
    return rows


def _sgn(x: float, tol: float = 0.0) -> int:
    if x is None or (isinstance(x, float) and math.isnan(x)) or abs(x) <= tol:
        return 0
    return 1 if x > 0 else -1


def sign_flags(row: dict, identity_tol: float = 1e-4) -> dict:
    """Descriptive sign agreement with delta-AUROC. The net inversion fraction equals -delta_AUROC by identity, so its
    direction is consistent by construction and is NOT counted as independent evidence."""
    sa = _sgn(row["d_auroc"])

    def agree(v):
        s = _sgn(v)
        return None if (s == 0 or sa == 0) else bool(s == sa)

    net = row["net_inversion_fraction"]
    return {
        "signs_agree_fisher": agree(row["d_fisher"]),
        "signs_agree_dprime": agree(row["d_dprime"]),
        "signs_agree_net_inversion_identity": agree(-net) if not math.isnan(net) else None,
        "net_inversion_identity_residual": float(net + row["d_auroc"]),
        "net_inversion_identity_holds": bool(abs(net + row["d_auroc"]) <= identity_tol),
        "net_inversion_counted_as_independent": False,
    }


def sign_agreement_summary(rows: list[dict]) -> dict:
    def cnt(k):
        vals = [r[k] for r in rows]
        return {"n_agree": int(sum(v is True for v in vals)), "n_defined": int(sum(v is not None for v in vals)),
                "per_task": {r["task"]: r[k] for r in rows}}
    return {"fisher": cnt("signs_agree_fisher"), "dprime": cnt("signs_agree_dprime"),
            "net_inversion_identity_not_independent": cnt("signs_agree_net_inversion_identity"),
            "independent_evidence_quantities": ["d_fisher", "d_dprime"],
            "identity_holds_all_tasks": bool(all(r["net_inversion_identity_holds"] for r in rows))}


EXPLORATORY_QUANTITIES = ("d_fisher", "d_dprime", "discordant_pair_fraction", "frac_changed", "mean_margin_shift",
                          "score_pearson", "score_spearman", "cka", "cosine_centred", "knn_jaccard_k10")


def exploratory_correlations(rows: list[dict]) -> list[dict]:
    """Task-level rank correlations (n = 6) with delta-AUROC and |delta-AUROC|; no p-values, flagged exploratory_only."""
    y = np.array([r["d_auroc"] for r in rows], dtype=float)
    out = []
    for q in EXPLORATORY_QUANTITIES:
        x = np.array([r[q] for r in rows], dtype=float)
        for target, yy in (("d_auroc", y), ("abs_d_auroc", np.abs(y))):
            rho = stats.spearmanr(x, yy)[0]
            tau = stats.kendalltau(x, yy)[0]
            out.append({"quantity": q, "target": target, "n": int(len(rows)),
                        "spearman": None if np.isnan(rho) else float(rho), "kendall": None if np.isnan(tau) else float(tau),
                        "exploratory_only": True,
                        "note": "n=6 (three tasks share one dataset-level geometry); no inference"})
    return out


# ----------------------------------------------------------------------------------------------- formatting
def _f(v, nd=3, signed=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def _ci(v, lo, hi, nd=3, signed=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{_f(v, nd, signed)} [{_f(lo, nd, signed)}, {_f(hi, nd, signed)}]"


def _flag(v):
    return "n/a" if v is None else ("yes" if v else "no")


TABLE_COLUMNS = (
    "task", "family", "dAUROC [CI]", "dAUPRC [CI]", "heterogeneity_class", "q_BH", "CKA [CI] (dataset)",
    "centred cosine [CI] (dataset)", "kNN Jaccard k=10 (chance) (dataset)", "dFisher J [CI]", "d d-prime [CI]",
    "score corr Pearson / Spearman", "discordant / net inversion", "signs_agree Fisher / d-prime / net-inv (identity)",
    "frac decisions changed", "mean margin shift",
)


def display_row(r: dict) -> list[str]:
    prc = "n/a (multiclass)" if math.isnan(r["d_auprc"]) else _ci(r["d_auprc"], r["d_auprc_ci_low"], r["d_auprc_ci_high"], 3, True)
    return [
        r["task_label"], r["family"], _ci(r["d_auroc"], r["d_auroc_ci_low"], r["d_auroc_ci_high"], 3, True), prc,
        r["heterogeneity_class"], _f(r["q_bh"], 3),
        _ci(r["cka"], r["cka_ci_low"], r["cka_ci_high"]), _ci(r["cosine_centred"], r["cosine_centred_ci_low"], r["cosine_centred_ci_high"]),
        f"{_ci(r['knn_jaccard_k10'], r['knn_jaccard_k10_ci_low'], r['knn_jaccard_k10_ci_high'])} ({_f(r['knn_chance_k10'], 3)})",
        _ci(r["d_fisher"], r["d_fisher_ci_low"], r["d_fisher_ci_high"], 4, True), _ci(r["d_dprime"], r["d_dprime_ci_low"], r["d_dprime_ci_high"], 3, True),
        f"{_f(r['score_pearson'], 2)} / {_f(r['score_spearman'], 2)}",
        f"{_f(r['discordant_pair_fraction'], 3)} / {_f(r['net_inversion_fraction'], 3, True)}",
        f"{_flag(r['signs_agree_fisher'])} / {_flag(r['signs_agree_dprime'])} / {_flag(r['signs_agree_net_inversion_identity'])}",
        _f(r["frac_changed"], 3), _f(r["mean_margin_shift"], 3, True),
    ]


def relation_table_csv(rows: list[dict], path: Path) -> None:
    flat = []
    for r in rows:
        d = {k: v for k, v in r.items() if k != "geometry_shared_with"}
        d["geometry_shared_with"] = ";".join(r["geometry_shared_with"])
        d["dataset_level_geometry_note"] = "CKA, cosine and kNN Jaccard are DATASET-level: identical for tasks of one dataset (BAP1/PBRM1/SETD2 share one)"
        for c, v in zip(TABLE_COLUMNS, display_row(r)):
            d[f"display: {c}"] = v
        flat.append(d)
    pd.DataFrame(flat).to_csv(path, index=False)


def relation_table_md(rows: list[dict]) -> str:
    lines = ["| " + " | ".join(TABLE_COLUMNS) + " |", "|" + "|".join(["---"] * len(TABLE_COLUMNS)) + "|"]
    lines += ["| " + " | ".join(display_row(r)) + " |" for r in rows]
    lines += ["",
              "Notes: CKA, centred cosine and kNN Jaccard are DATASET-level quantities and are therefore identical for the three "
              "Mut-Het-RCC tasks (BAP1, PBRM1, SETD2). BRACS score correlations are macro-averaged over classes. dFisher J is the "
              "pooled-test-set value; d d-prime is the fold-mean train-direction value. The net inversion fraction equals minus dAUROC "
              "by identity and is not independent evidence. Six tasks cannot support inference; no p-values are reported."]
    return "\n".join(lines) + "\n"


def _tex_escape(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            .replace("#", r"\#").replace("d d-prime", r"$\Delta d'$").replace("dAUROC", r"$\Delta$AUROC")
            .replace("dAUPRC", r"$\Delta$AUPRC").replace("dFisher J", r"$\Delta$Fisher $J$"))


def relation_table_tex(rows: list[dict]) -> str:
    n = len(TABLE_COLUMNS)
    head = " & ".join(_tex_escape(c) for c in TABLE_COLUMNS) + r" \\"
    body = "\n".join(" & ".join(_tex_escape(c) for c in display_row(r)) + r" \\" for r in rows)
    return ("% Mechanistic relation table (descriptive; n=6 tasks; no inference)\n"
            r"\begin{table*}[t]\centering\scriptsize" "\n" r"\resizebox{\textwidth}{!}{%" "\n"
            r"\begin{tabular}{" + "l" * n + "}\n\\toprule\n" + head + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}}\n"
            r"\caption{Relation between representation geometry, class separation, prediction preservation and the AUROC delta "
            r"(Full vs EAF keep15). Global similarity and neighbourhood retention are dataset-level, identical for the three "
            r"Mut-Het-RCC tasks. The net inversion fraction equals $-\Delta$AUROC by identity. Six tasks; descriptive only.}" "\n"
            r"\end{table*}" "\n")


# ----------------------------------------------------------------------------------------------- text + verification
def find_forbidden(text: str) -> list[str]:
    """Sentences containing a forbidden causal phrase that do not negate it."""
    hits = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        if any(re.search(p, sent, re.I) for p in FORBIDDEN_PATTERNS) and not _NEGATION.search(sent):
            hits.append(sent.strip())
    return hits


def compute_facts(rows: list[dict]) -> dict:
    by = {r["task"]: r for r in rows}
    ag = sign_agreement_summary(rows)
    excl = lambda r, q: not (r[f"{q}_ci_low"] <= 0 <= r[f"{q}_ci_high"])  # noqa: E731
    fc = [r["frac_changed"] for r in rows]
    bap1, pbrm1 = by["mut_het_rcc/BAP1_mutation"], by["mut_het_rcc/PBRM1_mutation"]
    fisher_loss = [r["task"] for r in rows if excl(r, "d_fisher") and r["d_fisher"] < 0]
    dprime_loss = [r["task"] for r in rows if excl(r, "d_dprime") and r["d_dprime"] < 0]
    auroc_flat = [r["task"] for r in rows if not (r["d_auroc_ci_low"] > 0 or r["d_auroc_ci_high"] < 0)]
    return {
        "fisher_agree": f"{ag['fisher']['n_agree']}/{ag['fisher']['n_defined']}",
        "dprime_agree": f"{ag['dprime']['n_agree']}/{ag['dprime']['n_defined']}",
        "bap1_small_fisher_increase_with_auroc_drop": bool(
            bap1["d_fisher"] > 0 and excl(bap1, "d_fisher") and bap1["d_auroc"] < 0 and excl(bap1, "d_auroc")),
        "fisher_loss_significant_tasks": fisher_loss, "dprime_loss_significant_tasks": dprime_loss,
        "pbrm1_alone_loses_separation_with_flat_auroc": bool(
            fisher_loss == [pbrm1["task"]] and dprime_loss == [pbrm1["task"]]
            and pbrm1["task"] in auroc_flat and abs(pbrm1["d_auroc"]) < 0.01),
        "frac_changed_min": float(min(fc)), "frac_changed_max": float(max(fc)),
        "decisions_change_in_all_tasks_ge_10pct": bool(min(fc) >= 0.10),
        "auroc_flat_tasks": auroc_flat,
    }


def _pct(v):
    return f"{100 * v:.1f}%"


def build_summary_md(rows: list[dict], facts: dict, corr: list[dict], tile: dict | None, sources_note: str) -> str:
    by = {r["task"]: r for r in rows}
    L = ["# Mechanistic summary: Full vs EAF (keep15), geometry and prediction preservation", "",
         "Descriptive synthesis of existing CPU-only analyses on the six frozen PathoBench-panel tasks. "
         "No new inference, training or hypothesis test; no p-values.", "", "## Caveats", ""]
    L += [f"- {c}" for c in CAVEATS]
    L += ["", "## Global geometry (dataset level)", ""]
    for ds in DATASET_ORDER:
        r = next(x for x in rows if x["dataset"] == ds)
        L.append(f"- {DATASET_LABELS[ds]}: linear CKA {_ci(r['cka'], r['cka_ci_low'], r['cka_ci_high'])}; mean-centred cosine "
                 f"{_ci(r['cosine_centred'], r['cosine_centred_ci_low'], r['cosine_centred_ci_high'])}; raw cosine {_f(r['cosine'])}; "
                 f"kNN Jaccard k=10 {_ci(r['knn_jaccard_k10'], r['knn_jaccard_k10_ci_low'], r['knn_jaccard_k10_ci_high'])} "
                 f"against a chance level of {_f(r['knn_chance_k10'], 3)}.")
    L += ["", "## Per family", ""]

    def task_line(t):
        r = by[t]
        return (f"{r['task_label']}: dAUROC {_ci(r['d_auroc'], r['d_auroc_ci_low'], r['d_auroc_ci_high'], 3, True)} "
                f"({r['heterogeneity_class']}, q_BH {_f(r['q_bh'], 3)}); dFisher J {_ci(r['d_fisher'], r['d_fisher_ci_low'], r['d_fisher_ci_high'], 4, True)}; "
                f"d-prime {_ci(r['d_dprime'], r['d_dprime_ci_low'], r['d_dprime_ci_high'], 3, True)}; discordant pairs {_pct(r['discordant_pair_fraction'])}, "
                f"net inversion {_f(r['net_inversion_fraction'], 3, True)}; decisions changed {_pct(r['frac_changed'])}; mean margin shift {_f(r['mean_margin_shift'], 3, True)}.")
    for fam, title in (("morphology", "Morphology (BRACS)"), ("molecular", "Molecular (Mut-Het-RCC)"), ("progression_outcome", "Progression outcome (UCLA)")):
        L.append(f"**{title}**")
        L += [f"- {task_line(r['task'])}" for r in rows if r["family"] == fam]
        L.append("")
    L += ["## Class separation and AUROC", "",
          f"- The sign of dFisher J matches the sign of dAUROC in {facts['fisher_agree']} tasks; the sign of the train-direction d-prime "
          f"matches in {facts['dprime_agree']} tasks. The net inversion fraction equals minus dAUROC by identity "
          f"(max residual {max(abs(r['net_inversion_identity_residual']) for r in rows):.1e}) and is not counted as independent evidence."]
    b = by["mut_het_rcc/BAP1_mutation"]
    if facts["bap1_small_fisher_increase_with_auroc_drop"]:
        L.append(f"- BAP1 shows a small increase in class separation (dFisher J {_ci(b['d_fisher'], b['d_fisher_ci_low'], b['d_fisher_ci_high'], 4, True)}, CI excludes 0) "
                 f"alongside an AUROC drop whose CI excludes 0 (dAUROC {_ci(b['d_auroc'], b['d_auroc_ci_low'], b['d_auroc_ci_high'], 3, True)}).")
    else:
        L.append("- Earlier-report statement about BAP1 (small significant Fisher increase with significant AUROC drop) is NOT supported by the CSVs; see the relation table.")
    p = by["mut_het_rcc/PBRM1_mutation"]
    if facts["pbrm1_alone_loses_separation_with_flat_auroc"]:
        L.append(f"- PBRM1 is the only task with a clear loss of geometric separation (dFisher J {_ci(p['d_fisher'], p['d_fisher_ci_low'], p['d_fisher_ci_high'], 4, True)}; "
                 f"d-prime {_ci(p['d_dprime'], p['d_dprime_ci_low'], p['d_dprime_ci_high'], 3, True)}) while dAUROC is {_f(p['d_auroc'], 4, True)} (CI includes 0).")
    else:
        L.append(f"- Earlier-report statement about PBRM1 alone losing separation with dAUROC near 0 is NOT fully supported; tasks with a significant Fisher loss: "
                 f"{facts['fisher_loss_significant_tasks']}, d-prime loss: {facts['dprime_loss_significant_tasks']}.")
    L += ["", "## Prediction and ranking", ""]
    if facts["decisions_change_in_all_tasks_ge_10pct"]:
        flat = ", ".join(f"{by[t]['task_label']} {_pct(by[t]['frac_changed'])}" for t in facts["auroc_flat_tasks"])
        L.append(f"- The fraction of decisions changed lies between {_pct(facts['frac_changed_min'])} and {_pct(facts['frac_changed_max'])} in all six tasks, "
                 f"including tasks whose AUROC CI includes 0 ({flat}).")
    else:
        L.append(f"- Fraction of decisions changed ranges {_pct(facts['frac_changed_min'])} to {_pct(facts['frac_changed_max'])}; not all tasks exceed 10%.")
    L.append("- Score correlation between Full and EAF (Pearson / Spearman): " + "; ".join(
        f"{r['task_label']} {_f(r['score_pearson'], 2)} / {_f(r['score_spearman'], 2)}" for r in rows) + ". BRACS values are macro-averaged over classes.")
    L.append("- Discordant-pair fraction: " + "; ".join(f"{r['task_label']} {_pct(r['discordant_pair_fraction'])}" for r in rows) + ".")
    L += ["", "## Tile count (exploratory, per dataset, never pooled)", ""]
    if tile is not None:
        L += [f"- {s}" for s in tile_findings(tile["sens"], tile["small"])]
        L.append("- n_tiles is confounded with slide size, tissue amount and label; these are descriptive associations only.")
    else:
        L.append("- Tile-count sensitivity was not run in this invocation.")
    L += ["", "## Overall reading", ""]
    L.append(f"- The measured geometry quantities do not track the task-specific heterogeneity in a consistent way: dFisher J agrees in sign with dAUROC in "
             f"{facts['fisher_agree']} tasks and d-prime in {facts['dprime_agree']}. Global similarity is high and neighbourhoods are retained far above chance in all datasets, "
             "yet AUROC changes range from a significant drop to a significant gain, and decisions change substantially in every task.")
    L.append("- Changes in class separation co-occur with AUROC changes in some tasks and not in others; with six tasks (three sharing one dataset-level geometry) this cannot be turned into a claim about a mechanism.")
    L += ["", "## Exploratory task-level rank correlations (n = 6, exploratory_only, no p-values)", "",
          "| quantity | target | n | Spearman | Kendall |", "|---|---|---|---|---|"]
    for c in corr:
        L.append(f"| {c['quantity']} | {c['target']} | {c['n']} | {_f(c['spearman'], 2, True)} | {_f(c['kendall'], 2, True)} |")
    L += ["", "Six points, three of them sharing one dataset-level geometry, cannot support inference; these values only describe the six tasks at hand.", "",
          f"Sources: {sources_note}", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------- figures
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    return plt


def _save(fig, out_dir: Path, name: str) -> None:
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight")


def plot_mechanistic_overview(rows: list[dict], out_dir: Path) -> None:
    plt = _mpl()
    from matplotlib.lines import Line2D
    panels = [("d_auroc", "ΔAUROC (macro for BRACS)"), ("d_fisher", "ΔFisher J"), ("d_dprime", "Δ direction d′"),
              ("net_inversion_fraction", "Net inversion\n(= −ΔAUROC, identity)")]
    fig, axes = plt.subplots(1, 4, figsize=(9.5, 3.0), sharey=True)
    ypos = np.arange(len(rows))[::-1]
    for ax, (q, title) in zip(axes, panels):
        key = {"d_auroc": "d_auroc", "d_fisher": "d_fisher", "d_dprime": "d_dprime", "net_inversion_fraction": "net_inversion"}[q]
        for y, r in zip(ypos, rows):
            v = r[q]
            lo, hi = r[f"{key}_ci_low"], r[f"{key}_ci_high"]
            c = FAMILY_COLOURS.get(r["family"], OI["black"])
            ax.plot([lo, hi], [y, y], color=c, lw=1.2, solid_capstyle="butt")
            open_ = lo <= 0 <= hi
            ax.plot([v], [y], marker="o", ms=5.5, mfc="white" if open_ else c, mec=c, mew=1.2, ls="none")
        ax.axvline(0, color="0.5", lw=0.6, ls=":")
        ax.set_title(title, fontsize=8)
        ax.grid(axis="x", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([r["task_label"] for r in rows])
    handles = [Line2D([], [], marker="o", ls="none", color=c, label=f) for f, c in FAMILY_COLOURS.items()]
    handles.append(Line2D([], [], marker="o", ls="none", mfc="white", mec="0.3", color="0.3", label="open: 95% CI includes 0"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Full vs EAF: AUROC change next to class-separation and ranking changes (95% CI; descriptive, n = 6)", fontsize=8.5, y=1.02)
    _save(fig, out_dir, "mechanistic_overview")
    plt.close(fig)


def plot_geometry_global(rows: list[dict], out_dir: Path) -> None:
    plt = _mpl()
    ds_rows = [next(r for r in rows if r["dataset"] == ds) for ds in DATASET_ORDER]
    cols = [OI["blue"], OI["vermillion"], OI["green"]]
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.6))
    x = np.arange(3)
    ax = axes[0]
    for i, r in enumerate(ds_rows):
        ax.errorbar(i, r["cka"], yerr=[[r["cka"] - r["cka_ci_low"]], [r["cka_ci_high"] - r["cka"]]], fmt="o", color=cols[i], capsize=3, ms=5)
    ax.set_title("Linear CKA", fontsize=8)
    ax = axes[1]
    for i, r in enumerate(ds_rows):
        ax.errorbar(i - 0.12, r["cosine"], yerr=[[r["cosine"] - r["cosine_ci_low"]], [r["cosine_ci_high"] - r["cosine"]]], fmt="o", color=cols[i], capsize=3, ms=5)
        ax.errorbar(i + 0.12, r["cosine_centred"], yerr=[[r["cosine_centred"] - r["cosine_centred_ci_low"]], [r["cosine_centred_ci_high"] - r["cosine_centred"]]],
                    fmt="s", mfc="white", color=cols[i], capsize=3, ms=5)
    ax.set_title("Cosine: raw (o), centred (square)", fontsize=8)
    ax = axes[2]
    for i, r in enumerate(ds_rows):
        ax.errorbar(i, r["knn_jaccard_k10"], yerr=[[r["knn_jaccard_k10"] - r["knn_jaccard_k10_ci_low"]], [r["knn_jaccard_k10_ci_high"] - r["knn_jaccard_k10"]]],
                    fmt="o", color=cols[i], capsize=3, ms=5)
        ax.plot([i - 0.25, i + 0.25], [r["knn_chance_k10"]] * 2, color="0.35", lw=1.2, ls="--")
    ax.set_title("kNN Jaccard k=10 (dashed: chance)", fontsize=8)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([DATASET_LABELS[d] for d in DATASET_ORDER], fontsize=7)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
    fig.suptitle("Dataset-level geometry preserved between Full and EAF (95% case-clustered CI)", fontsize=8.5, y=1.03)
    _save(fig, out_dir, "geometry_global")
    plt.close(fig)


def plot_tile_sensitivity(res: dict, out_dir: Path) -> None:
    plt = _mpl()
    frames = res["frames"]
    cols = [("cosine", "Cosine Full-EAF", "dataset_geometry"), ("jaccard_k10", "kNN Jaccard k=10", "dataset_geometry"),
            ("abs_shift", "|score shift|", None)]
    dss = [d for d in DATASET_ORDER if (d, "dataset_geometry") in frames]
    fig, axes = plt.subplots(len(dss), 3, figsize=(9.5, 2.5 * len(dss)), squeeze=False)
    for i, ds in enumerate(dss):
        for j, (q, title, scope) in enumerate(cols):
            ax = axes[i][j]
            scopes = [(scope, TASK_LABELS.get(scope, "all panel slides"), OI["black"])] if scope else [
                (t, TASK_LABELS[t], TASK_COLOURS[t]) for t in FROZEN_TASKS if (ds, t) in frames]
            for sc, lab, c in scopes:
                df = frames[(ds, sc)]
                ax.scatter(df["n_tiles"], df[q], s=4, alpha=0.25, color=c, lw=0, rasterized=True)
                edges = quartile_edges(df["n_tiles"])
                b = assign_quartile(df["n_tiles"], edges)
                xm = [df.loc[b == k, "n_tiles"].median() for k in range(4)]
                ym = [df.loc[b == k, q].median() for k in range(4)]
                ax.plot(xm, ym, color=c, lw=1.4, marker="o", ms=4, mfc="white", label=lab)
            ax.set_xscale("log")
            ax.grid(color="0.92", lw=0.5)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(title, fontsize=8)
            if i == len(dss) - 1:
                ax.set_xlabel("n_tiles (log)")
            if j == 0:
                ax.set_ylabel(DATASET_LABELS[ds])
            if scope is None:
                ax.legend(fontsize=6, frameon=False, loc="upper right")
    fig.suptitle("Tile-count sensitivity per dataset (points: slides; line: quartile-bin medians; exploratory, confounded with slide size)", fontsize=8.5, y=1.0)
    fig.tight_layout()
    _save(fig, out_dir, "tile_sensitivity")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- orchestration
def write_tile_sensitivity(tables: dict[str, pd.DataFrame], out_dir: Path, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    out_dir = Path(out_dir)
    slides = prepare_slide_table(tables["per_slide_global"], tables["per_slide_knn"])
    res = tile_sensitivity(slides, tables["shifts"], n_boot, seed)
    res["sens"].to_csv(out_dir / "tile_sensitivity.csv", index=False)
    res["bins"].to_csv(out_dir / "tile_sensitivity_bins.csv", index=False)
    res["small"].to_csv(out_dir / "tile_sensitivity_small_vs_rest.csv", index=False)
    plot_tile_sensitivity(res, out_dir)
    return res


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if math.isnan(o) or math.isinf(o) else float(o)
    return o


def build_summary(tables: dict[str, pd.DataFrame], out_dir: Path, source_hashes: dict[str, str], source_dirs: dict[str, str],
                  tile: dict | None, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    out_dir = Path(out_dir)
    rows = build_relation_rows(tables)
    if len(rows) != N_TASKS:
        raise RuntimeError(f"expected {N_TASKS} tasks, got {len(rows)}")
    facts = compute_facts(rows)
    corr = exploratory_correlations(rows)
    relation_table_csv(rows, out_dir / "mechanistic_relation_table.csv")
    (out_dir / "mechanistic_relation_table.md").write_text(relation_table_md(rows), encoding="utf-8")
    (out_dir / "mechanistic_relation_table.tex").write_text(relation_table_tex(rows), encoding="utf-8")
    md = build_summary_md(rows, facts, corr, tile, "; ".join(f"{k}: {v}" for k, v in source_dirs.items()))
    (out_dir / "mechanistic_summary.md").write_text(md, encoding="utf-8")
    plot_mechanistic_overview(rows, out_dir)
    plot_geometry_global(rows, out_dir)
    payload = {
        "n_tasks": N_TASKS, "causal_claims_made": False, "exploratory_correlations_flagged": True,
        "bootstrap": {"n_boot": n_boot, "seed": seed},
        "table": rows, "facts_checked_against_csvs": facts, "sign_agreement": sign_agreement_summary(rows),
        "exploratory_correlations": corr, "exploratory_correlations_note": "exploratory_only; n=6; no p-values; three tasks share one dataset-level geometry",
        "caveats": list(CAVEATS),
        "sources": {"dirs": source_dirs, "sha256": source_hashes, "ignored_dirs": list(IGNORED_DIRS)},
        "tile_sensitivity_run": tile is not None,
        "dataset_level_geometry_note": "CKA, cosine and kNN Jaccard are dataset-level and identical for the three Mut-Het-RCC tasks",
    }
    (out_dir / "mechanistic_summary.json").write_text(json.dumps(_clean(payload), indent=2, allow_nan=False), encoding="utf-8")
    return {"rows": rows, "facts": facts, "corr": corr, "md": md}
