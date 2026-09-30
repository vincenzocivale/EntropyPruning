"""Metadata / file-listing audit of the partial local PANDA download (CPU only, no slide decoding).

Pure functions (numpy only). Decision criteria are defined here BEFORE results are read
(``CRITERIA``); the runner only evaluates them.
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

CLASSES = (0, 1, 2, 3, 4, 5)
SEED = 20260930
N_PERM = 10_000

# Exploratory-use criteria, fixed a priori (thresholds), evaluated on the audit.
CRITERIA = {
    "C1_test_coverage_ge_0.5": "local slides in official TEST role >= 50% of official test slides",
    "C2_min_class_test_ge_20": "every ISUP class has >= 20 local test cases (frozen 'primary' threshold)",
    "C3_isup_perm_p_ge_0.05": "permutation test of ISUP class mix vs random 1827-of-9555 subsets: p >= 0.05",
    "C4_provider_perm_p_ge_0.05": "permutation test of data-provider mix: p >= 0.05",
    "C5_id_prefix_perm_p_ge_0.05": "permutation test of first-hex-char id distribution: p >= 0.05",
    "C6_train_coverage_ge_0.5": "local slides in official TRAIN role >= 50% of official train slides",
}


def classify_files(names: list[str]) -> dict[str, Any]:
    """Separate images from masks and unrelated files; report duplicate image ids."""
    images, masks, other = [], [], []
    for n in names:
        low = n.lower()
        if low.endswith((".tiff", ".tif")):
            stem = n.rsplit(".", 1)[0]
            (masks if stem.endswith("_mask") else images).append(stem[:-5] if stem.endswith("_mask") else stem)
        else:
            other.append(n)
    dup = sorted(k for k, v in Counter(images).items() if v > 1)
    return {"images": sorted(set(images)), "n_image_files": len(images), "mask_ids": sorted(set(masks)),
            "n_mask_files": len(masks), "unrelated": sorted(other), "duplicate_image_ids": dup}


def id_overlap(local_ids: set[str], official_ids: set[str], meta_ids: set[str] | None = None) -> dict[str, Any]:
    inter = local_ids & official_ids
    out = {"n_local_image_ids": len(local_ids), "n_official": len(official_ids), "n_local_in_official": len(inter),
           "n_local_not_official": len(local_ids - official_ids), "n_missing": len(official_ids - local_ids),
           "local_not_official_ids": sorted(local_ids - official_ids)}
    if meta_ids is not None:
        out["n_local_not_official_but_in_train_csv"] = len((local_ids - official_ids) & meta_ids)
    return out


def read_official(tsv: Path) -> list[dict]:
    with open(tsv, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return [{"slide_id": r["slide_id"], "role": r["fold_0"], "isup": int(r["isup_grade"])} for r in rows]


def read_meta(csv_path: Path) -> dict[str, dict]:
    with open(csv_path, newline="") as fh:
        return {r["image_id"]: {"provider": r.get("data_provider", ""), "gleason": r.get("gleason_score", ""),
                                "isup": r.get("isup_grade", "")} for r in csv.DictReader(fh)}


def build_table(official: list[dict], meta: dict[str, dict], local_ids: set[str]) -> list[dict]:
    out = []
    for r in official:
        m = meta.get(r["slide_id"], {})
        out.append({**r, "provider": m.get("provider", "unknown") or "unknown", "gleason": m.get("gleason", ""),
                    "in_local": r["slide_id"] in local_ids})
    return out


def coverage_table(rows: list[dict], key: str, values=None) -> list[dict]:
    """Per (role x value) and per value overall: official vs local counts."""
    vals = list(values) if values is not None else sorted({r[key] for r in rows}, key=str)
    n_loc, n_off = sum(r["in_local"] for r in rows), len(rows)
    out = []
    for role in ["ALL"] + sorted({r["role"] for r in rows}):
        sub = [r for r in rows if role == "ALL" or r["role"] == role]
        s_off, s_loc = len(sub), sum(r["in_local"] for r in sub)
        for v in vals:
            o = sum(1 for r in sub if r[key] == v)
            l = sum(1 for r in sub if r[key] == v and r["in_local"])
            exp = s_loc * o / s_off if s_off else 0.0
            out.append({"role": role, "key": key, "value": v, "n_official": o, "n_local": l,
                        "coverage": l / o if o else float("nan"), "expected_under_random": exp,
                        "deviation": l - exp,
                        "local_prop": l / s_loc if s_loc else float("nan"),
                        "official_prop": o / s_off if s_off else float("nan")})
    return out


def distribution_distance(local_counts: list[int], official_counts: list[int]) -> dict[str, float]:
    """TVD, chi-square (local vs official proportions), Cramer's V of the 2 x K (local/official-remainder) table."""
    lc, oc = np.asarray(local_counts, float), np.asarray(official_counts, float)
    n_l, n_o = lc.sum(), oc.sum()
    tvd = 0.5 * float(np.abs(lc / n_l - oc / n_o).sum())
    exp = oc / n_o * n_l
    m = exp > 0
    chi2 = float((((lc - exp) ** 2)[m] / exp[m]).sum())
    rest = oc - lc  # 2 x K: local vs not-local
    tab = np.vstack([lc, rest])
    tot = tab.sum()
    e2 = np.outer(tab.sum(1), tab.sum(0)) / tot
    mm = e2 > 0
    chi2_tab = float((((tab - e2) ** 2)[mm] / e2[mm]).sum())
    k = min(tab.shape) - 1
    v = math.sqrt(chi2_tab / (tot * k)) if k and tot else float("nan")
    return {"tvd": tvd, "chi2_gof": chi2, "df": int((exp > 0).sum() - 1), "cramers_v": v}


def _chi2(counts: np.ndarray, p: np.ndarray, n: int) -> float:
    exp = p * n
    m = exp > 0
    return float((((counts - exp) ** 2)[m] / exp[m]).sum())


def permutation_test(codes: np.ndarray, n_local: int, n_cat: int, seed: int = SEED, n_perm: int = N_PERM,
                     observed_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Compare the local subset's category mix with random ``n_local``-subsets of the official set.

    ``codes``: integer category per official slide (0..n_cat-1). Statistic: chi-square GOF vs official
    proportions. Also per-category two-sided empirical p of the count. Deterministic for a fixed seed.
    """
    codes = np.asarray(codes)
    n = len(codes)
    p = np.bincount(codes, minlength=n_cat) / n
    obs = np.bincount(codes[observed_mask], minlength=n_cat)
    obs_stat = _chi2(obs, p, n_local)
    rng = np.random.default_rng(seed)
    sims = np.empty((n_perm, n_cat), dtype=np.int32)
    for i in range(n_perm):
        sims[i] = np.bincount(codes[rng.choice(n, n_local, replace=False)], minlength=n_cat)
    exp = p * n_local
    stats = (((sims - exp) ** 2) / np.where(exp > 0, exp, 1)).sum(1)
    pval = float((1 + (stats >= obs_stat - 1e-12).sum()) / (n_perm + 1))
    dev = np.abs(sims - exp)
    per = []
    for c in range(n_cat):
        pc = float((1 + (dev[:, c] >= abs(obs[c] - exp[c]) - 1e-12).sum()) / (n_perm + 1))
        per.append({"category": c, "observed": int(obs[c]), "expected": float(exp[c]),
                    "deviation": float(obs[c] - exp[c]), "sim_sd": float(sims[:, c].std()),
                    "z": float((obs[c] - exp[c]) / sims[:, c].std()) if sims[:, c].std() > 0 else 0.0,
                    "p_two_sided": pc})
    return {"seed": seed, "n_perm": n_perm, "n_local": n_local, "n_official": n, "chi2_observed": obs_stat,
            "chi2_sim_mean": float(stats.mean()), "p_value": pval, "per_category": per}


def contiguity_diagnostics(rows: list[dict]) -> dict[str, Any]:
    """Selection-mechanism probes based on id order (alphabetical) of the official list."""
    ids = sorted(r["slide_id"] for r in rows)
    flag = np.array([{r["slide_id"]: r["in_local"] for r in rows}[i] for i in ids], dtype=bool)
    idx = np.flatnonzero(flag)
    runs = int((np.diff(flag.astype(int)) == 1).sum() + (1 if flag[0] else 0))
    n1, n0 = int(flag.sum()), int((~flag).sum())
    mu = 2 * n1 * n0 / (n1 + n0) + 1
    sd = math.sqrt((mu - 1) * (mu - 2) / (n1 + n0 - 1))
    # 'runs' counted are runs of ones; total runs = ones-runs + zeros-runs ~ 2*ones-runs +-1
    total_runs = int((np.diff(flag.astype(int)) != 0).sum() + 1)
    z = (total_runs - mu) / sd if sd else float("nan")
    first, last = ids[int(idx[0])], ids[int(idx[-1])]
    return {"n_local": n1, "first_local_id_alpha": first, "last_local_id_alpha": last,
            "alpha_span_fraction": float((idx[-1] - idx[0] + 1) / len(ids)),
            "wald_wolfowitz_total_runs": total_runs, "wald_wolfowitz_z": float(z),
            "note": "|z|>>2 would indicate non-random clustering along the alphabetical id order; contiguous "
                    "block would give ~2 runs"}


def prefix_codes(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    chars = sorted({r["slide_id"][0] for r in rows})
    ix = {c: i for i, c in enumerate(chars)}
    return np.array([ix[r["slide_id"][0]] for r in rows]), chars


def eligibility(test_counts_by_class: dict[int, int]) -> dict[str, Any]:
    vals = [test_counts_by_class.get(c, 0) for c in CLASSES]
    m = min(vals) if vals else 0
    tier = "excluded" if m < 10 else ("secondary_low_power" if m < 20 else "primary")
    return {"minority_test_cases": m, "tier": tier, "test_counts": dict(zip(CLASSES, vals))}


def per_role_class_counts(rows: list[dict], only_local: bool) -> dict[str, dict[int, int]]:
    out: dict[str, dict[int, int]] = {}
    for r in rows:
        if only_local and not r["in_local"]:
            continue
        out.setdefault(r["role"], Counter())[r["isup"]] += 1
    return {k: dict(v) for k, v in out.items()}
