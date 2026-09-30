#!/usr/bin/env python
"""CPU-only, metadata-only readiness audit of SURGEN (SR386) for the PathoBench panel.

What it does (never extracts tiles / features, never trains, never touches a GPU):
  1. reads CZI metadata of every raw slide (pylibCZIrw, see src/wsi_pipeline/czi_reader.py) and decodes a
     <=512 px thumbnail from the lowest resolution of a small deterministic sample (decode check only);
  2. maps every official PathoBench split row (sr386_/<task>/k=all.tsv) to a raw slide by EXACT slide id;
  3. per task: fold structure, unique cases, class / event counts, frozen-rule eligibility preview;
  4. formal appropriateness analysis of the event-only OS task (Harrell vs Uno, IBS degeneracy, selection);
  5. compatibility with the frozen tile recipe (TRIDENT, CONCH v1.5, 20x = 0.5 um/px, 512 px) and
     labelled estimates of tile count / storage / time;
  6. writes a dry-run extraction manifest + readiness table + JSON provenance into a NEW directory.

Usage:
    export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI OMP_NUM_THREADS=8
    python scripts/evaluation/audit_surgen_readiness.py \
        --czi-site-packages <isolated venv>/lib/python3.11/site-packages
The CZI library is NOT installed in eaf_env; --czi-site-packages APPENDS an isolated venv's site-packages
to sys.path (eaf_env packages keep precedence).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()  # BEFORE anything that could import torch

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

DS_REL = Path("datasets/downstream/wsi_level")
RAW_REL = DS_REL / "surgen_v1" / "wsi" / "SR386_WSIs"
ALT_RAW_REL = DS_REL / "surgen_v1" / "wsi" / "Files" / "SR386_WSIs"
LABELS_REL = DS_REL / "surgen_v1" / "wsi" / "SR386_labels.csv"
SPLIT_REL = DS_REL / "pathobench_v1" / "splits" / "sr386_"
OUT_REL = Path("results/audits/surgen_readiness")

# task -> (registry id, task type). Order: molecular, outcome, survival.
TASKS = {
    "braf_mutant_binary": ("pathobench_surgen_braf", "binary_classification"),
    "mmr_loss_binary": ("pathobench_surgen_mmr", "binary_classification"),
    "ras_mutant_binary": ("pathobench_surgen_ras", "binary_classification"),
    "died_within_5_years": ("pathobench_surgen_died_within_5_years", "binary_classification"),
    "OS": ("pathobench_surgen_os", "survival"),
}
DEFAULT_THRESHOLDS = {"cls_excluded_below": 10, "cls_primary": 20, "surv_excluded_below": 20, "surv_primary": 40}
SLIDE_RE = re.compile(r"^SR386_40X_HE_T(\d+)_(\d+)$")
FALLBACK_BYTES_PER_TILE = 3000.0
TARGET_MPP, PATCH_SIZE = 0.5, 512  # frozen recipe: 20x, 512 px, stride 512 (run_pathobench_core_precompute.sh)
STATUS_OS = "survival_uncensored_selected_on_event"


# ------------------------------------------------------------------------------------------- mapping


def case_from_slide_id(slide_id: str) -> str | None:
    m = SLIDE_RE.match(slide_id)
    return m.group(1) if m else None


def discover_raw(raw_dir: Path, suffix: str = ".czi") -> tuple[dict[str, list[Path]], list[Path]]:
    """exact slide id (file stem) -> paths. A stem seen twice (e.g. nested dirs) yields a list of len > 1."""
    index: dict[str, list[Path]] = {}
    others: list[Path] = []
    if not raw_dir.is_dir():
        return index, others
    for p in sorted(raw_dir.rglob("*")):
        if p.is_file():
            if p.suffix.lower() == suffix:
                index.setdefault(p.stem, []).append(p)
            else:
                others.append(p)
    return index, others


def read_split(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def fold_columns(rows: list[dict]) -> list[str]:
    cols = list(rows[0].keys()) if rows else []
    return sorted([c for c in cols if re.fullmatch(r"fold_\d+", c)], key=lambda c: int(c.split("_")[1]))


def map_split_to_raw(slide_ids: list[str], raw_index: dict[str, list[Path]]) -> dict:
    """EXACT id matching only. Never fuzzy/case-insensitive/prefix matching; ambiguity is reported, not resolved."""
    seen: dict[str, int] = {}
    for s in slide_ids:
        seen[s] = seen.get(s, 0) + 1
    unique = list(seen)
    mapped = [s for s in unique if len(raw_index.get(s, [])) == 1]
    ambiguous = [s for s in unique if len(raw_index.get(s, [])) > 1]
    missing = [s for s in unique if s not in raw_index]
    return {
        "n_rows": len(slide_ids), "n_unique_slide_ids": len(unique),
        "mapped": mapped, "missing_raw": missing, "ambiguous": ambiguous,
        "duplicate_split_slide_ids": sorted(s for s, n in seen.items() if n > 1),
    }


def fold_summary(rows: list[dict], case_col: str = "case_id") -> dict:
    """k-fold structure: every case tested exactly once, train/test sizes per fold."""
    cols = fold_columns(rows)
    per_fold, bad_values = [], set()
    tested = {r[case_col]: 0 for r in rows}
    for c in cols:
        vals = [r[c] for r in rows]
        bad_values |= {v for v in vals if v not in ("train", "test")}
        te = [r[case_col] for r in rows if r[c] == "test"]
        for cid in set(te):
            tested[cid] += 1
        per_fold.append({"fold": c, "n_train": sum(v == "train" for v in vals), "n_test": len(te),
                         "n_test_unique_cases": len(set(te))})
    return {
        "fold_cols": cols, "per_fold": per_fold, "unexpected_values": sorted(bad_values),
        "each_case_tested_exactly_once": bool(cols) and all(n == 1 for n in tested.values()),
        "cases_tested_zero_times": sum(n == 0 for n in tested.values()),
        "cases_tested_multiple_times": sum(n > 1 for n in tested.values()),
    }


def eligibility_tier(value: int, excluded_below: int, primary: int) -> str:
    return "excluded" if value < excluded_below else ("primary" if value >= primary else "secondary_low_power")


def eligibility_preview(task_type: str, counts: dict, thr: dict) -> tuple[str, str]:
    """Frozen rules (label counts only): classification = minority unique test cases 10/20, survival = events 20/40."""
    if task_type == "survival":
        n = int(counts.get("events", 0))
        return eligibility_tier(n, thr["surv_excluded_below"], thr["surv_primary"]), f"events={n}"
    if len(counts) < 2:
        return "excluded", "single_class"
    lab = min(counts, key=lambda k: counts[k])
    return eligibility_tier(counts[lab], thr["cls_excluded_below"], thr["cls_primary"]), f"minority_test_cases={counts[lab]} (class {lab})"


def _sf(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------------- label consistency


def _mut(v: str | None) -> bool | None:
    """True = mutated ('M (...)'), False = WT, None = FAIL/missing."""
    v = (v or "").strip()
    if v.upper().startswith("M"):
        return True
    return False if v.upper() == "WT" else None


def derive_label(task: str, lab: dict, ras_rule: str = "any_mutation") -> str | None:
    if task == "mmr_loss_binary":
        return (lab.get("mmr_loss_binary") or "").strip() or None
    if task == "died_within_5_years":
        v = _sf(lab.get("died_within_5_years"))
        return None if v is None else str(int(v))
    if task == "braf_mutant_binary":
        m = _mut(lab.get("braf_mutant_status"))
        return None if m is None else str(int(m))
    if task == "ras_mutant_binary":
        vs = [_mut(lab.get(c)) for c in ("kras_ex_2", "kras_ex_3", "kras_codon_117", "nras_ex_2", "nras_ex_3")]
        if ras_rule == "fail_forces_zero":  # rule inferred from the official split: any failed assay -> 0
            if any(v is None for v in vs):
                return "0"
            return "1" if any(vs) else "0"
        if any(v is True for v in vs):
            return "1"
        return "0" if all(v is False for v in vs) else None  # FAIL and no mutation -> undecidable
    return None


def label_consistency(task: str, split_rows: list[dict], labels: dict[int, dict]) -> dict:
    """Compare the split labels with SR386_labels.csv (join on INTEGER case id: split case_id lost its
    leading zeros for ids < 100 while slide ids keep 3 digits)."""
    out = {"n_rows": len(split_rows), "n_case_not_in_labels": 0, "n_compared": 0, "n_mismatch": 0,
           "n_derivation_undecidable": 0, "mismatch_examples": []}
    for r in split_rows:
        lab = labels.get(int(r["case_id"]))
        if lab is None:
            out["n_case_not_in_labels"] += 1
            continue
        if task == "OS":
            d = _sf(lab.get("days_till_death"))
            exp_ev = "1" if d is not None else None
            got = (r.get("OS_days"), r.get("OS_event"))
            if d is None:
                out["n_derivation_undecidable"] += 1
                continue
            out["n_compared"] += 1
            if _sf(got[0]) != d or got[1] != exp_ev:
                out["n_mismatch"] += 1
                out["mismatch_examples"].append({"case_id": r["case_id"], "split": got, "labels_days": d})
            continue
        if task == "ras_mutant_binary":
            alt = derive_label(task, lab, "fail_forces_zero")
            out["n_mismatch_under_fail_forces_zero_rule"] = out.get("n_mismatch_under_fail_forces_zero_rule", 0) + int(str(r[task]) != alt)
        exp = derive_label(task, lab)
        if exp is None:
            out["n_derivation_undecidable"] += 1
            continue
        out["n_compared"] += 1
        if str(r[task]) != exp:
            out["n_mismatch"] += 1
            out["mismatch_examples"].append({"case_id": r["case_id"], "split": r[task], "labels": exp})
    out["mismatch_examples"] = out["mismatch_examples"][:5]
    return out


# ------------------------------------------------------------------------------- OS formal analysis


def _restricted_harrell(time_: np.ndarray, risk: np.ndarray, tau: float, tol: float = 1e-8) -> tuple[float, float]:
    """Independent O(n^2) reference: all-event Harrell C over anchors with T_i < tau (pairs T_i < T_j)."""
    num = den = 0.0
    n = len(time_)
    for i in range(n):
        if not time_[i] < tau:
            continue
        for j in range(n):
            if time_[i] < time_[j]:
                den += 1
                d = risk[i] - risk[j]
                num += 0.5 if abs(d) <= tol else float(d > 0)
    return (num / den if den else float("nan")), den


def _plain_brier_ibs(time_: np.ndarray, surv: np.ndarray, grid: np.ndarray) -> float:
    bs = np.array([np.mean(((time_ > t).astype(float) - surv[:, k]) ** 2) for k, t in enumerate(grid)])
    return float(np.trapezoid(bs, grid) / (grid[-1] - grid[0]))


def os_uncensored_flag(events: list[float]) -> dict:
    ev = np.asarray(events, dtype=float)
    return {"n": int(len(ev)), "n_events": int(np.sum(ev == 1)), "n_censored": int(np.sum(ev == 0)),
            "uncensored": bool(len(ev) > 0 and np.all(ev == 1))}


def os_metric_degeneracy(time_: np.ndarray, event: np.ndarray, fold_test: list[np.ndarray] | None = None,
                         seed: int = 0) -> dict:
    """Numerical check, with the repo's tcga_survival functions, that with no censoring the IPCW machinery
    collapses (G == 1): Uno == Harrell (tau above all times, in-sample) and IBS == the plain Brier integral."""
    from src.wsi_pipeline import tcga_survival as ts

    time_ = np.asarray(time_, dtype=float)
    event = np.asarray(event).astype(bool)
    rng = np.random.default_rng(seed)
    out: dict = {"n": int(len(time_)), "uncensored": bool(event.all())}
    uniq, G = ts.km_censoring_distribution(time_, event)
    out["km_censoring_G_min"], out["km_censoring_G_max"] = float(G.min()), float(G.max())
    out["G_identically_one"] = bool(np.allclose(G, 1.0))
    risks = {
        "oracle_neg_time": -time_,
        "noisy_oracle": -np.log1p(time_) + rng.normal(0, 1.0, len(time_)),
        "random": rng.normal(size=len(time_)),
    }
    tau_all = float(time_.max() + 1.0)
    tau_q = ts.default_tau(time_)
    rows = []
    for name, r in risks.items():
        h, npairs = ts.harrell_cindex(time_, event, r)
        u, _, tau_eff = ts.uno_cindex(time_, event, time_, event, r, tau=tau_all)
        uq, _, tau_eff_q = ts.uno_cindex(time_, event, time_, event, r, tau=tau_q)
        ref, _ = _restricted_harrell(time_, r, tau_eff_q)
        rows.append({"risk": name, "harrell": h, "uno_tau_above_max": u, "abs_diff_harrell_uno": abs(h - u),
                     "uno_tau_q75": uq, "tau_q75": tau_eff_q, "restricted_harrell_reference_q75": ref,
                     "abs_diff_uno_q75_vs_restricted_harrell": abs(uq - ref), "comparable_pairs": npairs})
    out["in_sample_pooled"] = rows
    out["max_abs_diff_harrell_uno"] = max(x["abs_diff_harrell_uno"] for x in rows)
    out["max_abs_diff_uno_q75_vs_restricted_harrell"] = max(x["abs_diff_uno_q75_vs_restricted_harrell"] for x in rows)
    # per fold (train-fold KM for the censoring distribution, exactly as the panel evaluator does)
    fold_rows = []
    for k, te in enumerate(fold_test or []):
        tr = ~te
        if te.sum() < 2:
            continue
        r = risks["noisy_oracle"]
        h, _ = ts.harrell_cindex(time_[te], event[te], r[te])
        u, _, tau_e = ts.uno_cindex(time_[tr], event[tr], time_[te], event[te], r[te], tau=tau_all)
        # anchors at test times >= tau_eff (= last TRAIN time) are dropped by Uno's truncation
        n_trunc = int(np.sum(time_[te] >= tau_e))
        fold_rows.append({"fold": k, "harrell": h, "uno_tau_above_max": u, "abs_diff": abs(h - u),
                          "tau_eff_last_train_time": tau_e, "n_test_anchors_ge_tau_eff": n_trunc})
    out["per_fold_noisy_oracle"] = fold_rows
    # IBS: plain Brier integral vs repo IPCW implementation (G == 1)
    ibs_rows = []
    for k, te in enumerate(fold_test or []):
        tr = ~te
        km_c = ts.km_censoring_distribution(time_[tr], event[tr])
        grid, why = ts.ibs_time_grid(time_[te], event[te], km_c, tau_q)
        if grid is None:
            ibs_rows.append({"fold": k, "skipped": why})
            continue
        ut = np.sort(np.unique(time_[tr]))
        emp = np.array([(time_[tr] > t).mean() for t in grid])  # null model: empirical survival of the train fold
        surv = np.tile(emp, (int(te.sum()), 1))
        ibs_repo = ts.integrated_brier_score(ts.brier_scores(time_[tr], event[tr], time_[te], event[te], surv, grid), grid)
        ibs_plain = _plain_brier_ibs(time_[te], surv, grid)
        ibs_rows.append({"fold": k, "ibs_repo_ipcw": ibs_repo, "ibs_plain_brier": ibs_plain,
                         "abs_diff": abs(ibs_repo - ibs_plain), "grid": [float(grid[0]), float(grid[-1])],
                         "n_unique_train_times": int(len(ut))})
    out["ibs_null_model_per_fold"] = ibs_rows
    dd = [x["abs_diff"] for x in ibs_rows if "abs_diff" in x]
    out["max_abs_diff_ibs_repo_vs_plain"] = max(dd) if dd else None
    return out


def os_selection_facts(labels: dict[int, dict], os_rows: list[dict]) -> dict:
    """What the label file says about who is in / out of the OS split (selection on the outcome)."""
    d = {c: _sf(l.get("days_till_death")) for c, l in labels.items()}
    alive = [c for c, l in labels.items() if str(l.get("days_till_death", "")).strip().lower() == "alive"]
    dead = [c for c, v in d.items() if v is not None]
    other = [c for c in labels if c not in alive and c not in dead]
    in_os = {int(r["case_id"]) for r in os_rows}
    dead_out = sorted(c for c in dead if c not in in_os)
    times = np.array([float(r["OS_days"]) for r in os_rows]) if os_rows else np.array([])
    dead_days = np.array([d[c] for c in dead]) if dead else np.array([])
    five_y = 5 * 365.25
    late = [c for c in dead if d[c] > five_y]
    return {
        "n_labelled_cases": len(labels), "n_alive_no_followup_date": len(alive), "n_deceased_with_days": len(dead),
        "n_other_or_unparseable_days_till_death": len(other),
        "other_values": {c: labels[c].get("days_till_death") for c in other},
        "n_os_split_cases": len(in_os), "n_deceased_not_in_os_split": len(dead_out), "deceased_not_in_os_split": dead_out,
        "frac_of_labelled_cases_in_os_split": len(in_os) / max(len(labels), 1),
        "frac_alive_of_labelled": len(alive) / max(len(labels), 1),
        "os_days_min": float(times.min()) if len(times) else None, "os_days_median": float(np.median(times)) if len(times) else None,
        "os_days_max": float(times.max()) if len(times) else None, "os_days_mean": float(times.mean()) if len(times) else None,
        "n_os_days_le_0": int(np.sum(times <= 0)),
        "n_deaths_after_5y": len(late),
        "died_within_5_years_label_of_deaths_after_5y": {
            k: sum(str(labels[c].get("died_within_5_years")) == k for c in late)
            for k in sorted({str(labels[c].get("died_within_5_years")) for c in late})},
        "max_days_of_deaths_labelled_died_within_5y_1": (max(d[c] for c in dead if _sf(labels[c].get("died_within_5_years")) == 1)
                                                        if any(_sf(labels[c].get("died_within_5_years")) == 1 for c in dead) else None),
        "all_deaths_labelled_died_within_5y_1": bool(dead) and all(_sf(labels[c].get("died_within_5_years")) == 1 for c in dead),
        "all_alive_labelled_died_within_5y_0": bool(alive) and all(_sf(labels[c].get("died_within_5_years")) == 0 for c in alive),
        "dead_days_max_all_deceased": float(dead_days.max()) if len(dead_days) else None,
    }


OS_RECOMMENDATION = {
    "recommended_status_label": STATUS_OS,
    "recommended_tier": "secondary / exploratory (NOT primary), despite the frozen event-count rule saying primary",
    "frozen_rule_unchanged": True,
    "rationale": [
        "All rows have OS_event=1: no censoring. Patients alive at last follow-up (the majority of the cohort) are absent, "
        "so the sample is conditioned on death within the observation window (selection / survivorship on the outcome).",
        "With G(t) == 1 the IPCW weights are 1: Uno's C equals Harrell's C (restricted to anchors T_i < tau) and IBS is the "
        "ordinary Brier integral; the 'censoring-robust' machinery adds no protection because the selection bias is upstream of it.",
        "Time-to-death among the deceased is a bounded-support regression/ranking problem, not the population OS estimand: "
        "risk scores are never tested against long survivors, and absolute calibration is not transportable.",
    ],
    "interpretable_metrics": [
        "Harrell/Uno C-index as rank concordance of predicted risk with time-to-death among deceased patients (descriptive)",
        "Spearman/Kendall correlation of risk with time-to-death (equivalent information)",
        "IBS / Brier as descriptive calibration on the selected sample only, compared against the null (empirical-survival) model",
    ],
    "not_interpretable": [
        "any claim of 'overall survival prediction' or population-level hazard ratios",
        "cross-cohort comparison with censored OS benchmarks (TCGA, Valentino OS): different estimand",
        "pooling this row with censored survival tasks in a headline survival average",
    ],
    "suggested_reporting": "report under an exploratory 'event-only time-to-death' heading; keep died_within_5_years "
                           "(binary) as the interpretable outcome task, noting alive-with-short-follow-up patients are labelled 0.",
}


# ------------------------------------------------------------------------------------ slide metadata


def _one_metadata(path: str) -> dict:
    from src.wsi_pipeline import czi_reader as cr

    t0 = time.time()
    try:
        m = cr.read_czi_metadata(path)
        m["open_ok"], m["error"] = True, None
    except Exception as exc:  # per-slide failure must not abort the audit
        m = {"path": path, "open_ok": False, "error": repr(exc)[:300], "warnings": []}
        try:
            m["file_size_bytes"] = os.stat(path).st_size
        except OSError:
            pass
    m["metadata_s"] = round(time.time() - t0, 3)
    return m


def collect_metadata(paths: list[Path], workers: int) -> list[dict]:
    if workers <= 1:
        return [_one_metadata(str(p)) for p in paths]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one_metadata, [str(p) for p in paths]))


def thumbnail_checks(slide_paths: dict[str, Path], sample_ids: list[str], out_dir: Path | None, max_px: int = 512) -> list[dict]:
    from src.wsi_pipeline import czi_reader as cr

    rows = []
    for sid in sample_ids:
        t0 = time.time()
        row = {"slide_id": sid, "ok": False}
        try:
            arr = cr.read_thumbnail(slide_paths[sid], max_size=max_px)
            row.update({"shape": list(arr.shape), "mean": float(arr.mean()), "std": float(arr.std()),
                        "non_blank": bool(arr.std() > 1.0 and arr.mean() < 254), "ok": True})
            if out_dir is not None:
                from PIL import Image

                out_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(out_dir / f"{sid}_thumb{max_px}.png")
        except Exception as exc:
            row["error"] = repr(exc)[:300]
        row["decode_s"] = round(time.time() - t0, 3)
        rows.append(row)
    return rows


def deterministic_sample(ids: list[str], n: int = 5) -> list[str]:
    ids = sorted(ids)
    if len(ids) <= n:
        return ids
    return [ids[i] for i in sorted({int(round(x)) for x in np.linspace(0, len(ids) - 1, n)})]


# -------------------------------------------------------------------------- extraction rates (labels)


def derive_rates(root: Path) -> dict:
    """Per-tile / per-slide rates from PREVIOUS extraction runs (read-only): status.tsv durations + tile manifests.
    Everything derived here is an ESTIMATE from other cohorts (different scanners/tissue)."""
    rates: dict = {"source": "logs/pathobench_core_precompute/<latest with DONE>/status.tsv + caches/tile_eaf/*/conch_v15/manifest.csv",
                   "bytes_per_tile": FALLBACK_BYTES_PER_TILE, "conch_s_per_tile": None, "preprocess_s_per_slide": None,
                   "notes": []}
    try:
        runs = sorted((root / "logs" / "pathobench_core_precompute").glob("*/status.tsv"))
        best = None
        for p in reversed(runs):
            rows = list(csv.DictReader(open(p), delimiter="\t"))
            if any(r["status"] == "DONE" and r["stage"] == "02_full_conch" for r in rows):
                best = rows
                rates["status_file"] = str(p)
                break
        cache_map = {"bracs": "bracs_v1", "mut_het_rcc": "mut_het_rcc_v1"}
        per_tile, per_slide_pre = [], []
        for r in best or []:
            ds = r["dataset"]
            if ds not in cache_map or r["status"] != "DONE" or not r["start_time"]:
                continue
            dur = (datetime.fromisoformat(r["end_time"]) - datetime.fromisoformat(r["start_time"])).total_seconds()
            man = root / "caches" / "tile_eaf" / cache_map[ds] / "conch_v15" / "manifest.csv"
            if not man.is_file():
                continue
            m = list(csv.DictReader(open(man)))
            tiles = sum(int(x["n_tiles"]) for x in m if x.get("ok") in ("True", "true", True) and x.get("n_tiles"))
            if r["stage"] == "02_full_conch" and tiles:
                per_tile.append({"dataset": ds, "s_per_tile": dur / tiles, "slides": len(m), "tiles": tiles, "seconds": dur})
            if r["stage"] == "01_preprocess" and dur > 600:  # skip resumed/no-op runs
                per_slide_pre.append({"dataset": ds, "s_per_slide": dur / max(len(m), 1), "slides": len(m), "seconds": dur})
        if per_tile:
            rates["conch_s_per_tile"] = float(np.mean([x["s_per_tile"] for x in per_tile]))
            rates["conch_detail"] = per_tile
        if per_slide_pre:
            rates["preprocess_s_per_slide"] = float(np.mean([x["s_per_slide"] for x in per_slide_pre]))
            rates["preprocess_detail"] = per_slide_pre
        # bytes per tile from a few real caches
        tot_b = tot_t = 0
        man = root / "caches" / "tile_eaf" / "bracs_v1" / "conch_v15" / "manifest.csv"
        if man.is_file():
            for x in list(csv.DictReader(open(man)))[:25]:
                d = Path(x["path"])
                if d.is_dir() and x.get("n_tiles"):
                    tot_b += sum(f.stat().st_size for f in d.iterdir() if f.is_file())
                    tot_t += int(x["n_tiles"])
        if tot_t:
            rates["bytes_per_tile"] = tot_b / tot_t
            rates["bytes_per_tile_source"] = "25 bracs_v1 conch_v15 .npyd (embeddings + coords + final attention)"
    except Exception as exc:
        rates["notes"].append(f"rate derivation failed: {exc!r}")
    return rates


# ------------------------------------------------------------------------------------------- driver


def _git_head(repo: Path) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def _sha256(p: Path) -> str | None:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None


def load_thresholds(repo: Path) -> tuple[dict, list[str]]:
    thr, panel_tasks = dict(DEFAULT_THRESHOLDS), []
    try:
        import tomllib

        cfg = tomllib.loads((repo / "configs/registry/pathobench_panel.toml").read_text())
        e = cfg["eligibility"]
        thr = {"cls_excluded_below": int(e["classification"]["min_minority_cases_excluded_below"]),
               "cls_primary": int(e["classification"]["min_minority_cases_primary"]),
               "surv_excluded_below": int(e["survival"]["min_events_excluded_below"]),
               "surv_primary": int(e["survival"]["min_events_primary"])}
        panel_tasks = [t["split_task"] for t in cfg.get("tasks", []) if t.get("dataset") == "surgen_sr386"]
    except Exception:
        panel_tasks = list(TASKS)
    return thr, panel_tasks


def load_labels(path: Path) -> dict[int, dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {int(r["case_id"]): r for r in csv.DictReader(fh)}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def slide_blockers(m: dict) -> list[str]:
    b = []
    if not m.get("open_ok"):
        found = re.search(r"offset (\d+)", str(m.get("error", "")))
        if found and m.get("file_size_bytes") is not None and int(found.group(1)) > int(m["file_size_bytes"]):
            return ["cannot_open", "truncated_file_suspected"]  # directory offset lies beyond EOF: incomplete download
        return ["cannot_open"]
    if m.get("mpp") is None:
        b.append("missing_mpp")
    if any(str(w).startswith("implausible_mpp") for w in m.get("warnings", [])):
        b.append("implausible_mpp")
    if m.get("is_multi_scene"):
        b.append("multi_scene")
    if not m.get("is_rgb_like"):
        b.append("non_rgb_pixel_type")
    if m.get("mpp_isotropic") is False:
        b.append("anisotropic_mpp")
    return b


def run(args: argparse.Namespace) -> dict:
    repo = Path(__file__).resolve().parents[2]
    root = Path(args.root or os.environ.get("EAF_WSI_ROOT", "")).expanduser()
    if not str(root) or not root.is_dir():
        raise SystemExit("EAF_WSI_ROOT must point to the WSI store (or pass --root)")
    if args.czi_site_packages:
        for sp in args.czi_site_packages:
            if sp not in sys.path:
                sys.path.append(sp)  # APPEND: never shadows eaf_env packages
    out_dir = Path(args.out_dir) if args.out_dir else root / OUT_REL
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out_dir} already exists and is not empty (refusing to overwrite; use a fresh --out-dir)")
    out_dir.mkdir(parents=True, exist_ok=True)

    from src.wsi_pipeline import czi_reader as cr

    thr, panel_tasks = load_thresholds(repo)
    raw_index, raw_others = discover_raw(root / RAW_REL)
    alt_index, alt_others = discover_raw(root / ALT_RAW_REL)
    raw_ids = sorted(raw_index)
    labels = load_labels(root / LABELS_REL)

    # ---- CZI metadata for all raw slides
    reader_ok = cr.backend_available()
    metas: dict[str, dict] = {}
    t0 = time.time()
    if reader_ok:
        paths = [raw_index[s][0] for s in raw_ids]
        for sid, m in zip(raw_ids, collect_metadata(paths, args.workers)):
            metas[sid] = m
    meta_elapsed = time.time() - t0
    thumbs = thumbnail_checks({s: raw_index[s][0] for s in raw_ids}, deterministic_sample(raw_ids, 5), out_dir / "thumbnails") if reader_ok else []

    # ---- splits / mapping / folds
    task_rows, fold_rows, mapping_report, label_checks = [], [], {}, {}
    slide_tasks: dict[str, list[str]] = {}
    slide_case: dict[str, str] = {}
    splits: dict[str, list[dict]] = {}
    for task, (reg_id, ttype) in TASKS.items():
        p = root / SPLIT_REL / task / "k=all.tsv"
        splits[task] = read_split(p) if p.is_file() else []
    all_split_cases = set()
    for task, (reg_id, ttype) in TASKS.items():
        rows = splits[task]
        sids = [r["slide_id"] for r in rows]
        mp = map_split_to_raw(sids, raw_index)
        cases = [r["case_id"] for r in rows]
        case_int = [int(c) for c in cases]
        all_split_cases |= set(case_int)
        pad_stripped = sum(len(c) != 3 for c in cases)
        case_check_bad = [r["slide_id"] for r in rows if case_from_slide_id(r["slide_id"]) is None
                          or int(case_from_slide_id(r["slide_id"])) != int(r["case_id"])]
        slides_per_case: dict[int, set] = {}
        for r in rows:
            slides_per_case.setdefault(int(r["case_id"]), set()).add(r["slide_id"])
        fs = fold_summary(rows) if rows else {"per_fold": [], "each_case_tested_exactly_once": False, "fold_cols": []}
        mapping_report[task] = {
            **{k: (v if not isinstance(v, list) or len(v) <= 20 else v[:20] + [f"... (+{len(v) - 20})"]) for k, v in mp.items() if k != "mapped"},
            "n_mapped_exact": len(mp["mapped"]), "n_unique_cases": len(set(case_int)),
            "slides_per_case_max": max((len(s) for s in slides_per_case.values()), default=0),
            "cases_with_several_slides": sum(len(s) > 1 for s in slides_per_case.values()),
            "case_id_leading_zero_stripped_rows": pad_stripped,
            "case_id_vs_slide_id_disagree_rows": len(case_check_bad),
            "raw_slides_total": len(raw_ids), "raw_slides_not_in_this_split": len(set(raw_ids) - set(mp["mapped"])),
        }
        for r in rows:
            slide_tasks.setdefault(r["slide_id"], []).append(task)
            slide_case[r["slide_id"]] = str(int(r["case_id"])).zfill(3)
        label_checks[task] = label_consistency(task, rows, labels) if rows else {}
        # class / event counts (unique test cases: 5-fold each case tested once -> union over folds == all cases)
        if ttype == "survival":
            fl = os_uncensored_flag([_sf(r["OS_event"]) for r in rows])
            counts = {"events": fl["n_events"], "censored": fl["n_censored"]}
            elig, basis = eligibility_preview(ttype, counts, thr)
        else:
            byc: dict[str, dict] = {}
            for r in rows:
                byc.setdefault(r["case_id"], r)
            counts: dict = {}
            for r in byc.values():
                counts[r[task]] = counts.get(r[task], 0) + 1
            counts = dict(sorted(counts.items()))
            elig, basis = eligibility_preview(ttype, counts, thr)
        for f in fs["per_fold"]:
            fold_rows.append({"task": task, **f})
        ntr = [f["n_train"] for f in fs["per_fold"]]
        nte = [f["n_test"] for f in fs["per_fold"]]
        blockers = []
        if not reader_ok:
            blockers.append("CZI reader (pylibCZIrw) not importable in this environment")
        blockers.append("no tile/feature/WSI caches for surgen_sr386 (CZI never preprocessed)")
        bad = sorted(s for s in mp["mapped"] if reader_ok and not metas.get(s, {}).get("open_ok"))
        if bad:
            blockers.append(f"{len(bad)} mapped slide(s) unreadable/truncated (need re-download): {','.join(b.split('_')[3] for b in bad)}")
        if mp["missing_raw"] or mp["ambiguous"]:
            blockers.append(f"mapping: missing_raw={len(mp['missing_raw'])} ambiguous={len(mp['ambiguous'])}")
        if not fs["each_case_tested_exactly_once"]:
            blockers.append("k-fold structure: a case is not tested exactly once")
        lc = label_checks[task]
        if lc and lc.get("n_mismatch_under_fail_forces_zero_rule", lc.get("n_mismatch", 0)):
            blockers.append(f"labels/split mismatch rows={lc['n_mismatch']}")
        elif lc and lc.get("n_mismatch"):
            blockers.append(f"label-quality note: {lc['n_mismatch']} split rows labelled 0 despite a detected RAS mutation (failed assay forces 0 in official split)")
        next_action = ("Extract tiles+CONCH v1.5 for the union of mapped slides (single shared cache), then evaluate")
        if ttype == "survival":
            elig_preview = f"{elig} ({basis}); RECOMMENDED status={STATUS_OS} (secondary/exploratory): no censoring, selected on event"
            blockers.append("estimand: event-only selected sample (see surgen_os_analysis.json); survival evaluator status NOT a standard OS benchmark")
            next_action = "Do not promote to primary; report as exploratory time-to-death; pair with died_within_5_years"
        else:
            elig_preview = f"{elig} ({basis})"
        task_rows.append({
            "dataset": "surgen_sr386", "task": task, "task_type": ttype, "registry_task_id": reg_id,
            "in_frozen_panel": task in panel_tasks,
            "raw_available": f"{len(raw_ids)} czi in SR386_WSIs",
            "mapped_slides": f"{len(mp['mapped'])}/{mp['n_unique_slide_ids']}",
            "split_samples": len(rows), "n_cases": len(set(case_int)),
            "n_train_test_per_fold": (f"train {min(ntr)}-{max(ntr)} / test {min(nte)}-{max(nte)}; each case tested once={fs['each_case_tested_exactly_once']}"
                                      if ntr else "no split"),
            "class_or_event_counts": json.dumps(counts, sort_keys=True), "eligibility_preview": elig_preview,
            "reader_status": (f"pylibCZIrw {cr.backend_versions().get('pylibCZIrw')} opens {sum(m['open_ok'] for m in metas.values())}/{len(raw_ids)} "
                              "(metadata) ; thumbnails ok " + f"{sum(t['ok'] for t in thumbs)}/{len(thumbs)}; TRIDENT CZIWSI native; NOT installed in eaf_env"
                              if reader_ok else "NO_CZI_READER_IMPORTABLE"),
            "blockers": " | ".join(blockers), "next_action": next_action,
        })

    # ---- OS analysis
    os_rows = splits["OS"]
    os_block: dict = {}
    if os_rows:
        t_ = np.array([float(r["OS_days"]) for r in os_rows])
        e_ = np.array([float(r["OS_event"]) for r in os_rows]) == 1
        folds = [np.array([r[c] == "test" for r in os_rows]) for c in fold_columns(os_rows)]
        os_block = {
            "uncensored_detection": os_uncensored_flag([r["OS_event"] for r in os_rows]),
            "metric_degeneracy": os_metric_degeneracy(t_, e_, folds),
            "selection": os_selection_facts(labels, os_rows),
            "label_column_OS_meaning": "OS (task_col) = quartile-of-time x event bin (8 classes in config; only the 4 event=1 bins occur): "
                                       "a stratification label, not the target. Target = OS_days with OS_event.",
            "os_bin_counts": {k: sum(r["OS"] == k for r in os_rows) for k in sorted({r["OS"] for r in os_rows})},
            "recommendation": OS_RECOMMENDATION,
            "eligibility_by_frozen_rule": eligibility_preview("survival", {"events": int(e_.sum())}, thr),
        }

    # ---- compatibility / estimates
    rates = derive_rates(root)
    tf = args.tissue_fraction
    manifest_rows, meta_rows = [], []
    for sid in raw_ids:
        m = metas.get(sid, {"open_ok": False, "error": "reader unavailable", "warnings": []})
        plan = cr.plan_tiles(m["width"], m["height"], m.get("mpp"), TARGET_MPP, PATCH_SIZE, tf) if m.get("open_ok") else {}
        bl = slide_blockers(m) if reader_ok else ["reader_unavailable"]
        tasks_using = sorted(slide_tasks.get(sid, []))
        est_tiles = plan.get("est_tiles")
        manifest_rows.append({
            "slide_id": sid, "case_id": (case_from_slide_id(sid) or "").zfill(3), "path": str(raw_index[sid][0]), "format": "czi",
            "width": m.get("width"), "height": m.get("height"), "mpp": m.get("mpp"), "n_levels": m.get("n_levels"),
            "est_tiles": est_tiles,
            "est_gb": (round(est_tiles * rates["bytes_per_tile"] / 1e9, 4) if est_tiles is not None else None),
            "tasks_using": ";".join(tasks_using),
            "in_frozen_panel_tasks": ";".join(t for t in tasks_using if t in panel_tasks),
            "blockers": ";".join(bl),
            "file_size_gb": round(raw_index[sid][0].stat().st_size / 1e9, 3),
            "downsample_to_20x": (round(plan["downsample_to_target"], 4) if plan.get("downsample_to_target") else None),
            "needs_resize_from_pyramid_level": plan.get("needs_resize"), "pyramid_level_for_20x": plan.get("pyramid_level_for_target"),
            "est_grid_tiles_no_tissue_filter": plan.get("grid_tiles"),
            "est_conch_gpu_h": (round(est_tiles * rates["conch_s_per_tile"] / 3600, 4) if est_tiles is not None and rates["conch_s_per_tile"] else None),
            "objective_magnification": m.get("objective_nominal_magnification"),
            "trident_inferred_mag": cr.trident_magnification_from_mpp(m.get("mpp")),
            "pixel_types": ";".join(m.get("pixel_types", []) or []), "n_scenes": m.get("n_scenes"),
            "mosaic_subblocks_level0": (m.get("level_subblock_counts") or [None])[0],
            "has_thumbnail": m.get("has_thumbnail"), "has_label": m.get("has_label"), "has_macro": m.get("has_macro"),
            "warnings": ";".join(m.get("warnings", [])), "error": m.get("error"),
        })
        meta_rows.append(m)
    fields = ["slide_id", "case_id", "path", "format", "width", "height", "mpp", "n_levels", "est_tiles", "est_gb", "tasks_using",
              "in_frozen_panel_tasks", "blockers", "file_size_gb", "downsample_to_20x", "needs_resize_from_pyramid_level",
              "pyramid_level_for_20x", "est_grid_tiles_no_tissue_filter", "est_conch_gpu_h", "objective_magnification",
              "trident_inferred_mag", "pixel_types", "n_scenes", "mosaic_subblocks_level0", "has_thumbnail", "has_label",
              "has_macro", "warnings", "error"]
    write_csv(out_dir / "surgen_extraction_manifest.csv", fields, manifest_rows)

    audit_fields = ["dataset", "task", "task_type", "registry_task_id", "in_frozen_panel", "raw_available", "mapped_slides",
                    "split_samples", "n_cases", "n_train_test_per_fold", "class_or_event_counts", "eligibility_preview",
                    "reader_status", "blockers", "next_action"]
    write_csv(out_dir / "surgen_readiness_audit.csv", audit_fields, task_rows)
    write_csv(out_dir / "surgen_fold_table.csv", ["task", "fold", "n_train", "n_test", "n_test_unique_cases"], fold_rows)

    # ---- aggregates
    ok_meta = [m for m in metas.values() if m.get("open_ok")]
    used = {s for s, t in slide_tasks.items() if t}
    used_rows = [r for r in manifest_rows if r["slide_id"] in used and r["est_tiles"] is not None]
    tot_tiles_all = sum(r["est_tiles"] for r in manifest_rows if r["est_tiles"] is not None)
    tot_tiles_used = sum(r["est_tiles"] for r in used_rows)

    def _h(tiles):
        return round(tiles * rates["conch_s_per_tile"] / 3600, 2) if rates.get("conch_s_per_tile") else None

    def _dist(vals):
        a = np.array([v for v in vals if v is not None], dtype=float)
        return ({"min": float(a.min()), "p50": float(np.median(a)), "max": float(a.max()), "n": int(len(a))} if len(a) else {})

    compat = {
        "n_raw": len(raw_ids), "n_open_ok": len(ok_meta), "n_open_failed": len(raw_ids) - len(ok_meta),
        "open_failures": {s: m.get("error") for s, m in metas.items() if not m.get("open_ok")},
        "missing_mpp": [s for s, m in metas.items() if m.get("open_ok") and m.get("mpp") is None],
        "mpp": _dist([m.get("mpp") for m in ok_meta]),
        "mpp_anisotropic": [s for s, m in metas.items() if m.get("open_ok") and m.get("mpp_isotropic") is False],
        "objective_magnifications": sorted({str(m.get("objective_nominal_magnification")) for m in ok_meta}),
        "trident_inferred_mag_counts": {str(k): sum(cr.trident_magnification_from_mpp(m.get("mpp")) == k for m in ok_meta)
                                        for k in sorted({cr.trident_magnification_from_mpp(m.get("mpp")) for m in ok_meta}, key=str)},
        "downsample_to_20x": _dist([r["downsample_to_20x"] for r in manifest_rows]),
        "n_slides_needing_non_pow2_resize": sum(bool(r["needs_resize_from_pyramid_level"]) for r in manifest_rows),
        "n_multi_scene": sum(bool(m.get("is_multi_scene")) for m in ok_meta),
        "n_mosaic_single_scene": sum(bool(m.get("is_mosaic")) and not m.get("is_multi_scene") for m in ok_meta),
        "pixel_types": sorted({p for m in ok_meta for p in m.get("pixel_types", [])}),
        "n_non_rgb": sum(not m.get("is_rgb_like") for m in ok_meta),
        "n_levels_distribution": {str(k): sum(m.get("n_levels") == k for m in ok_meta) for k in sorted({m.get("n_levels") for m in ok_meta})},
        "level_downsample_sets": sorted({",".join(str(int(d)) if float(d).is_integer() else str(d) for d in m.get("level_downsamples", [])) for m in ok_meta}),
        "width": _dist([m.get("width") for m in ok_meta]), "height": _dist([m.get("height") for m in ok_meta]),
        "gigapixels": _dist([m["width"] * m["height"] / 1e9 for m in ok_meta]),
        "file_size_gb": _dist([m["file_size_bytes"] / 1e9 for m in ok_meta]),
        "total_file_size_tb": round(sum(m["file_size_bytes"] for m in ok_meta) / 1e12, 3),
        "n_with_thumbnail_attachment": sum(bool(m.get("has_thumbnail")) for m in ok_meta),
        "n_with_label_attachment": sum(bool(m.get("has_label")) for m in ok_meta),
        "n_with_macro_attachment": sum(bool(m.get("has_macro")) for m in ok_meta),
        "slides_with_blockers": {r["slide_id"]: r["blockers"] for r in manifest_rows if r["blockers"]},
        "metadata_wall_s": round(meta_elapsed, 1), "thumbnail_checks": thumbs,
    }
    estimates = {
        "LABEL": "ESTIMATES only. tile count = grid tiles at 512 px / 0.5 um (from width x height x mpp) x assumed tissue fraction; "
                 "rates are from other cohorts (BRACS, MUT-HET-RCC) on this host; CZI decode cost of real 20x reads NOT measured.",
        "tissue_fraction_assumed": tf, "tissue_fraction_sensitivity_tiles": {
            str(f): int(sum(r["est_grid_tiles_no_tissue_filter"] or 0 for r in manifest_rows) * f) for f in (0.2, 0.3, 0.4, 0.5, 0.6)},
        "rates": rates,
        "est_tiles_all_427": tot_tiles_all, "est_tiles_split_slides": tot_tiles_used, "n_split_slides": len(used_rows),
        "est_full_cache_gb_all_427": round(tot_tiles_all * rates["bytes_per_tile"] / 1e9, 2),
        "est_full_cache_gb_split_slides": round(tot_tiles_used * rates["bytes_per_tile"] / 1e9, 2),
        "est_conch_gpu_hours_all_427": _h(tot_tiles_all), "est_conch_gpu_hours_split_slides": _h(tot_tiles_used),
        "est_preprocess_hours_all_427_at_prev_rate": (round(rates["preprocess_s_per_slide"] * len(raw_ids) / 3600, 2)
                                                      if rates.get("preprocess_s_per_slide") else None),
        "preprocess_caveat": "prev rate is per slide for GrandQC on ~1-10 kilo-tile slides; SURGEN slides are 20-40 Gpx, "
                             "so seg+coords wall time per slide is expected to be materially higher (unmeasured).",
        "est_raw_read_tb": compat["total_file_size_tb"],
    }
    slides_not_in_split = sorted(set(raw_ids) - used)
    global_map = {
        "raw_slide_files": len(raw_ids), "raw_stems_with_multiple_files": [s for s, p in raw_index.items() if len(p) > 1],
        "raw_non_czi_files": [str(p) for p in raw_others][:10],
        "raw_not_in_any_split": len(slides_not_in_split), "raw_not_in_any_split_ids": slides_not_in_split,
        "union_split_slides": len(used),
        "split_slides_missing_raw": sorted(s for s in slide_tasks if s not in raw_index),
        "labels_cases": len(labels),
        "label_cases_absent_from_all_5_splits": sorted(set(labels) - all_split_cases),
        "raw_cases_not_in_labels": sorted(int(case_from_slide_id(s)) for s in raw_ids if case_from_slide_id(s) and int(case_from_slide_id(s)) not in labels),
        "raw_slides_per_case_max": max((sum(1 for s in raw_ids if case_from_slide_id(s) == c) for c in {case_from_slide_id(s) for s in raw_ids}), default=0),
        "raw_ids_not_matching_naming_pattern": [s for s in raw_ids if not SLIDE_RE.match(s)],
        "alt_dir": {"path": str(root / ALT_RAW_REL), "n_czi": len(alt_index), "ids": sorted(alt_index),
                    "sizes_vs_canonical_bytes": {s: [alt_index[s][0].stat().st_size, raw_index[s][0].stat().st_size if s in raw_index else None] for s in alt_index},
                    "note": "alternate copy; must NOT be double counted (size differs from canonical copy -> partial/other version)"},
        "labels_files_identical": (_sha256(root / LABELS_REL) == _sha256(root / DS_REL / "surgen_v1" / "wsi" / "Files" / "SR386_labels.csv")),
    }
    result = {
        "provenance": {
            "generated_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv, "cwd": os.getcwd(), "git_head": _git_head(repo),
            "python": sys.version, "platform": platform.platform(), "reader_versions": cr.backend_versions(),
            "czi_site_packages": args.czi_site_packages, "eaf_wsi_root": str(root), "out_dir": str(out_dir),
            "cpu_only": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch_imported": "torch" in sys.modules},
            "thresholds": thr, "panel_surgen_tasks": panel_tasks,
            "inputs_sha256": {t: _sha256(root / SPLIT_REL / t / "k=all.tsv") for t in TASKS} | {"SR386_labels.csv": _sha256(root / LABELS_REL)},
            "commands": [
                "python -m venv <scratch>/czi_env && <scratch>/czi_env/bin/python -m pip install pylibCZIrw  (isolated; eaf_env untouched)",
                "export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI OMP_NUM_THREADS=8",
                "python scripts/evaluation/audit_surgen_readiness.py --czi-site-packages <scratch>/czi_env/lib/python3.11/site-packages",
            ],
        },
        "mapping_global": global_map, "mapping_per_task": mapping_report, "label_vs_split_consistency": label_checks,
        "tasks": task_rows, "os_analysis": os_block, "compatibility": compat, "estimates": estimates,
        "trident_compat": {
            "native_backend": "trident/wsi_objects/CZIWSI.py (pylibCZIrw); WSIFactory routes .czi automatically; Processor accepts CZI_EXTENSIONS",
            "runtime_gap": "pylibCZIrw is not installed in eaf_env (the interpreter used by scripts/runs/run_pathobench_core_precompute.sh) nor trident_v030",
            "minimal_changes": [
                "pip install pylibCZIrw into the runtime env (pure wheel; needs no conda change) -- requires approval, NOT done here",
                "src/wsi_pipeline/raw_manifest.py: add \"czi\": \".czi\" to _FORMAT_EXTENSIONS (one line) so raw manifests are generated",
                "run TRIDENT with the same frozen recipe (--mag 20 --patch-size 512 [--segmenter hest|grandqc]); mpp is read from CZI metadata",
                "CZIWSI exposes a synthetic 2^k pyramid; 20x needs downsample ~4.497 -> level 2 (ds 4) + custom resize 1.124, handled by "
                "get_best_level_and_custom_downsample (patch_size_src = 2302 px at level 0)",
            ],
            "watch_outs": [
                "TRIDENT WSI._fetch_magnification buckets mpp < 0.16 as 80x (informational; patching/segmentation use mpp)",
                "CZI origin is not (0,0) (x0 = -8 in the probe slide); CZIWSI translates by total_bounding_rectangle",
                "36 Gpx slides: seg pass and 20x reads decode JpgXr sub-blocks; wall time per slide unmeasured",
                "input CONCH manifest must keep --input-mag 20 --input-mpp 0.5 --patch-size 512 --stride 512",
            ],
        },
    }
    (out_dir / "surgen_readiness_audit.json").write_text(json.dumps(result, indent=2, default=str))
    (out_dir / "surgen_os_analysis.json").write_text(json.dumps(os_block, indent=2, default=str))
    write_csv(out_dir / "surgen_slide_metadata.csv", ["slide_id", "width", "height", "origin_x", "origin_y", "mpp_x", "mpp_y", "objective_nominal_magnification",
                                                      "total_magnification", "objective_name", "pixel_types", "n_levels", "level_downsamples", "n_scenes",
                                                      "meta_size_m_mosaic_tiles", "compression", "attachments", "file_size_bytes", "metadata_s"],
              [{**m, "slide_id": s, "pixel_types": ";".join(m.get("pixel_types", []) or []),
                "level_downsamples": ",".join(str(d) for d in m.get("level_downsamples", []) or []),
                "attachments": ";".join(m.get("attachments") or [])} for s, m in metas.items()])
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="WSI store root (default: $EAF_WSI_ROOT)")
    ap.add_argument("--out-dir", default=None, help="fresh output dir (default: <root>/results/audits/surgen_readiness)")
    ap.add_argument("--czi-site-packages", action="append", default=[], help="isolated venv site-packages to APPEND to sys.path")
    ap.add_argument("--workers", type=int, default=4, help="threads for metadata reads")
    ap.add_argument("--tissue-fraction", type=float, default=0.4, help="assumed tissue fraction of the 512px grid (ESTIMATE)")
    ap.add_argument("--overwrite", action="store_true")
    res = run(ap.parse_args(argv))
    from src.wsi_pipeline.cpu_only import assert_no_cuda_initialised

    assert_no_cuda_initialised()
    for t in res["tasks"]:
        print(f"{t['task']:22s} {t['mapped_slides']:>9s} cases={t['n_cases']:<4} {t['class_or_event_counts']:<40s} {t['eligibility_preview'][:60]}")
    c = res["compatibility"]
    print(f"open {c['n_open_ok']}/{c['n_raw']}; thumbs ok {sum(t['ok'] for t in c['thumbnail_checks'])}/{len(c['thumbnail_checks'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
