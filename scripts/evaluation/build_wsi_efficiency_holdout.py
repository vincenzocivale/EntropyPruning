#!/usr/bin/env python
"""Build the frozen, unlabeled HISTAI holdout manifest for wsi_efficiency_v1.

Selection is purely about N_tiles availability/distribution -- no downstream
label or performance signal is read. Two things make this holdout independent
from EAF training:

1. It is drawn only from cases assigned to the "test" split by
   ``assign_case_splits`` (seed=17, train_fraction=0.70, validation_fraction=0.15),
   the exact same deterministic case-disjoint split function used by
   ``scripts/training/distill_wsi_titan.py``/``train_wsi_eaf.py``. Cases used
   for EAF training/validation (train/validation splits) are excluded.
2. Within that test pool, only slides with a real, already-cached ``n_tiles``
   value (status == "complete" in the existing FF/full_tile__full_wsi TITAN
   cache manifests under caches/wsi_eaf/histai_core_v1/conch_v15__titan/<cohort>/
   manifest.csv) are eligible -- this reuses already-computed metadata, no
   inference or fresh WSI reads are performed.

Stratification: N_tiles quartiles (Q1 small .. Q4 very-large) computed over
the eligible pool; a fixed number of slides is sampled per quartile with a
dedicated selection seed, independent of the split seed.

Output: a CSV manifest + its sha256, plus a small JSON summary of the
quartile breakdown (this is what the entrypoint's --dry-run prints and what
provenance.json embeds).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data.wsi.splits import assign_case_splits  # noqa: E402

# TCGA/CPTAC/PathoBench cohorts must never leak into this holdout. HISTAI
# cohort directory names all start with "HISTAI-"; this is a defensive guard,
# not the primary selection mechanism (the FF TITAN cache root itself only
# contains HISTAI cohorts for histai_core_v1).
FORBIDDEN_PREFIXES = ("TCGA-", "CPTAC-", "tcga", "cptac")
HISTAI_COHORT_PREFIX = "HISTAI-"

DEFAULT_FF_CACHE_ROOT = "caches/wsi_eaf/histai_core_v1/conch_v15__titan"
DEFAULT_SPLIT_SEED = 17
DEFAULT_TRAIN_FRACTION = 0.70
DEFAULT_VALIDATION_FRACTION = 0.15
DEFAULT_SELECTION_SEED = 2026
DEFAULT_PER_QUARTILE = 8  # -> up to 32 slides total, capped by availability

QUARTILE_LABELS = ["Q1_small", "Q2_medium", "Q3_large", "Q4_very_large"]


def _case_id_from_slide_id(slide_id: str) -> str:
    # slide_id format: "<cohort>__case_XXXX__slide_..." -- case_id is the
    # cohort-scoped case token, matching corpora.py's own case_ convention.
    parts = slide_id.split("__")
    case_part = next((p for p in parts if p.startswith("case_")), None)
    if case_part is None:
        raise ValueError(f"Cannot parse case_id from slide_id={slide_id!r}")
    return case_part


def load_eligible_pool(eaf_wsi_root: Path, ff_cache_root: str) -> pd.DataFrame:
    """Read n_tiles for every *already-cached* (status == complete) HISTAI slide."""
    root = eaf_wsi_root / ff_cache_root
    if not root.is_dir():
        raise FileNotFoundError(f"FF TITAN cache root not found: {root}")
    rows: list[dict] = []
    for cohort_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cohort = cohort_dir.name
        if not cohort.startswith(HISTAI_COHORT_PREFIX):
            # Defensive: this benchmark is HISTAI-only.
            continue
        manifest_path = cohort_dir / "manifest.csv"
        if not manifest_path.is_file():
            continue
        with manifest_path.open(newline="", encoding="utf-8") as handle:
            for record in csv.DictReader(handle):
                if record.get("status") != "complete":
                    continue
                n_tiles_raw = record.get("n_tiles")
                if not n_tiles_raw:
                    continue
                slide_id = record["slide_id"]
                rows.append(
                    {
                        "slide_id": slide_id,
                        "case_id": _case_id_from_slide_id(slide_id),
                        "project": cohort,
                        "n_tiles": int(float(n_tiles_raw)),
                        "cache_path": record.get("path", ""),
                    }
                )
    if not rows:
        raise RuntimeError(f"No complete-status slides with n_tiles found under {root}")
    return pd.DataFrame(rows)


def restrict_to_test_split(
    table: pd.DataFrame,
    *,
    split_seed: int,
    train_fraction: float,
    validation_fraction: float,
) -> pd.DataFrame:
    """Keep only cases assigned to the deterministic 'test' split.

    Uses the exact same case-disjoint split function as EAF WSI training
    (src/data/wsi/splits.py::assign_case_splits, split_seed=17 default,
    matching distill_wsi_titan.py's --split-seed default), so this holdout is
    guaranteed disjoint from the train/validation cases used to fit
    Tile-EAF/WSI-EAF.
    """
    split_table = assign_case_splits(
        table,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        seed=split_seed,
    )
    return split_table[split_table["split"] == "test"].drop(columns=["split"])


def assign_quartiles(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    try:
        table["n_tiles_quartile"] = pd.qcut(
            table["n_tiles"], q=4, labels=QUARTILE_LABELS, duplicates="drop"
        )
    except ValueError:
        # Degenerate distribution (too few distinct values) -- fall back to
        # rank-based binning so the pipeline never silently drops rows.
        ranks = table["n_tiles"].rank(method="first", pct=True)
        bins = pd.cut(ranks, bins=4, labels=QUARTILE_LABELS, include_lowest=True)
        table["n_tiles_quartile"] = bins
    return table


def select_holdout(
    table: pd.DataFrame,
    *,
    per_quartile: int,
    selection_seed: int,
) -> pd.DataFrame:
    selected = []
    for label in QUARTILE_LABELS:
        group = table[table["n_tiles_quartile"] == label]
        if group.empty:
            continue
        n = min(per_quartile, len(group))
        sampled = group.sample(n=n, random_state=selection_seed)
        selected.append(sampled)
    if not selected:
        raise RuntimeError("No quartile produced any eligible slide")
    out = pd.concat(selected, ignore_index=True)
    return out.sort_values(["n_tiles_quartile", "slide_id"]).reset_index(drop=True)


def assert_no_downstream_leakage(table: pd.DataFrame) -> None:
    for value in table["project"].astype(str):
        lowered = value.lower()
        if any(lowered.startswith(p.lower()) for p in FORBIDDEN_PREFIXES if p not in ("HISTAI-",)):
            raise RuntimeError(f"Downstream cohort leaked into efficiency holdout: {value}")
        if not value.startswith(HISTAI_COHORT_PREFIX):
            raise RuntimeError(f"Non-HISTAI cohort leaked into efficiency holdout: {value}")


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(
    *,
    eaf_wsi_root: Path,
    ff_cache_root: str = DEFAULT_FF_CACHE_ROOT,
    split_seed: int = DEFAULT_SPLIT_SEED,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    selection_seed: int = DEFAULT_SELECTION_SEED,
    per_quartile: int = DEFAULT_PER_QUARTILE,
) -> tuple[pd.DataFrame, dict]:
    pool = load_eligible_pool(eaf_wsi_root, ff_cache_root)
    test_pool = restrict_to_test_split(
        pool,
        split_seed=split_seed,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )
    stratified = assign_quartiles(test_pool)
    holdout = select_holdout(stratified, per_quartile=per_quartile, selection_seed=selection_seed)
    assert_no_downstream_leakage(holdout)

    summary = {
        "n_slides": int(len(holdout)),
        "n_eligible_pool": int(len(pool)),
        "n_test_split_pool": int(len(test_pool)),
        "split_seed": split_seed,
        "train_fraction": train_fraction,
        "validation_fraction": validation_fraction,
        "selection_seed": selection_seed,
        "per_quartile": per_quartile,
        "quartile_counts": {
            label: int((holdout["n_tiles_quartile"] == label).sum()) for label in QUARTILE_LABELS
        },
        "n_tiles_min": int(holdout["n_tiles"].min()),
        "n_tiles_max": int(holdout["n_tiles"].max()),
        "n_tiles_median": float(holdout["n_tiles"].median()),
        "cohorts": sorted(holdout["project"].unique().tolist()),
    }
    return holdout, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eaf-wsi-root",
        type=Path,
        default=Path(os.environ.get("EAF_WSI_ROOT", "")),
        help="$EAF_WSI_ROOT (must be set/exported)",
    )
    parser.add_argument("--ff-cache-root", default=DEFAULT_FF_CACHE_ROOT)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION)
    parser.add_argument("--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION)
    parser.add_argument("--selection-seed", type=int, default=DEFAULT_SELECTION_SEED)
    parser.add_argument("--per-quartile", type=int, default=DEFAULT_PER_QUARTILE)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "configs/registry/efficiency/wsi_efficiency_v1_holdout.csv",
    )
    args = parser.parse_args()

    if not str(args.eaf_wsi_root):
        parser.error("--eaf-wsi-root or $EAF_WSI_ROOT must be set")

    holdout, summary = build(
        eaf_wsi_root=args.eaf_wsi_root,
        ff_cache_root=args.ff_cache_root,
        split_seed=args.split_seed,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        selection_seed=args.selection_seed,
        per_quartile=args.per_quartile,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(args.out, index=False)
    digest = sha256_of_file(args.out)
    (args.out.parent / "wsi_efficiency_v1_holdout.sha256").write_text(f"{digest}  {args.out.name}\n")
    summary["manifest_path"] = str(args.out)
    summary["manifest_sha256"] = digest
    (args.out.parent / "wsi_efficiency_v1_holdout_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
