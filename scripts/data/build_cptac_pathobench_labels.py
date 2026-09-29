#!/usr/bin/env python
"""Join Patho-Bench cptac_* split TSVs (case_id,label) with the locally
downloaded CPTAC WSI inventory (custom_list_of_wsis.csv: cohort/case_id/.../<uuid>.dcm)
and emit <labels-root>/<cohort>/labels/<task>.csv (slide_id,label) in the format
evaluate_wsi_downstream.py's discover_tasks() expects. slide_id = the Trident
patch h5 stem (== the DICOM instance uuid), matching what cache_tile/cache_wsi_teacher
will use once CPTAC caching is built.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402


def _roots(root: str | Path | None = None) -> tuple[Path, Path, Path]:
    """(ROOT, CPTAC_ROOT, PATHOBENCH_ROOT) resolved from $EAF_WSI_ROOT at call time."""
    base = StoreLayout.from_root(root).downstream_wsi_level
    return base, base / "cptac_v1", base / "pathobench_v1" / "splits"

COHORT_MAP = {
    "cptac_brca": "CPTAC-BRCA",
    "cptac_coad": "CPTAC-COAD",
    "cptac_lscc": "CPTAC-LSCC",
    "cptac_luad": "CPTAC-LUAD",
}


def load_case_to_slides(cohort_key: str) -> dict[str, list[str]]:
    path = _roots()[1] / "manifests" / f"{cohort_key}_custom_list_of_wsis.csv"
    mapping: dict[str, list[str]] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            wsi = row["wsi"]
            parts = wsi.split("/")
            case_id = parts[1]
            slide_id = Path(parts[-1]).stem
            mapping.setdefault(case_id, []).append(slide_id)
    return mapping


def load_case_labels(tsv_path: Path, task_col: str) -> dict[str, str]:
    """One label per case_id, deduplicated.

    PathoBench's cptac_* split TSVs are PATIENT-LEVEL mutation/status calls,
    but are written with one row per PathoBench "slide" unit (case_id
    repeated across rows like `C3L-00095-21`/`-22`/`-23` for a
    multi-specimen case) -- the label value is identical across all of a
    case's repeated rows (verified for all six affected tasks during the
    Phase 2A audit: 0 inconsistent-label cases found). Deduplicating by
    case_id here (first-seen label wins) is what fixes the root cause: the
    old code joined the FULL per-cohort slide list against EVERY repeated
    split row for a case, re-emitting each real manifest slide once per
    repeated row (N manifest slides x M repeated split rows for that case
    instead of N). Raises if a case's repeated rows ever disagree, rather
    than silently picking one -- that would be a real label conflict, not
    this duplication bug.
    """
    labels: dict[str, str] = {}
    with open(tsv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            case_id = row.get("case_id", "").strip()
            label = row.get(task_col, "").strip()
            if not case_id or label in ("", "nan", "NA"):
                continue
            if case_id in labels and labels[case_id] != label:
                raise ValueError(
                    f"{tsv_path}: case_id={case_id!r} has conflicting labels "
                    f"{labels[case_id]!r} vs {label!r} across repeated split rows"
                )
            labels.setdefault(case_id, label)
    return labels


def main() -> int:
    total_tasks = 0
    total_rows = 0
    for cohort_key, cohort_name in COHORT_MAP.items():
        case_to_slides = load_case_to_slides(cohort_key)
        cohort_dir = _roots()[2] / cohort_key
        if not cohort_dir.is_dir():
            continue
        out_labels_dir = _roots()[0] / cohort_name / "labels"
        out_labels_dir.mkdir(parents=True, exist_ok=True)
        for task_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
            tsv_path = task_dir / "k=all.tsv"
            if not tsv_path.exists():
                continue
            task_col = task_dir.name
            case_labels = load_case_labels(tsv_path, task_col)
            rows: list[tuple[str, str]] = []
            for case_id, label in case_labels.items():
                # One row per REAL manifest slide for this case -- legitimate
                # multi-slide-per-patient cases are preserved (e.g. a case
                # with 2 manifest slides still yields 2 rows, one per slide,
                # each carrying that case's one canonical label).
                for slide_id in case_to_slides.get(case_id, []):
                    rows.append((slide_id, label))
            if not rows:
                continue
            out_path = out_labels_dir / f"{task_col}.csv"
            with open(out_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["slide_id", "label"])
                writer.writerows(rows)
            total_tasks += 1
            total_rows += len(rows)
            print(f"{cohort_name}/{task_col}: {len(rows)} slide,label rows -> {out_path}")
    print(f"done: {total_tasks} task files, {total_rows} total rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
