#!/usr/bin/env python
"""CPU-only audit of BRACS cases whose slides carry different labels (official PathoBench split).

Writes NEW files under $EAF_WSI_ROOT/results/audits/bracs_case_labels/<timestamp>/ (never overwrites):
bracs_case_label_audit.csv, bracs_case_label_summary.csv, bracs_case_label_breakdown.csv (descriptive,
post-hoc, from existing predictions.csv), bracs_case_label_audit.json.

Usage: python scripts/evaluation/audit_bracs_case_labels.py --panel-run <run_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import assert_no_cuda_initialised, enforce_cpu_only  # noqa: E402

enforce_cpu_only()  # before anything that could import torch

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import zipfile  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from src.wsi_pipeline import bracs_case_audit as ba  # noqa: E402

TASKS = ("slidelevel_coarse", "slidelevel_fine")
SPLITS_REL = "datasets/downstream/wsi_level/pathobench_v1/splits/bracs"
XLSX_REL = "datasets/downstream/wsi_level/bracs_v1/histoimage.na.icar.cnr.it/BRACS.xlsx"
DEFAULT_RUN = "results/wsi_evaluation/pathobench_panel/pathobench_panel_v1/20260930T082408Z__full_vs_eaf_keep15"


def read_xlsx_rows(path: Path) -> list[list]:
    from src.wsi_pipeline.bracs_metadata import _read_shared_strings, _read_sheet_rows
    with zipfile.ZipFile(path) as z:
        return _read_sheet_rows(z, "xl/worksheets/sheet1.xml", _read_shared_strings(z))


def run(root: Path, run_dir: Path, out_base: Path, stamp: str | None = None) -> Path:
    out = out_base / (stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=False)
    xlsx = root / XLSX_REL
    xrows = read_xlsx_rows(xlsx) if xlsx.exists() else None
    pred_path = run_dir / "predictions.csv"
    preds = list(csv.DictReader(open(pred_path, newline=""))) if pred_path.exists() else []
    audit_rows, summ_rows, brk_rows, js = [], [], [], {}
    for task in TASKS:
        rows = ba.read_split(root / SPLITS_REL / task / "k=all.tsv", task)
        audit_rows += ba.case_audit_rows(rows, task, task)
        summ_rows += ba.summary_rows(rows, task, task)
        cd = ba.case_disjointness(rows)
        js[task] = {"case_disjoint_all_folds": cd["case_disjoint"], "per_fold_cases_split": cd["per_fold"], "violations": cd["violations"],
                    "metadata_check": ba.check_metadata(rows, task, task, xrows) if xrows else None}
        dis = {r["case_id"] for r in audit_rows if r["task"] == task and r["n_distinct_labels"] > 1}
        if preds:
            brk_rows += ba.breakdown((r for r in preds if r["dataset"] == "bracs"), dis, task)
            sa = [r for r in csv.DictReader(open(run_dir / "split_audit.csv", newline="")) if r["dataset"] == "bracs" and r["task"] == task]
            js[task]["panel_split_audit_case_overlap_train_test"] = {r["fold"]: int(r["case_overlap_train_test"]) for r in sa}
            js[task]["panel_predictions_case_ids_match_split"] = all(
                {s["slide_id"]: s["case_id"] for s in rows}.get(r["sample_id"]) == r["case_id"]
                for r in preds if r["dataset"] == "bracs" and r["task"] == task)
    ba.write_csv(out / "bracs_case_label_audit.csv", audit_rows,
                 [k for k in audit_rows[0] if True])
    ba.write_csv(out / "bracs_case_label_summary.csv", summ_rows)
    if brk_rows:
        ba.write_csv(out / "bracs_case_label_breakdown.csv", brk_rows)
    with open(out / "bracs_case_label_audit.json", "x") as f:
        json.dump(js, f, indent=2, default=str)
    assert_no_cuda_initialised()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--panel-run", default=None)
    ap.add_argument("--out-base", default=None)
    a = ap.parse_args()
    if not a.root:
        ap.error("EAF_WSI_ROOT / --root required")
    root = Path(a.root)
    out = run(root, Path(a.panel_run) if a.panel_run else root / DEFAULT_RUN,
              Path(a.out_base) if a.out_base else root / "results/audits/bracs_case_labels")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
