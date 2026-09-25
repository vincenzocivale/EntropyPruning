"""Regression test for the CPTAC label-duplication bug fixed in Phase 2A.

load_case_labels() must deduplicate PathoBench's per-case repeated split rows
(one row per PathoBench "slide" unit like C3L-00095-21/-22/-23, all sharing
one case-level label) to exactly one label per case_id, while the *join*
against the real CPTAC manifest (which can legitimately have >1 raw WSI per
case) must still emit one row per real manifest slide.
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "data" / "build_cptac_pathobench_labels.py"
spec = importlib.util.spec_from_file_location("build_cptac_pathobench_labels", MODULE_PATH)
build_cptac_pathobench_labels = importlib.util.module_from_spec(spec)
sys.modules["build_cptac_pathobench_labels"] = build_cptac_pathobench_labels
spec.loader.exec_module(build_cptac_pathobench_labels)  # type: ignore[union-attr]


def _write_tsv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def test_load_case_labels_dedups_repeated_case_rows(tmp_path: Path) -> None:
    # Case C3L-0001 repeated 3x (PathoBench per-specimen rows), same label.
    tsv = tmp_path / "k=all.tsv"
    _write_tsv(
        tsv,
        [
            {"case_id": "C3L-0001", "slide_id": "C3L-0001-21", "TASK": "0"},
            {"case_id": "C3L-0001", "slide_id": "C3L-0001-22", "TASK": "0"},
            {"case_id": "C3L-0001", "slide_id": "C3L-0001-23", "TASK": "0"},
            {"case_id": "C3L-0002", "slide_id": "C3L-0002-21", "TASK": "1"},
        ],
        ["case_id", "slide_id", "TASK"],
    )
    labels = build_cptac_pathobench_labels.load_case_labels(tsv, "TASK")
    assert labels == {"C3L-0001": "0", "C3L-0002": "1"}


def test_load_case_labels_raises_on_genuine_label_conflict(tmp_path: Path) -> None:
    tsv = tmp_path / "k=all.tsv"
    _write_tsv(
        tsv,
        [
            {"case_id": "C3L-0001", "slide_id": "C3L-0001-21", "TASK": "0"},
            {"case_id": "C3L-0001", "slide_id": "C3L-0001-22", "TASK": "1"},  # conflicting
        ],
        ["case_id", "slide_id", "TASK"],
    )
    with pytest.raises(ValueError):
        build_cptac_pathobench_labels.load_case_labels(tsv, "TASK")


def test_multiple_real_slides_per_patient_are_preserved(tmp_path: Path, monkeypatch) -> None:
    """The join with the real CPTAC manifest must still emit one row PER
    REAL RAW SLIDE, even though the split-row duplication is collapsed --
    a case with 2 distinct manifest slides yields 2 output rows."""
    root = tmp_path / "wsi_level"
    cptac_root = root / "cptac_v1"
    pathobench_root = root / "pathobench_v1" / "splits"
    (cptac_root / "manifests").mkdir(parents=True)
    (pathobench_root / "cptac_brca" / "TASK").mkdir(parents=True)

    with open(cptac_root / "manifests" / "cptac_brca_custom_list_of_wsis.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["wsi", "mpp"])
        w.writerow(["cptac_brca/C3N-0001/x/y/slideA.dcm", "0.5"])
        w.writerow(["cptac_brca/C3N-0001/x/y/slideB.dcm", "0.5"])  # 2nd real slide, same case
        w.writerow(["cptac_brca/C3N-0002/x/y/slideC.dcm", "0.5"])

    _write_tsv(
        pathobench_root / "cptac_brca" / "TASK" / "k=all.tsv",
        [
            {"case_id": "C3N-0001", "slide_id": "C3N-0001-21", "TASK": "1"},
            {"case_id": "C3N-0001", "slide_id": "C3N-0001-22", "TASK": "1"},  # repeated split row, same case
            {"case_id": "C3N-0002", "slide_id": "C3N-0002-21", "TASK": "0"},
        ],
        ["case_id", "slide_id", "TASK"],
    )

    monkeypatch.setattr(build_cptac_pathobench_labels, "ROOT", root)
    monkeypatch.setattr(build_cptac_pathobench_labels, "CPTAC_ROOT", cptac_root)
    monkeypatch.setattr(build_cptac_pathobench_labels, "PATHOBENCH_ROOT", pathobench_root)
    monkeypatch.setattr(build_cptac_pathobench_labels, "COHORT_MAP", {"cptac_brca": "CPTAC-BRCA"})

    build_cptac_pathobench_labels.main()

    out = root / "CPTAC-BRCA" / "labels" / "TASK.csv"
    with open(out, newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    assert sorted(rows) == [["slideA", "1"], ["slideB", "1"], ["slideC", "0"]]
