from __future__ import annotations

import os
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from src.wsi_pipeline.bracs_metadata import load_bracs_patient_mapping

_WSI_LEVEL = Path(os.environ.get("EAF_WSI_ROOT") or "/nonexistent-eaf-wsi-root") / "datasets/downstream/wsi_level"
REAL_XLSX = _WSI_LEVEL / "bracs_v1/histoimage.na.icar.cnr.it/BRACS.xlsx"


def _write_minimal_xlsx(path: Path, rows: list[list[str]]) -> None:
    """Minimal valid OOXML .xlsx with inline (not shared) strings, enough for
    load_bracs_patient_mapping to parse without needing a real xlsx writer."""
    sheet_rows = []
    for r_idx, row in enumerate(rows, start=1):
        cells = "".join(
            f'<c r="{chr(65 + c_idx)}{r_idx}" t="inlineStr"><is><t>{val}</t></is></c>'
            for c_idx, val in enumerate(row)
        )
        sheet_rows.append(f'<row r="{r_idx}">{cells}</row>')
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows)}</sheetData></worksheet>'
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def test_load_bracs_patient_mapping_from_minimal_xlsx(tmp_path: Path) -> None:
    p = tmp_path / "fake.xlsx"
    _write_minimal_xlsx(
        p,
        [
            ["WSI Filename", "Patient Id", "RoI", "WSI label", "Set"],
            ["BRACS_1", "30", "10", "IC", "Training"],
            ["BRACS_2", "30", "11", "IC", "Training"],  # same patient, 2 slides
            ["BRACS_3", "111", "5", "PB", "Testing"],
        ],
    )
    mapping = load_bracs_patient_mapping(p)
    assert mapping == {"BRACS_1": "c30", "BRACS_2": "c30", "BRACS_3": "c111"}


def test_load_bracs_patient_mapping_missing_header_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.xlsx"
    _write_minimal_xlsx(p, [["Wrong", "Header"], ["a", "b"]])
    with pytest.raises(ValueError):
        load_bracs_patient_mapping(p)


@pytest.mark.real_read_only
@pytest.mark.skipif(not REAL_XLSX.exists(), reason="requires the real BRACS.xlsx on this machine")
def test_real_bracs_xlsx_matches_official_split_exactly() -> None:
    import csv

    mapping = load_bracs_patient_mapping(REAL_XLSX)
    assert len(mapping) == 547
    assert len({*mapping.values()}) == 189

    split_path = _WSI_LEVEL / "pathobench_v1/splits/bracs/slidelevel_coarse/k=all.tsv"
    with open(split_path, newline="") as fh:
        split_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(split_rows) == 547
    for row in split_rows:
        assert mapping[row["slide_id"]] == row["case_id"]
