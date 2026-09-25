"""BRACS authoritative patient mapping (Phase 2B, Section 5).

Reads `BRACS.xlsx`'s `WSI_Information` sheet (columns `WSI Filename`,
`Patient Id`) -- the dataset's own official metadata -- instead of deriving
patient identity heuristically from the raw `.svs` filename (which
`raw_manifest.py`'s generic glob path does, and which is WRONG for BRACS:
547 raw files but only 189 real patients).

No third-party xlsx library (openpyxl/pandas+engine) is installed in
`eaf_env`; `.xlsx` is a standard OOXML zip, so this reads it directly via
the stdlib `zipfile` + `xml.etree` -- no new dependency required.

Verified against the official PathoBench split (`bracs/slidelevel_coarse/k=all.tsv`):
547/547 slide_ids match, 189 unique patients, and the split's own
`case_id` column is exactly `f"c{patient_id}"` for every row.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_to_idx(col: str) -> int:
    idx = 0
    for c in col:
        idx = idx * 26 + (ord(c) - ord("A") + 1)
    return idx - 1


def _read_shared_strings(z: zipfile.ZipFile) -> list[str]:
    try:
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    return ["".join(t.text or "" for t in si.findall(".//m:t", _NS)) for si in root.findall("m:si", _NS)]


def _read_sheet_rows(z: zipfile.ZipFile, sheet_path: str, shared: list[str]) -> list[list[str | None]]:
    root = ET.fromstring(z.read(sheet_path))
    rows: list[list[str | None]] = []
    for row in root.findall(".//m:row", _NS):
        cells: dict[int, str | None] = {}
        for c in row.findall("m:c", _NS):
            col = re.match(r"([A-Z]+)", c.get("r")).group(1)
            cell_type = c.get("t")
            if cell_type == "inlineStr":
                t_el = c.find("m:is/m:t", _NS)
                value = t_el.text if t_el is not None else None
            else:
                value_el = c.find("m:v", _NS)
                value = value_el.text if value_el is not None else None
                if cell_type == "s" and value is not None:
                    value = shared[int(value)]
            cells[_col_to_idx(col)] = value
        max_col = max(cells) if cells else -1
        rows.append([cells.get(i) for i in range(max_col + 1)])
    return rows


def load_bracs_patient_mapping(xlsx_path: Path, sheet: str = "xl/worksheets/sheet1.xml") -> dict[str, str]:
    """Returns {wsi_filename_stem: patient_id} from BRACS.xlsx's WSI_Information
    sheet (the first sheet). Raises if the expected header columns aren't
    found, rather than silently mis-mapping columns."""
    with zipfile.ZipFile(xlsx_path) as z:
        shared = _read_shared_strings(z)
        rows = _read_sheet_rows(z, sheet, shared)
    if not rows:
        raise ValueError(f"{xlsx_path}: sheet {sheet!r} is empty")
    header = [h.strip() if h else h for h in rows[0]]
    try:
        wsi_col = header.index("WSI Filename")
        patient_col = header.index("Patient Id")
    except ValueError as exc:
        raise ValueError(f"{xlsx_path}: expected 'WSI Filename'/'Patient Id' columns, got header={header}") from exc

    mapping: dict[str, str] = {}
    for row in rows[1:]:
        if len(row) <= max(wsi_col, patient_col):
            continue
        wsi_filename, patient_id = row[wsi_col], row[patient_col]
        if not wsi_filename or not patient_id:
            continue
        mapping[wsi_filename] = f"c{patient_id}"  # matches the official split's case_id convention
    return mapping
