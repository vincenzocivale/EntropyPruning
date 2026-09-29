from __future__ import annotations

import csv
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "data" / "import_tcga_cdr.py"
spec = importlib.util.spec_from_file_location("import_tcga_cdr", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules["import_tcga_cdr"] = mod
spec.loader.exec_module(mod)  # type: ignore[union-attr]

from src.wsi_pipeline import tcga_clinical as tc

HEADER = ["bcr_patient_barcode", "type", "age_at_initial_pathologic_diagnosis", "gender", "ajcc_pathologic_tumor_stage",
          "clinical_stage", "OS", "OS.time", "DSS", "DSS.time", "PFI", "PFI.time"]
ROWS = [
    ["TCGA-AA-0001", "BRCA", 55, "FEMALE", "Stage II", "[Not Applicable]", 1, 100, 0, 100, 1, 50],
    ["TCGA-AA-0002", "COAD", 60, "MALE", "Stage I", "x", 0, 200, None, None, 0, 200],  # DSS #N/A -> None
    ["TCGA-AA-0003", "OV", 60, "FEMALE", "Stage I", "x", 0, 200, 0, 200, 0, 200],     # not in subset
    ["TCGA-AA-0004", "LUSC", 70, "MALE", "Stage IV", "x", 1, "[Not Available]", 1, 5, 1, 5],
]


def _cell(ref, v):
    if v is None:
        return f'<c r="{ref}" t="e"><v>#N/A</v></c>'
    if isinstance(v, (int, float)):
        return f'<c r="{ref}"><v>{v}</v></c>'
    v = str(v).replace("&", "&amp;")
    return f'<c r="{ref}" t="inlineStr"><is><t>{v}</t></is></c>'


def make_xlsx(path: Path, rows=ROWS, header=HEADER) -> Path:
    def col(i):
        return chr(65 + i + 1)  # data starts in column B; column A = unnamed index column like the real CDR
    body = []
    for r_i, row in enumerate([header, *rows], start=1):
        cells = [_cell(f"A{r_i}", None if r_i == 1 else r_i)] if r_i > 1 else []
        cells += [_cell(f"{col(i)}{r_i}", v) for i, v in enumerate(row)]
        body.append(f'<row r="{r_i}">{"".join(cells)}</row>')
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    sheet = f'<worksheet {ns}><sheetData>{"".join(body)}</sheetData></worksheet>'
    notes = (f'<worksheet {ns}><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>note text</t></is></c></row></sheetData></worksheet>')
    wb = (f'<workbook {ns} xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
          '<sheet name="TCGA-CDR" sheetId="1" r:id="rId1"/><sheet name="TCGA-CDR_Notes" sheetId="2" r:id="rId2"/></sheets></workbook>')
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="x" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="x" Target="worksheets/sheet2.xml"/></Relationships>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", wb)
        z.writestr("xl/_rels/workbook.xml.rels", rels)
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        z.writestr("xl/worksheets/sheet2.xml", notes)
    return path


def test_reader_drops_index_column_and_na(tmp_path):
    x = make_xlsx(tmp_path / "t.xlsx")
    assert tc.xlsx_sheet_names(x) == ["TCGA-CDR", "TCGA-CDR_Notes"]
    header, recs = tc.rows_to_records(tc.read_xlsx_sheet(x, "TCGA-CDR"))
    assert header == HEADER and len(recs) == 4
    assert recs[1]["DSS"] is None


def test_extract_subset_and_missing(tmp_path):
    x = make_xlsx(tmp_path / "t.xlsx")
    _, recs = tc.rows_to_records(tc.read_xlsx_sheet(x, "TCGA-CDR"))
    sub, info = tc.extract_cdr_subset(recs)
    assert [r["bcr_patient_barcode"] for r in sub] == ["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0004"]
    assert sub[1]["DSS"] == "" and sub[1]["DSS.time"] == ""
    assert sub[2]["OS.time"] == "" and info["non_numeric_endpoint_tokens"] == {"OS.time": 1}
    assert sub[0]["PFI.time"] == "50"


def test_missing_required_column_raises(tmp_path):
    hdr = [h for h in HEADER if h != "PFI"]
    rows = [[v for h, v in zip(HEADER, r) if h != "PFI"] for r in ROWS]
    x = make_xlsx(tmp_path / "t.xlsx", rows, hdr)
    _, recs = tc.rows_to_records(tc.read_xlsx_sheet(x, "TCGA-CDR"))
    with pytest.raises(ValueError):
        tc.extract_cdr_subset(recs)


def test_run_writes_outputs_and_refuses_overwrite(tmp_path):
    src = tmp_path / "sources"
    src.mkdir()
    x = make_xlsx(src / "TCGA-CDR-SupplementalTableS1.xlsx")
    out = tmp_path / "out"
    prov = mod.run(x, out, src, access_date="2026-01-01")
    rows = list(csv.DictReader((out / "tcga_cdr_survival.csv").open()))
    assert list(rows[0]) == list(tc.OUTPUT_COLUMNS) and len(rows) == 3
    p = json.loads((out / "tcga_cdr_provenance.json").read_text())
    assert p["xlsx_sha256"] == prov["xlsx_sha256"] and p["rows_per_type"]["BRCA"] == 1
    assert p["notes_sheets_text"]["TCGA-CDR_Notes"] == ["note text"]
    assert "TCGA-CDR-SupplementalTableS1.xlsx" in (src / "SHA256SUMS").read_text()
    with pytest.raises(FileExistsError):
        mod.run(x, out, src, access_date="2026-01-01")
