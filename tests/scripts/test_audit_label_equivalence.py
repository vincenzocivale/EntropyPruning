"""Synthetic-fixture tests for the TCGA<->CPTAC label-equivalence audit (no network, no real data)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.wsi_pipeline import label_equivalence as le  # noqa: E402


# ---------------- case-id joining ----------------
def test_normalize_case_id():
    assert le.normalize_case_id("X01BR001") == "01BR001"
    assert le.normalize_case_id("01CO005") == "01CO005"
    assert le.normalize_case_id("C3L-00080-01") == "C3L-00080"
    assert le.normalize_case_id("C3N-01799") == "C3N-01799"
    assert le.normalize_case_id(" CPT000814 ") == "CPT000814"


def test_manifest_parsing():
    wsi = "cptac_brca/01BR001/2.25.1/SM_1.2/3d0a953a-7bb1.dcm"
    assert le.case_from_manifest_wsi(wsi) == "01BR001"
    assert le.slide_id_from_manifest_wsi(wsi) == "3d0a953a-7bb1"


def test_slide_to_case_collapse_and_conflicts():
    s2c = {"s1": "A", "s2": "A", "s3": "B", "s4": "B", "s5": "C"}
    labels = {"s1": 1, "s2": 1, "s3": 0, "s4": 1, "s5": 0, "s6": 1}
    out, conflicts, unresolved = le.slide_labels_to_case_labels(labels, s2c)
    assert out == {"A": 1, "C": 0}
    assert conflicts == ["B"]          # never silently resolved
    assert unresolved == ["s6"]


# ---------------- label derivation ----------------
ROWS = [
    ("c1", "KRAS", "Missense_Mutation"),
    ("c2", "KRAS", "Silent"),
    ("c3", "KRAS", "Splice_Site"),
    ("c3", "TP53", "Missense_Mutation"),
    ("c4", "KRAS", "Splice_Region"),
    ("c5", "TP53", "Nonsense_Mutation"),
]
UNI = ["c1", "c2", "c3", "c4", "c5", "c6"]


def test_mutation_labels_class_sets():
    pa = le.mutation_labels(ROWS, "KRAS", le.PROTEIN_ALTERING, UNI)
    assert pa == {"c1": 1, "c2": 0, "c3": 0, "c4": 0, "c5": 0, "c6": 0}
    ns = le.mutation_labels(ROWS, "KRAS", le.NONSILENT_CODING, UNI)
    assert ns["c3"] == 1 and ns["c4"] == 0 and ns["c2"] == 0
    cb = le.mutation_labels(ROWS, "KRAS", le.CBIOPORTAL_IMPORTED, UNI)
    assert cb["c4"] == 1
    anyr = le.mutation_labels(ROWS, "KRAS", None, UNI)
    assert anyr["c2"] == 1 and anyr["c6"] == 0


def test_mutant_outside_universe_is_kept():
    out = le.mutation_labels([("zz", "KRAS", "Missense_Mutation")], "KRAS", le.NONSILENT_CODING, ["c1"])
    assert out == {"c1": 0, "zz": 1}


def test_msi_status_mapping_drops_no_calls():
    st = {"a": "MSI-H", "b": "MSS", "c": "[Not Available]", "d": "MSI-L", "e": "", "f": "msi_h"}
    assert le.msi_labels_from_status(st) == {"a": 1, "b": 0, "d": 0, "f": 1}


# ---------------- agreement counting ----------------
def test_compare_labels_counts():
    pb = {"a": 1, "b": 0, "c": 1, "d": 0, "only_pb": 1}
    off = {"a": 1, "b": 1, "c": 1, "d": 0, "only_off1": 0, "only_off2": 1}
    c = le.compare_labels(pb, off)
    assert (c.n_cases_compared, c.n_match, c.n_disagree) == (4, 3, 1)
    assert c.n_only_patho_bench == 1 and c.n_only_official == 2
    assert c.disagreements == [{"case_id": "b", "patho_bench_label": 0, "official_label": 1}]
    assert c.agreement == pytest.approx(0.75)
    assert c.only_patho_bench == ["only_pb"] and c.only_official == ["only_off1", "only_off2"]


def test_compare_labels_empty_overlap():
    c = le.compare_labels({"a": 1}, {"b": 1})
    assert c.n_cases_compared == 0 and c.n_match == 0
    assert c.agreement != c.agreement  # NaN


# ---------------- status rules ----------------
def _st(**kw):
    base = dict(evidence_level="regenerated_from_primary", n_cases_compared=100, n_disagree=0,
                definitions_differ=False)
    base.update(kw)
    return le.classify_status(**base)[0]


def test_status_equivalent_requires_identical_definitions_and_full_agreement():
    assert _st() == "equivalent"
    assert _st(definitions_differ=True) == "partially_equivalent"
    assert _st(n_disagree=1) == "partially_equivalent"


def test_status_not_equivalent_paths():
    assert _st(n_disagree=15) == "not_equivalent"                      # 85% < 90%
    assert _st(definitions_differ=True, tcga_flip_fraction=0.25) == "not_equivalent"
    assert _st(definitions_differ=True, tcga_flip_fraction=0.05) == "partially_equivalent"
    assert _st(biological_definition_differs=True) == "not_equivalent"


def test_status_unverifiable():
    assert _st(evidence_level="documented_only") == "unverifiable"
    assert _st(evidence_level="unreachable") == "unverifiable"
    assert _st(n_cases_compared=5) == "unverifiable"
    with pytest.raises(ValueError):
        _st(evidence_level="guess")


def test_agreement_boundary():
    assert _st(n_cases_compared=100, n_disagree=10, definitions_differ=True) == "partially_equivalent"  # 0.90
    assert _st(n_cases_compared=100, n_disagree=11, definitions_differ=True) == "not_equivalent"


# ---------------- driver on a synthetic root ----------------
def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_patho_bench_loader_joins_via_manifest(tmp_path):
    from scripts.evaluation import audit_label_equivalence as drv

    wl = tmp_path / drv.WSI_LEVEL
    _write(wl / "cptac_v1/manifests/cptac_coad_custom_list_of_wsis.csv",
           "wsi,mpp\ncptac_coad/01CO001/st/se/uuid-a.dcm,0.25\ncptac_coad/01CO001/st/se/uuid-b.dcm,0.25\n"
           "cptac_coad/01CO002/st/se/uuid-c.dcm,0.25\n")
    _write(wl / "CPTAC-COAD/labels/KRAS_mutation.csv", "slide_id,label\nuuid-a,1\nuuid-b,1\nuuid-c,0\nuuid-x,1\n")
    t = next(x for x in drv.TASKS if x["task_id"].endswith("crc_kras"))
    labels, info = drv.load_patho_bench_case_labels(tmp_path, t)
    assert labels == {"01CO001": 1, "01CO002": 0}
    assert info["unresolved_slide_ids"] == 1 and info["conflicting_cases"] == []
    assert info["n_label_rows"] == 4


def test_official_labels_kras_from_synthetic_maf(tmp_path):
    from scripts.evaluation import audit_label_equivalence as drv

    d = tmp_path / drv.DATAHUB / "coad_cptac_2019"
    _write(d / "data_mutations.txt",
           "#comment\nHugo_Symbol\tVariant_Classification\tTumor_Sample_Barcode\n"
           "KRAS\tMissense_Mutation\t01CO001\nKRAS\tSilent\t01CO002\nTP53\tMissense_Mutation\t01CO003\n")
    t = next(x for x in drv.TASKS if x["task_id"].endswith("crc_kras"))
    res = drv.official_labels(tmp_path, t)
    assert res["primary"] == {"01CO001": 1, "01CO002": 0, "01CO003": 0}
    assert res["alternatives"]["any_row"]["01CO002"] == 1


def test_official_labels_missing_source_is_unreachable(tmp_path):
    from scripts.evaluation import audit_label_equivalence as drv

    t = next(x for x in drv.TASKS if x["task_id"].endswith("luad_egfr"))
    assert "unreachable" in drv.official_labels(tmp_path, t)


def test_msi_from_synthetic_clinical(tmp_path):
    from scripts.evaluation import audit_label_equivalence as drv

    d = tmp_path / drv.DATAHUB / "coad_cptac_2019"
    _write(d / "data_clinical_sample.txt",
           "#h\nPATIENT_ID\tSAMPLE_ID\tMSI_STATUS\n01CO001\t01CO001\tMSI-H\n01CO002\t01CO002\tMSS\n"
           "01CO003\t01CO003\t[Not Available]\n")
    _write(d / "data_clinical_patient.txt",
           "#h\nPATIENT_ID\tMUTATION_PHENOTYPE\n01CO001\tMSI-H\n01CO002\tMSS\n01CO003\tMSS\n")
    t = next(x for x in drv.TASKS if x["task_id"].endswith("crc_msi"))
    res = drv.official_labels(tmp_path, t)
    assert res["primary"] == {"01CO001": 1, "01CO002": 0}
    assert res["alternatives"]["mutation_phenotype_column"]["01CO003"] == 0
