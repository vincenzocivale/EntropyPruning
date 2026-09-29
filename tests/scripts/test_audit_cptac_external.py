from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "audit_cptac_external.py"
spec = importlib.util.spec_from_file_location("audit_cptac_external", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules["audit_cptac_external"] = mod
spec.loader.exec_module(mod)  # type: ignore[union-attr]

from src.wsi_pipeline import cptac_audit as ca

T1, T2, T3 = "TCGA-AA-0001-01Z-00-DX1.aaaa", "TCGA-AA-0002-01Z-00-DX1.bbbb", "TCGA-AA-0002-01Z-00-DX2.cccc"
S1, S2, S3, S4 = "uuid-1", "uuid-2", "uuid-3", "uuid-4"  # S1,S2 -> case A ; S3 -> case B ; S4 -> case C
REG = {"task_id": "ext_luad_egfr", "train_cohorts": ["TCGA-LUAD"], "test_cohort": "CPTAC-LUAD",
       "train_columns": {"TCGA-LUAD": "egfr_mutation"}, "test_column": "EGFR_mutation"}


def _npyd(d: Path, sid: str) -> None:
    p = d / f"{sid}.npyd"
    p.mkdir(parents=True)
    (p / "metadata.json").write_text("{}")


def _write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def build(root: Path, *, dup_rows: bool = False, eaf: bool = False, pruned_all: bool = True) -> None:
    man = root / ca.CPTAC_MANIFEST_DIR
    rows = "".join(f"cptac_luad/{case}/study/SM_x/{s}.dcm,0.5\n"
                   for case, s in (("C3L-1", S1), ("C3L-1", S2), ("C3L-2", S3), ("C3L-3", S4)))
    _write(man / "cptac_luad_custom_list_of_wsis.csv", "wsi,mpp\n" + rows)
    _write(man / "cptac_luad/slides.csv", "slide_id,case_id\nx,C3L-1\ny,C3L-2\nz,C3L-3\n")
    _write(man / "excluded_series_no_mpp.csv", "collection,wsi\ncptac_luad,C3L-9/.../q.dcm\n")
    raw = root / ca.CPTAC_SOURCES / "cptac_luad/cptac_luad/C3L-1/study/SM_x"
    raw.mkdir(parents=True)
    (raw / f"{S1}.dcm").write_bytes(b"x")
    (raw / "sib.dcm").write_bytes(b"x")
    lab = root / ca.LABELS_TMPL.format(cohort="CPTAC-LUAD")
    extra = f"{S1},1\n" if dup_rows else ""
    _write(lab / "EGFR_mutation.csv", f"slide_id,label\n{S1},1\n{S2},1\n{S3},0\n{S4},0\n{extra}")
    _write(lab / "OS.csv", f"slide_id,label\n{S1},3\n")
    tl = root / ca.LABELS_TMPL.format(cohort="TCGA-LUAD")
    _write(tl / "egfr_mutation.csv", f"slide_id,label\n{T1},0\n{T2},1\n{T3},1\n")
    _write(tl / "tp53_mutation.csv", f"slide_id,label\n{T1},0\n")
    for s in (T1, T2, T3):
        _npyd(root / ca.TCGA_FULL_TITAN_DIR / "TCGA-LUAD", s)
    for s in (S1, S2, S3):  # S4 lacks Full
        _npyd(root / ca.CPTAC_FULL_TITAN_DIR / "CPTAC-LUAD", s)
    pr = root / ca.CPTAC_TILE_DIR / "conch_v15__pruned_src02_keep15"
    for s in (S1, S2, S3, S4) if pruned_all else (S1, S2):
        _npyd(pr / "CPTAC-LUAD", s)
    if eaf:
        for s in (S1, S2, S3):
            _npyd(root / ca.CPTAC_WSI_EAF_DIR / ca.EAF_VARIANT / "CPTAC-LUAD", s)


def _task(rep, canon="egfr_mutation"):
    return next(t for t in rep["tasks"] if t["canonical_task"] == canon and t["test_cohort"] == "CPTAC-LUAD")


def test_case_mapping_counts_and_patient_dedup(tmp_path):
    build(tmp_path)
    rep = ca.audit_cptac(tmp_path, registry_tasks=[REG])
    c = rep["cohorts"]["CPTAC-LUAD"]
    assert c["manifest_slides"] == 4 and c["manifest_cases"] == 3 and c["cases_with_multiple_slides"] == 1
    assert c["raw"]["dcm_files"] == 2 and c["raw"]["series_dirs"] == 1 and c["excluded_series_no_mpp"] == 1
    assert c["full_titan_slides"] == 3 and c["manifest_not_in_full"] == 1
    t = _task(rep)
    assert t["declared_task_id"] == "ext_luad_egfr" and t["is_candidate"]
    assert t["test"]["n_slides"] == 4 and t["test"]["n_patients"] == 3
    assert t["test"]["class_counts_slides"] == {"0": 2, "1": 2}
    assert t["test"]["class_counts_patients"] == {"0": 2, "1": 1}
    assert t["test"]["n_slides_full_embedding"] == 3 and t["test"]["n_slides_missing_full_embedding"] == 1
    assert t["train"]["n_slides"] == 3 and t["train"]["n_patients"] == 2  # T2/T3 same patient


def test_label_equivalence_never_forced(tmp_path):
    build(tmp_path)
    t = _task(ca.audit_cptac(tmp_path, registry_tasks=[REG]))
    assert t["label_equivalence"] == "uncertain"
    assert "cBioPortal" in t["label_equivalence_reason"]


def test_msi_alias_and_non_candidates(tmp_path):
    build(tmp_path)
    assert ca.canonical_task_name("MSI_H") == "msi_status"
    rep = ca.audit_cptac(tmp_path, registry_tasks=[REG])
    os_ = _task(rep, "os")
    assert not os_["is_candidate"] and os_["label_equivalence"] == "not_equivalent"
    tp = _task(rep, "tp53_mutation")
    assert not tp["is_candidate"] and any("no CPTAC label" in r for r in tp["exclusion_reasons"])


def test_duplicate_row_bug_detected_and_status(tmp_path):
    build(tmp_path, dup_rows=True)
    rep = ca.audit_cptac(tmp_path, registry_tasks=[REG])
    assert rep["duplicate_row_bug"]["status"] == "PRESENT"
    assert _task(rep)["test"]["duplicate_label_rows"] == 1
    build_clean = tmp_path / "clean"
    build(build_clean)
    assert ca.audit_cptac(build_clean, registry_tasks=[REG])["duplicate_row_bug"]["status"] == "fixed_on_disk"


def test_single_class_and_tiny_class_flags(tmp_path):
    build(tmp_path)
    lab = tmp_path / ca.LABELS_TMPL.format(cohort="CPTAC-LUAD") / "EGFR_mutation.csv"
    lab.write_text(f"slide_id,label\n{S1},0\n{S2},0\n{S3},0\n")
    t = _task(ca.audit_cptac(tmp_path, registry_tasks=[REG]))
    assert any("single-class CPTAC" in r for r in t["exclusion_reasons"]) and not t["evaluable_full_arm"]
    lab.write_text(f"slide_id,label\n{S1},1\n{S3},0\n")
    t = _task(ca.audit_cptac(tmp_path, registry_tasks=[REG], tiny_class_patients=5))
    assert any("tiny CPTAC" in r for r in t["exclusion_reasons"])


def test_eaf_readiness_and_coverage(tmp_path):
    build(tmp_path)
    rep = ca.audit_cptac(tmp_path, registry_tasks=[REG])
    g = rep["eaf_generation"]
    assert not g["wsi_checkpoint"]["present"] and not g["ready_to_export"]
    assert not g["existing_cptac_eaf_wsi_cache"]["exists"]
    assert not _task(rep)["evaluable_eaf_arm"]
    # incomplete pruned cache -> reported missing
    build(tmp_path / "b", pruned_all=False)
    g2 = ca.audit_cptac(tmp_path / "b", registry_tasks=[REG])["eaf_generation"]
    assert g2["per_cohort"]["CPTAC-LUAD"]["full_slides_missing_pruned_tile"] == 1
    assert g2["pruned_tile_cache_complete_for_all_full_slides"] is False


def test_checkpoint_sha_check(tmp_path):
    import hashlib
    build(tmp_path)
    w = tmp_path / "ck/wsi.pt"
    t = tmp_path / "ck/tile.pt"
    _write(w, "w")
    _write(t, "t")
    reg = {"wsi_eaf_checkpoint": "ck/wsi.pt", "wsi_eaf_checkpoint_sha256": hashlib.sha256(b"w").hexdigest(),
           "tile_eaf_checkpoint": "ck/tile.pt", "tile_eaf_checkpoint_sha256": "bad"}
    g = ca.audit_cptac(tmp_path, registry_tasks=[REG], registry_rep=reg)["eaf_generation"]
    assert g["wsi_checkpoint"]["sha_matches_registry"] is True
    assert g["tile_checkpoint"]["sha_matches_registry"] is False and not g["ready_to_export"]


def test_eaf_partial_then_full_and_cli(tmp_path, capsys):
    build(tmp_path, eaf=True)
    rc = mod.main(["--data-root", str(tmp_path), "--no-registry"])
    assert rc == 0
    out = tmp_path / "results/audits/cptac"
    rep = json.loads((out / "cptac_audit.json").read_text())
    t = next(x for x in rep["tasks"] if x["canonical_task"] == "egfr_mutation")
    assert t["test"]["n_slides_eaf_embedding"] == 3 and t["test"]["n_slides_missing_eaf_embedding"] == 1
    assert rep["cohorts"]["CPTAC-LUAD"]["eaf_wsi_slides"] == 3
    for name in ("cptac_audit_cohorts.csv", "cptac_audit_tasks.csv"):
        assert list(csv.DictReader((out / name).open()))
    assert "CPTAC external audit" in capsys.readouterr().out
