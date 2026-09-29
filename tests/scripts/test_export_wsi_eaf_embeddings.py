import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "export_wsi_eaf_embeddings", Path(__file__).resolve().parents[2] / "scripts/features/export_wsi_eaf_embeddings.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def _slide(root, cohort, sid):
    d = root / cohort / f"{sid}.npyd"
    d.mkdir(parents=True)
    (d / "metadata.json").write_text("{}")


def test_pairing_audit_detects_missing_and_patient_mismatch(tmp_path):
    full, out, tile = tmp_path / "full", tmp_path / "out", tmp_path / "tile"
    for sid in ("TCGA-AA-0001-01Z-DX1.x", "TCGA-AA-0002-01Z-DX1.y"):
        _slide(full, "TCGA-COAD", sid)
        _slide(tile, "TCGA-COAD", sid)
    _slide(out, "TCGA-COAD", "TCGA-AA-0001-01Z-DX1.x")
    rep = mod.audit_pairing(full, out, ["TCGA-COAD"], tile)
    assert not rep["one_to_one_all_cohorts"] and rep["cohorts"]["TCGA-COAD"]["full_not_in_eaf"] == 1
    _slide(out, "TCGA-COAD", "TCGA-AA-0002-01Z-DX1.y")
    assert mod.audit_pairing(full, out, ["TCGA-COAD"], tile)["one_to_one_all_cohorts"]


def test_resolve_eaf_final_is_src01_keep15():
    assert mod.resolve_representation("eaf_final")["variant"] == "src01_keep15"
