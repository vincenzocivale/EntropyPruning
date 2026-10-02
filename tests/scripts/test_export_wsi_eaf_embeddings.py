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


def _slide_case(root, cohort, sid, case):
    d = root / cohort / f"{sid}.npyd"
    d.mkdir(parents=True)
    import json
    (d / "metadata.json").write_text(json.dumps({"case_id": case}))


def test_pairing_audit_cptac_multiple_slides_per_case(tmp_path):
    full, out, tile = tmp_path / "full", tmp_path / "out", tmp_path / "tile"
    slides = {"aaaaaaaa-0001": "C3L-00001", "aaaaaaaa-0002": "C3L-00001", "bbbbbbbb-0003": "C3L-00002"}
    for sid, case in slides.items():
        _slide_case(tile, "CPTAC-BRCA", sid, case)
        _slide(full, "CPTAC-BRCA", sid)  # Full metadata has no case_id: resolved via tile metadata
        _slide(out, "CPTAC-BRCA", sid)
    rep = mod.audit_pairing(full, out, ["CPTAC-BRCA"], tile)
    row = rep["cohorts"]["CPTAC-BRCA"]
    assert rep["one_to_one_all_cohorts"] and row["patients_full"] == row["patients_eaf"] == 2 and row["n_eaf"] == 3
    import shutil
    shutil.rmtree(out / "CPTAC-BRCA" / "aaaaaaaa-0002.npyd")
    row = mod.audit_pairing(full, out, ["CPTAC-BRCA"], tile)["cohorts"]["CPTAC-BRCA"]
    assert not row["one_to_one"] and row["full_not_in_eaf"] == 1 and row["missing_slide_ids"] == ["aaaaaaaa-0002"]


def test_cohort_discovery_and_tcga_default(tmp_path):
    full, tile = tmp_path / "full", tmp_path / "tile"
    for c in ("CPTAC-LUAD", "CPTAC-BRCA"):
        _slide(full, c, "s1")
        _slide(tile, c, "s1")
    _slide(full, "OTHER", "s1")  # not in tile cache -> excluded
    assert mod.discover_cohorts("cptac_v1", full, tile) == ["CPTAC-BRCA", "CPTAC-LUAD"]
    assert mod.discover_cohorts("tcga_v1", full, tile) == list(mod.DEFAULT_COHORTS)
    assert mod.patient_of("TCGA-AA-0001-01Z-DX1.x", "TCGA-COAD") == "TCGA-AA-0001"


def test_provenance_helpers(tmp_path):
    g = mod.git_state()
    assert set(g) >= {"git_commit", "git_dirty"}
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert mod.sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    _slide(tmp_path / "tile", "C", "s1")
    _slide(tmp_path / "tile", "C", "s2")
    assert mod.cohort_counts(tmp_path / "tile", tmp_path / "out", ["C"])["C"] == {
        "n_tile_slides": 2, "n_completed": 0, "n_missing": 2}


def test_sha_mismatch_aborts_before_inference(tmp_path, monkeypatch):
    import pytest

    class L:
        root = tmp_path

    monkeypatch.setattr(mod.StoreLayout, "from_root", classmethod(lambda cls: L()))
    _slide(tmp_path / "caches/tile_eaf/cptac_v1/conch_v15__pruned_src02_keep15", "CPTAC-X", "s1")
    called = []

    def bad_verify(path, expected):
        called.append(path)
        raise ValueError("Checksum mismatch")

    monkeypatch.setattr(mod, "verify_checkpoint", bad_verify)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        mod.main(["--dataset-key", "cptac_v1", "--cohorts", "CPTAC-X"])
    assert len(called) == 1
    assert not (tmp_path / "caches/wsi_eaf").exists()  # nothing written before verification


def test_skip_reason_only_for_known_model_limitations():
    f = mod.skip_reason_for_exception
    assert f(ValueError("Multiple input tiles occupy the same TITAN grid cell"), 500) == "duplicate_titan_grid_cell"
    assert f(IndexError("index 0 is out of bounds"), 1) == "degenerate_single_tile_slide"
    assert f(IndexError("index 0 is out of bounds"), 0) == "degenerate_single_tile_slide"
    # never swallow unrelated failures
    assert f(IndexError("index 5 is out of bounds"), 400) is None
    assert f(ValueError("something else"), 1) is None
    assert f(RuntimeError("CUDA out of memory"), 1) is None
