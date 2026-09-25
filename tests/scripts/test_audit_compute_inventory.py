from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "audit_compute_inventory.py"
spec = importlib.util.spec_from_file_location("audit_compute_inventory", MODULE_PATH)
aci = importlib.util.module_from_spec(spec)
sys.modules["audit_compute_inventory"] = aci
spec.loader.exec_module(aci)  # type: ignore[union-attr]

from src.data.wsi.layout import StoreLayout
from src.wsi_pipeline import metadata_registry as mr


def test_inventory_reports_all_stages_missing_for_empty_dataset(tmp_path: Path) -> None:
    layout = StoreLayout.from_root(tmp_path)
    dataset = mr.DatasetSpec(
        dataset_id="ds_x", source_family="fake", role="downstream", raw_path="raw",
        raw_format="svs", cancer_type="X", availability="available",
        cache_key="ck1", cache_cohort="DS-X",
    )
    inv = aci.inventory_dataset(dataset, layout)
    assert inv.stages["C_full_tile"].status == "MISSING"
    assert inv.stages["D_eaf_tile"].status == "MISSING"
    assert inv.stages["E_full_wsi"].status == "MISSING"
    assert inv.stages["F_eaf_wsi_live"].status == "MISSING"


def test_inventory_reports_valid_reusable_when_caches_and_checkpoint_exist(tmp_path: Path, monkeypatch) -> None:
    layout = StoreLayout.from_root(tmp_path)
    dataset = mr.DatasetSpec(
        dataset_id="ds_x", source_family="fake", role="downstream", raw_path="raw",
        raw_format="svs", cancer_type="X", availability="available",
        cache_key="ck1", cache_cohort="DS-X",
    )
    eaf_tile_dir = layout.caches / "tile_eaf" / "ck1" / "conch_v15__pruned_src02_keep15" / "DS-X"
    (eaf_tile_dir / "slide1.npyd").mkdir(parents=True)
    full_wsi_dir = layout.caches / "wsi_eaf" / "ck1" / "titan" / "DS-X"
    (full_wsi_dir / "slide1.h5").parent.mkdir(parents=True, exist_ok=True)
    (full_wsi_dir / "slide1.h5").write_bytes(b"x")
    ckpt = layout.root / "checkpoints/wsi_eaf/distillation/wsi_joint_source_keep_conch15_titan/src01_keep15/seed_42/best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"weights")

    # F_eaf_wsi_live now delegates "computable" to verify_eaf_final_checkpoint_hashes
    # (real sha256 provenance check against configs/registry/representations.toml),
    # not bare Path.exists(). Simulate a successful verification here rather than
    # faking matching registry hashes for throwaway bytes.
    monkeypatch.setattr(aci, "verify_eaf_final_checkpoint_hashes", lambda *a, **k: "src01_keep15")

    inv = aci.inventory_dataset(dataset, layout)
    assert inv.stages["D_eaf_tile"].status == "VALID_REUSABLE"
    assert inv.stages["D_eaf_tile"].n_slides == 1
    assert inv.stages["E_full_wsi"].status == "VALID_REUSABLE"
    assert inv.stages["F_eaf_wsi_live"].status == "VALID_REUSABLE"
    assert "COMPUTABLE" in inv.stages["F_eaf_wsi_live"].detail
    assert "never persisted as its own cache directory" in inv.stages["F_eaf_wsi_live"].detail


def test_inventory_f_stage_missing_without_checkpoint_even_if_tile_cache_present(tmp_path: Path, monkeypatch) -> None:
    layout = StoreLayout.from_root(tmp_path)
    dataset = mr.DatasetSpec(
        dataset_id="ds_x", source_family="fake", role="downstream", raw_path="raw",
        raw_format="svs", cancer_type="X", availability="available",
        cache_key="ck1", cache_cohort="DS-X",
    )
    eaf_tile_dir = layout.caches / "tile_eaf" / "ck1" / "conch_v15__pruned_src02_keep15" / "DS-X"
    (eaf_tile_dir / "slide1.npyd").mkdir(parents=True)

    def _raise(*a, **k):
        raise ValueError("no checkpoint on disk")

    monkeypatch.setattr(aci, "verify_eaf_final_checkpoint_hashes", _raise)

    inv = aci.inventory_dataset(dataset, layout)
    assert inv.stages["F_eaf_wsi_live"].status == "MISSING"  # checkpoint hash verification failed
    assert "checkpoint hash verification failed" in inv.stages["F_eaf_wsi_live"].detail


def test_inventory_f_stage_computable_without_materialized_wsi_eaf_cache(tmp_path: Path, monkeypatch) -> None:
    """EE/F must be reported COMPUTABLE from D + a verified checkpoint alone --
    it must never require a materialized wsi_eaf cache directory (E_full_wsi),
    since WSI-EAF is computed live at eval time and is never persisted as its
    own cache under normal operation."""
    layout = StoreLayout.from_root(tmp_path)
    dataset = mr.DatasetSpec(
        dataset_id="ds_x", source_family="fake", role="downstream", raw_path="raw",
        raw_format="svs", cancer_type="X", availability="available",
        cache_key="ck1", cache_cohort="DS-X",
    )
    eaf_tile_dir = layout.caches / "tile_eaf" / "ck1" / "conch_v15__pruned_src02_keep15" / "DS-X"
    (eaf_tile_dir / "slide1.npyd").mkdir(parents=True)
    # deliberately do NOT create any wsi_eaf/titan cache directory (E_full_wsi stays MISSING)
    monkeypatch.setattr(aci, "verify_eaf_final_checkpoint_hashes", lambda *a, **k: "src01_keep15")

    inv = aci.inventory_dataset(dataset, layout)
    assert inv.stages["E_full_wsi"].status == "MISSING"
    assert inv.stages["F_eaf_wsi_live"].status == "VALID_REUSABLE"


def test_inventory_uses_raw_manifest_when_available(tmp_path: Path) -> None:
    layout = StoreLayout.from_root(tmp_path)
    dataset = mr.DatasetSpec(
        dataset_id="ds_x", source_family="fake", role="downstream", raw_path="raw",
        raw_format="svs", cancer_type="X", availability="available",
    )
    manifest_dir = layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests"
    manifest_dir.mkdir(parents=True)
    with open(manifest_dir / "ds_x.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slide_uid", "dataset_id", "raw_slide_id", "case_id", "patient_id", "raw_path", "raw_format", "file_exists", "file_size", "source"])
        w.writerow(["ds_x:s1", "ds_x", "s1", "c1", "c1", "/x", "svs", "True", "10", "src"])
        w.writerow(["ds_x:s2", "ds_x", "s2", "c2", "c2", "/x", "svs", "False", "0", "src"])
    inv = aci.inventory_dataset(dataset, layout)
    assert inv.stages["A_raw_wsi"].status == "VALID_REUSABLE"
    assert inv.stages["A_raw_wsi"].n_slides == 1  # only file_exists=True counted


def test_count_cache_slides_dedupes_h5_and_npyd_formats(tmp_path: Path) -> None:
    """Regression test for the Phase 2B Section 3 forensic finding: TCGA
    full-TITAN cache dirs contain both a legacy `<slide_uid>.h5` file and a
    newer `<slide_uid>.npyd/` directory for the same slide, which must count
    as one slide, not two."""
    cache_dir = tmp_path / "titan" / "TCGA-BRCA"
    cache_dir.mkdir(parents=True)
    (cache_dir / "SLIDE-A.h5").write_bytes(b"")
    (cache_dir / "SLIDE-A.npyd").mkdir()
    (cache_dir / "SLIDE-B.h5").write_bytes(b"")
    (cache_dir / "SLIDE-C.npyd").mkdir()

    assert aci._count_cache_slides(cache_dir) == 3
