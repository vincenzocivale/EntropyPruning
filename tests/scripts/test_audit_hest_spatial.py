from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO / "scripts" / "evaluation" / "audit_hest_spatial.py"
spec = importlib.util.spec_from_file_location("audit_hest_spatial", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules["audit_hest_spatial"] = mod
spec.loader.exec_module(mod)  # type: ignore[union-attr]

from src.wsi_pipeline import hest_audit as ha  # noqa: E402

GENES = np.array([f"ENSG{i:011d}" for i in range(1, 41)])
IMMUNE = list(GENES[:5])
STROMAL = list(GENES[5:9]) + ["ENSG_NOT_PRESENT"]


def _layout(root: Path, *, leak_patient: bool = False, drop_full_row: bool = False, dims=(6, 4)) -> pd.DataFrame:
    """3 splits x 2 slides x 6 spots; two cohorts; 2 patients per split."""
    D = root / "datasets" / ha.DATASET_ID
    for sub in ("metadata", "patches", "st"):
        (D / sub).mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows, expr_parts = [], []
    slide_no = 0
    for si, split in enumerate(("train", "validation", "test")):
        for pi in range(2):
            patient = f"coh{si % 2}:P{si}{pi}"
            slide = f"S{slide_no}"
            slide_no += 1
            cohort = f"coh{si % 2}"
            n = 6
            xs = np.tile(np.arange(3) * 200, 2)
            ys = np.repeat(np.arange(2) * 200, 3)
            barcodes = [f"{a:02d}x{b:02d}" for a, b in zip(xs // 200, ys // 200)]
            coords = np.stack([xs, ys], axis=1)
            for i in range(n):
                rows.append(dict(spot_id=f"{slide}:{barcodes[i]}", slide_id=slide, patient_id=patient, cohort=cohort, split=split,
                                 x=int(xs[i]), y=int(ys[i]), niche="", patch_store=str(D / "patches" / f"{slide}.h5"), patch_index=i))
            counts = rng.poisson(3.0, size=(n, len(GENES))).astype(np.float32)
            counts[:, 0] += 1
            expr_parts.append(counts)
            with h5py.File(D / "patches" / f"{slide}.h5", "w") as f:
                f["barcode"] = np.array(barcodes, dtype="S").reshape(-1, 1)
                f["coords"] = coords.astype("int64")
                ds = f.create_dataset("img", data=np.zeros((n, 4, 4, 3), dtype="uint8"))
                ds.attrs["patch_size_src"] = 163
                ds.attrs["patch_size_target"] = 224
                ds.attrs["pixel_size"] = 0.5
                ds.attrs["downsample"] = 0.7
            with h5py.File(D / "st" / f"{slide}.h5ad", "w") as f:
                obs = f.create_group("obs")
                obs.attrs["_index"] = "_index"
                obs["_index"] = np.array(barcodes, dtype="S")
                obs["array_row"] = (ys // 200).astype("int64")
                obs["array_col"] = (xs // 200).astype("int64")
                f.create_group("obsm")["spatial"] = coords.astype(float)
                f["X"] = counts
                f.create_group("var")["_index"] = np.array(GENES, dtype="S")
            (D / "metadata" / f"{slide}.json").write_text(json.dumps(dict(
                organ="Breast", tissue="Breast", st_technology="Visium", oncotree_code="IDC", patient=patient.split(":")[1],
                dataset_title="T", spot_diameter=55.0, inter_spot_dist=100.0, pixel_size_um_estimated=0.5, spots_under_tissue=n)))
    spots = pd.DataFrame(rows)
    if leak_patient:
        spots.loc[spots.slide_id == "S5", "patient_id"] = "coh0:P00"
    spots.to_csv(D / "spots.csv", index=False)
    np.savez_compressed(D / "expression.npz", spot_id=spots.spot_id.to_numpy(str), genes=GENES, expression=np.concatenate(expr_parts))
    (D / "split.json").write_text(json.dumps({"seed": 1, "patient_to_split": spots.drop_duplicates("patient_id").set_index("patient_id").split.to_dict()}))
    (D / "programs.gmt").write_text("# c\nimmune\tsrc\t" + "\t".join(IMMUNE) + "\nstromal\tsrc\t" + "\t".join(STROMAL) + "\nsymbols\tsrc\tCD3D\tCD3E\n")
    ids = spots.spot_id.to_numpy(str)
    full_ids = ids[1:] if drop_full_row else ids
    emb = rng.normal(size=(len(ids), dims[0])).astype(np.float32)
    (root / "caches/spatial" / ha.DATASET_ID / "conch_v15/tile").mkdir(parents=True)
    np.savez_compressed(root / ha.TILE_FULL_REL.format(dataset=ha.DATASET_ID), spot_id=full_ids, embeddings=emb[len(ids) - len(full_ids):])
    eaf = root / ha.EXP_SPATIAL_REL.format(exp=ha.EXPERIMENT_ID, variant="final", seed=42) / "tile"
    eaf.mkdir(parents=True)
    np.savez_compressed(eaf / "eaf.npz", spot_id=ids, embeddings=emb + 0.1)
    return spots


def test_split_counts_and_disjointness(tmp_path):
    spots = _layout(tmp_path)
    s = ha.audit_split(spots, json.loads((tmp_path / "datasets" / ha.DATASET_ID / "split.json").read_text()))
    assert s["patient_disjoint_verified"] and s["split_json"]["consistent_with_spots"]
    c = ha.split_counts(spots)
    allrow = c[(c.cohort == "ALL") & (c.split == "ALL")].iloc[0]
    assert (allrow.n_patients, allrow.n_slides, allrow.n_spots) == (6, 6, 36)
    assert c[(c.cohort == "ALL") & (c.split == "test")].iloc[0].n_spots == 12


def test_leak_detected(tmp_path):
    spots = _layout(tmp_path, leak_patient=True)
    s = ha.audit_split(spots, None)
    assert not s["patient_disjoint_verified"]
    assert "coh0:P00" in s["patients_in_more_than_one_split"]


def test_full_audit_on_synthetic_layout(tmp_path):
    _layout(tmp_path)
    rep = ha.audit_hest(tmp_path, REPO, verbose=False)
    assert rep["totals"] == {"n_patients": 6, "n_slides": 6, "n_spots": 36, "cohorts": {"coh0": 24, "coh1": 12}, "niche_annotated_spots": 0}
    g = rep["geometry"]
    assert g["slides_true_coords_equal_patch_store"] == 6
    assert g["slides_true_coords_equal_st_obsm_spatial"] == 6
    assert g["n_spots_csv_equals_n_patches_slides"] == 6
    e = rep["expression"]
    assert e["rows_equal_spots_csv_in_order"] and e["zero_library_spots"] == 0 and e["nonfinite_values"] == 0
    assert e["normalization_state"] == "raw integer counts"
    progs = rep["programs"]["programs.gmt"]["programs"]
    assert progs["immune"]["status"] == "included" and progs["immune"]["overlap_fraction"] == 1.0
    assert progs["stromal"]["n_present_in_expression"] == 4 and progs["stromal"]["coverage"] == pytest.approx(0.8)
    assert progs["symbols"]["status"] == "skipped_insufficient_coverage"
    assert rep["pairing_tile"]["ids_identical_and_same_order"]
    assert rep["pairing_tile"]["paired_by_split"] == {"train": 12, "validation": 12, "test": 12}
    assert rep["pairing_tile"]["paired_patients_by_split"] == {"train": 2, "validation": 2, "test": 2}
    assert rep["feasibility"]["tile_level_spot_full_conch_vs_tile_eaf_src02_keep15"]["feasible_now"] is True
    assert rep["feasibility"]["wsi_level_spot_resolved_titan_or_wsi_eaf"]["feasible_now"] is False
    assert rep["feasibility"]["wsi_level_section_level_slide_embedding"]["requires_new_extraction"] is True
    assert rep["representations_wsi"]["full_titan_slide_embeddings"]["exists"] is False
    assert rep["representations_wsi"]["raw_wsi_present"]["n_present"] == 0
    assert rep["evaluation_table"]["niche_stratified_analyses"]["available"] is False


def test_missing_full_row_is_reported_per_split(tmp_path):
    spots = _layout(tmp_path, drop_full_row=True)
    rep = ha.audit_hest(tmp_path, REPO, verbose=False, skip_expression=True)
    full = rep["representations_tile"]["full_conch_v15_tile"]
    assert full["csv_ids_missing_from_embeddings"] == 1 and full["missing_by_split"]["train"] == 1
    assert rep["pairing_tile"]["ids_identical_and_same_order"] is False
    assert rep["pairing_tile"]["only_in_eaf"] == 1
    assert rep["feasibility"]["tile_level_spot_full_conch_vs_tile_eaf_src02_keep15"]["feasible_now"] is False
    assert any("Full CONCH tile" in b for b in rep["blockers"])
    assert spots.spot_id.iloc[0] not in np.load(tmp_path / ha.TILE_FULL_REL.format(dataset=ha.DATASET_ID))["spot_id"]


def test_expression_zero_library_and_nan(tmp_path):
    spots = _layout(tmp_path)
    D = tmp_path / "datasets" / ha.DATASET_ID
    z = np.load(D / "expression.npz")
    X = z["expression"].copy()
    X[3] = 0
    X[4, 2] = np.nan
    np.savez_compressed(D / "expression.npz", spot_id=z["spot_id"], genes=z["genes"], expression=X)
    expr = ha.stream_expression(D / "expression.npz", None, spots, IMMUNE)
    out = ha.audit_expression(expr, spots)
    assert out["zero_library_spots"] == 1 and out["nonfinite_values"] == 1
    assert out["low_quality_by_split"]["ALL"]["zero_library"] == 1


def test_knn_graph_drops_far_edges():
    xy = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [100, 100]], dtype=float)
    s = ha.knn_graph_stats(xy, neighbors=2)
    assert s["isolated_spots"] == 1


def test_cli_writes_only_new_dir(tmp_path, capsys):
    _layout(tmp_path)
    out = tmp_path / "results/audits/hest_spatial"
    before = {p for p in tmp_path.rglob("*") if p.is_file()}
    rc = mod.main(["--root", str(tmp_path), "--quiet", "--no-checkpoint-sha"])
    assert rc == 0
    after = {p for p in tmp_path.rglob("*") if p.is_file()}
    assert all(out in p.parents for p in after - before)
    assert {"hest_spatial_audit.json", "split_counts.csv", "per_slide.csv", "programs.csv", "representations.csv", "findings_flat.csv"} <= {p.name for p in out.iterdir()}
    report = json.loads((out / "hest_spatial_audit.json").read_text())
    assert report["split"]["patient_disjoint_verified"] is True
    assert "feasibility" in capsys.readouterr().out


def test_top_left_vs_center_offset_detected(tmp_path):
    _layout(tmp_path)
    D = tmp_path / "datasets" / ha.DATASET_ID
    for f in (D / "st").glob("*.h5ad"):
        with h5py.File(f, "r+") as h:
            sp = h["obsm"]["spatial"][()]
            del h["obsm"]["spatial"]
            h["obsm"]["spatial"] = sp + 81.5  # patch_size_src=163 -> half patch
    rep = ha.audit_hest(tmp_path, REPO, verbose=False, skip_expression=True)
    assert rep["geometry"]["slides_true_coords_equal_st_obsm_spatial"] == 0
    assert rep["geometry"]["slides_true_offset_equals_half_patch_src_px"] == 6
    assert any("TOP-LEFT" in d for d in rep["discrepancies"])
