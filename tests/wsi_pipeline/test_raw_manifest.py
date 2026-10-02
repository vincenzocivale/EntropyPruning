from __future__ import annotations

import csv
from pathlib import Path

from src.data.wsi.layout import StoreLayout
from src.wsi_pipeline import metadata_registry as mr
from src.wsi_pipeline.raw_manifest import build_raw_manifest


def test_glob_manifest_deterministic_and_stats(tmp_path: Path) -> None:
    root = tmp_path / "wsi_root"
    raw_dir = root / "raw" / "TCGA-X"
    raw_dir.mkdir(parents=True)
    for name in ["TCGA-AA-1111-01Z-00-DX1.uuid1.svs", "TCGA-AA-1111-01Z-00-DX2.uuid2.svs", "TCGA-BB-2222-01Z-00-DX1.uuid3.svs"]:
        (raw_dir / name).write_bytes(b"x" * 10)

    dataset = mr.DatasetSpec(
        dataset_id="tcga_x", source_family="tcga", role="downstream",
        raw_path="raw/TCGA-X", raw_format="svs", cancer_type="X", availability="available",
    )
    layout = StoreLayout.from_root(root)
    records1 = build_raw_manifest(dataset, layout)
    records2 = build_raw_manifest(dataset, layout)
    assert [r.raw_slide_id for r in records1] == [r.raw_slide_id for r in records2]  # deterministic order
    assert len(records1) == 3
    assert all(r.file_exists and r.file_size == 10 for r in records1)
    patients = {r.patient_id for r in records1}
    assert patients == {"TCGA-AA-1111", "TCGA-BB-2222"}  # barcode-truncated, not per-slide


def test_cptac_manifest_uses_existing_slide_manifest_not_dicom_crawl(tmp_path: Path) -> None:
    root = tmp_path / "wsi_root"
    manifest_dir = root / "datasets/downstream/wsi_level/cptac_v1/manifests"
    manifest_dir.mkdir(parents=True)
    sources_dir = root / "sources/idc/cptac/cptac_brca/cptac_brca/C3N-0001/x/y"
    sources_dir.mkdir(parents=True)
    (sources_dir / "slideA.dcm").write_bytes(b"y" * 5)

    with open(manifest_dir / "cptac_brca_custom_list_of_wsis.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["wsi", "mpp"])
        w.writerow(["cptac_brca/C3N-0001/x/y/slideA.dcm", "0.5"])
        w.writerow(["cptac_brca/C3N-0002/x/y/slideB.dcm", "0.5"])  # not on disk

    dataset = mr.DatasetSpec(
        dataset_id="cptac_brca", source_family="cptac", role="downstream",
        raw_path="sources/idc/cptac/cptac_brca/cptac_brca", raw_format="dicom_sm",
        cancer_type="BRCA", availability="available",
        raw_manifest_path="datasets/downstream/wsi_level/cptac_v1/manifests/cptac_brca_custom_list_of_wsis.csv",
    )
    layout = StoreLayout.from_root(root)
    records = build_raw_manifest(dataset, layout)
    by_id = {r.raw_slide_id: r for r in records}
    assert by_id["slideA"].file_exists is True
    assert by_id["slideB"].file_exists is False
    assert by_id["slideA"].case_id == "C3N-0001"


def test_czi_raw_format_is_enumerated_from_filenames_only(tmp_path: Path) -> None:
    root = tmp_path / "wsi_root"
    raw_dir = root / "raw" / "SR386_WSIs"
    raw_dir.mkdir(parents=True)
    for name in ["SR386_40X_HE_T072_01.czi", "SR386_40X_HE_T001_01.czi"]:
        (raw_dir / name).write_bytes(b"not a real czi")  # never opened: only stat()
    (raw_dir / "notes.txt").write_bytes(b"ignored")
    dataset = mr.DatasetSpec(
        dataset_id="surgen_sr386", source_family="surgen", role="downstream",
        raw_path="raw/SR386_WSIs", raw_format="czi", cancer_type="colorectal", availability="available",
    )
    records = build_raw_manifest(dataset, StoreLayout.from_root(root))
    assert [r.raw_slide_id for r in records] == ["SR386_40X_HE_T001_01", "SR386_40X_HE_T072_01"]  # sorted, stem ids (zeros kept)
    assert all(r.raw_format == "czi" and r.file_exists and r.file_size == 14 for r in records)


def test_other_formats_unchanged_by_czi_support(tmp_path: Path) -> None:
    from src.wsi_pipeline.raw_manifest import _FORMAT_EXTENSIONS

    assert _FORMAT_EXTENSIONS == {"svs": ".svs", "ndpi": ".ndpi", "tif": ".tif", "czi": ".czi"}
    root = tmp_path / "wsi_root"
    (root / "raw" / "x").mkdir(parents=True)
    (root / "raw" / "x" / "a.czi").write_bytes(b"x")
    ds = mr.DatasetSpec(dataset_id="d", source_family="other", role="downstream", raw_path="raw/x",
                        raw_format="svs", cancer_type="X", availability="available")
    assert build_raw_manifest(ds, StoreLayout.from_root(root)) == []  # a .czi is not picked up as .svs
