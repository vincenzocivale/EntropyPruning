"""Canonical raw-slide manifest builder (Phase 2A, Section 2).

Filesystem-metadata only: enumerates existing files/paths and stat()s them.
Never opens a WSI as an image (no openslide/pixel reads), never hashes
multi-GB files. Deterministic: sorted traversal, no randomness.

Two enumeration strategies:
- CPTAC datasets (`raw_manifest_path` set): read the already-canonical
  per-slide manifest (`cptac_v1/manifests/<cohort>_custom_list_of_wsis.csv`,
  built once from the IDC download) instead of crawling the deeply nested
  DICOM directory tree -- faster and avoids re-deriving what that manifest
  already authoritatively states.
- Everything else: glob `raw_path` recursively for the dataset's
  `raw_format` extension.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from src.data.wsi.layout import StoreLayout
from src.wsi_pipeline.bracs_metadata import load_bracs_patient_mapping
from src.wsi_pipeline.metadata_registry import DatasetSpec
from src.wsi_pipeline.slide_identity import patient_id_of

_FORMAT_EXTENSIONS = {
    "svs": ".svs",
    "ndpi": ".ndpi",
    "tif": ".tif",
    "czi": ".czi",  # SURGEN (Zeiss CZI); enumerated by filename only, never opened here
}


@dataclass(frozen=True)
class RawSlideRecord:
    slide_uid: str
    dataset_id: str
    raw_slide_id: str
    case_id: str
    patient_id: str
    raw_path: str
    raw_format: str
    file_exists: bool
    file_size: int
    source: str


def _cptac_manifest_records(dataset: DatasetSpec, layout: StoreLayout) -> list[RawSlideRecord]:
    manifest_path = dataset.resolve_raw_manifest_path(layout)
    if manifest_path is None or not manifest_path.exists():
        return []
    sources_root = layout.root / "sources" / "idc" / "cptac"
    records: list[RawSlideRecord] = []
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            wsi_rel = row["wsi"]
            parts = wsi_rel.split("/")
            cohort_key = parts[0]
            case_id = parts[1]
            raw_slide_id = Path(parts[-1]).stem
            # Real on-disk layout double-nests the cohort dir (see
            # scripts/data/build_cptac_slide_manifests.py's earlier fix):
            # sources/idc/cptac/<cohort>/<cohort>/<case>/...
            abs_path = sources_root / cohort_key / wsi_rel
            exists = abs_path.exists()
            size = abs_path.stat().st_size if exists else 0
            records.append(
                RawSlideRecord(
                    slide_uid=f"{dataset.dataset_id}:{raw_slide_id}",
                    dataset_id=dataset.dataset_id,
                    raw_slide_id=raw_slide_id,
                    case_id=case_id,
                    patient_id=patient_id_of(dataset, case_id),
                    raw_path=str(abs_path),
                    raw_format=dataset.raw_format,
                    file_exists=exists,
                    file_size=size,
                    source=str(manifest_path),
                )
            )
    return records


def _tcga_case_id(raw_slide_id: str) -> str:
    # TCGA slide id: TCGA-XX-XXXX-01Z-00-DX1.<uuid> -- case_id is the first
    # three barcode groups.
    parts = raw_slide_id.split("-")
    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])
    return raw_slide_id


def _glob_records(dataset: DatasetSpec, layout: StoreLayout) -> list[RawSlideRecord]:
    ext = _FORMAT_EXTENSIONS.get(dataset.raw_format)
    if ext is None:
        return []
    raw_dir = dataset.resolve_raw_path(layout)
    if not raw_dir.is_dir():
        return []

    patient_metadata_path = dataset.resolve_patient_metadata_path(layout)
    authoritative_patients: dict[str, str] | None = None
    if patient_metadata_path is not None and patient_metadata_path.exists():
        authoritative_patients = load_bracs_patient_mapping(patient_metadata_path)

    records: list[RawSlideRecord] = []
    for path in sorted(raw_dir.rglob(f"*{ext}")):
        raw_slide_id = path.stem
        if authoritative_patients is not None:
            if raw_slide_id not in authoritative_patients:
                # A raw file with no entry in the official metadata: report it
                # rather than silently inventing a patient id for it.
                case_id = f"UNRESOLVED_PATIENT:{raw_slide_id}"
            else:
                case_id = authoritative_patients[raw_slide_id]
        elif dataset.source_family == "tcga":
            case_id = _tcga_case_id(raw_slide_id)
        else:
            case_id = raw_slide_id
        records.append(
            RawSlideRecord(
                slide_uid=f"{dataset.dataset_id}:{raw_slide_id}",
                dataset_id=dataset.dataset_id,
                raw_slide_id=raw_slide_id,
                case_id=case_id,
                patient_id=patient_id_of(dataset, case_id),
                raw_path=str(path),
                raw_format=dataset.raw_format,
                file_exists=True,
                file_size=path.stat().st_size,
                source=str(raw_dir),
            )
        )
    return records


def build_raw_manifest(dataset: DatasetSpec, layout: StoreLayout) -> list[RawSlideRecord]:
    if dataset.raw_manifest_path is not None:
        return _cptac_manifest_records(dataset, layout)
    return _glob_records(dataset, layout)
