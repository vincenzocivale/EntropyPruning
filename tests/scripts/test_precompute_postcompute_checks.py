from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

from src.data.wsi.layout import StoreLayout


def _load(name: str, rel_path: str):
    p = Path(__file__).resolve().parents[2] / rel_path
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


precompute = _load("precompute_check", "scripts/evaluation/precompute_check.py")
postcompute = _load("postcompute_check", "scripts/evaluation/postcompute_check.py")


def _write_raw_manifest(layout: StoreLayout, dataset_id: str, rows: list[tuple[str, bool]]) -> None:
    d = layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{dataset_id}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slide_uid", "dataset_id", "raw_slide_id", "case_id", "patient_id", "raw_path", "raw_format", "file_exists", "file_size", "source"])
        for sid, exists in rows:
            raw_path = str(layout.root / "raw" / f"{sid}.svs")
            if exists:
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
                Path(raw_path).write_bytes(b"x")
            w.writerow([f"{dataset_id}:{sid}", dataset_id, sid, sid, sid, raw_path, "svs", str(exists), "1", "src"])


def test_precompute_fails_on_missing_raw_manifest(tmp_path: Path, monkeypatch) -> None:
    layout = StoreLayout.from_root(tmp_path)
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    errors = precompute.check("bracs", "full_tile__full_wsi", "B_coords", tmp_path)
    assert any("raw manifest missing" in e for e in errors)


def test_precompute_fails_on_stale_raw_manifest_entry(tmp_path: Path, monkeypatch) -> None:
    layout = StoreLayout.from_root(tmp_path)
    _write_raw_manifest(layout, "bracs", [("BRACS_1", True)])
    (layout.root / "raw" / "BRACS_1.svs").unlink()  # file vanished after manifest was built
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    errors = precompute.check("bracs", "full_tile__full_wsi", "B_coords", tmp_path)
    assert any("missing on disk now" in e for e in errors)


def test_precompute_checkpoint_hash_mismatch_detected(tmp_path: Path, monkeypatch) -> None:
    layout = StoreLayout.from_root(tmp_path)
    _write_raw_manifest(layout, "tcga_brca", [("s1", True)])
    ckpt = layout.root / "checkpoints/fake/best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"weights")
    monkeypatch.chdir(Path(__file__).resolve().parents[2])

    import src.wsi_pipeline.metadata_registry as mr
    real_load = mr.load_and_validate

    def fake_load(*a, **kw):
        registry = real_load(*a, **kw)
        rep = registry.representations["src01_keep15"]
        bad_rep = mr.RepresentationSpec(
            representation_id="src01_keep15", condition="EE",
            tile_eaf_checkpoint="checkpoints/fake/best.pt", tile_eaf_checkpoint_sha256="0" * 64,
        )
        reps = dict(registry.representations)
        reps["src01_keep15"] = bad_rep
        return mr.MetadataRegistry(datasets=registry.datasets, tasks=registry.tasks, benchmarks=registry.benchmarks, representations=reps, errors=registry.errors)

    monkeypatch.setattr(precompute, "load_and_validate", fake_load)
    errors = precompute.check("tcga_brca", "src01_keep15", "D_eaf_tile", tmp_path)
    assert any("MISMATCH" in e for e in errors)


def test_postcompute_reports_missing_and_complete(tmp_path: Path) -> None:
    layout = StoreLayout.from_root(tmp_path)
    _write_raw_manifest(layout, "tcga_brca", [("s1", True), ("s2", True), ("s3", True)])
    cache_dir = layout.caches / "tile_eaf" / "tcga_v1" / "conch_v15__pruned_src02_keep15" / "TCGA-BRCA"
    (cache_dir / "s1.npyd").mkdir(parents=True)
    (cache_dir / "s2.npyd").mkdir(parents=True)
    report = postcompute.check("tcga_brca", cache_dir, layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests" / "tcga_brca.csv")
    assert report.expected == 3
    assert report.complete == 2
    assert report.missing == ["s3"]


def test_postcompute_reports_unexpected_extra_entries(tmp_path: Path) -> None:
    layout = StoreLayout.from_root(tmp_path)
    _write_raw_manifest(layout, "tcga_brca", [("s1", True)])
    cache_dir = layout.caches / "tile_eaf" / "tcga_v1" / "conch_v15__pruned_src02_keep15" / "TCGA-BRCA"
    (cache_dir / "s1.npyd").mkdir(parents=True)
    (cache_dir / "s_ghost.npyd").mkdir(parents=True)
    report = postcompute.check("tcga_brca", cache_dir, layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests" / "tcga_brca.csv")
    assert report.unexpected == ["s_ghost"]


def test_postcompute_directory_existing_alone_is_not_complete(tmp_path: Path) -> None:
    layout = StoreLayout.from_root(tmp_path)
    _write_raw_manifest(layout, "tcga_brca", [("s1", True), ("s2", True)])
    cache_dir = layout.caches / "tile_eaf" / "tcga_v1" / "conch_v15__pruned_src02_keep15" / "TCGA-BRCA"
    cache_dir.mkdir(parents=True)  # exists but empty
    report = postcompute.check("tcga_brca", cache_dir, layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests" / "tcga_brca.csv")
    assert report.complete == 0
    assert report.missing == ["s1", "s2"]
