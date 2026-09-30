import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.helpers.no_gpu import forbid_gpu

SHA = "507d480e" + "0" * 56


def _slide(d, sid, vec, n_tiles=None, coords=None):
    p = d / f"{sid}.npyd"
    p.mkdir(parents=True)
    np.save(p / "slide_embedding.npy", vec.astype(np.float32))
    meta = {"complete": True, "slide_id": sid, "wsi_checkpoint_sha256": SHA}
    if n_tiles is not None:
        meta["n_tiles"] = n_tiles
    (p / "metadata.json").write_text(json.dumps(meta))
    if coords is not None:
        np.save(p / "coords.npy", np.zeros((coords, 2)))


def _build(root: Path):
    rng = np.random.default_rng(0)
    base = root / "caches/wsi_eaf/toy_v1"
    ids = [f"S{i:02d}" for i in range(24)]
    R = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    for i, s in enumerate(ids):
        v = rng.normal(size=8) + 2.0
        nt = -1 if i == 0 else 100 + i
        _slide(base / "titan", s, v, None, None if i == 0 else 100 + i)
        _slide(base / "src01_keep15", s, (v @ R) * 3 + 0.05 * rng.normal(size=8), None if i == 0 else nt)
    (base / "src01_keep15" / "export_provenance.json").write_text(json.dumps(
        {"tile_checkpoint": {"sha256": "f5144983"}, "wsi_distilled_checkpoint": {"sha256": SHA}, "repo": {"git_commit": "abc"},
         "tile_root": "t", "full_root": "f"}))
    sp = root / "datasets/downstream/wsi_level/pathobench_v1/splits/toy/taskA"
    sp.mkdir(parents=True)
    with open(sp / "k=all.tsv", "w") as f:
        f.write("case_id\tslide_id\ty\tfold_0\n")
        for i, s in enumerate(ids[:-2]):                 # last 2 cached slides are outside the splits; cases hold 2 slides
            f.write(f"c{i // 2}\t{s}\t0\ttrain\n")
    return ids


def test_end_to_end_toy(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.analysis import analyze_repr_geometry as an
    from scripts.analysis import audit_repr_embeddings as au
    from src.wsi_pipeline import repr_geometry as rg

    root = tmp_path / "store"
    _build(root)
    monkeypatch.setenv("EAF_WSI_ROOT", str(root))
    monkeypatch.setattr(rg, "DATASETS", {"toy_v1": "toy"})
    monkeypatch.setattr(au, "DATASETS", {"toy_v1": "toy"})
    with forbid_gpu(monkeypatch):
        an.main(["--n-boot", "50", "--out-base", str(tmp_path / "out")])
    out = next((tmp_path / "out").iterdir())
    for f in ("embedding_audit.csv", "global_preservation.csv", "per_slide_global.csv", "local_topology.csv", "per_slide_knn.csv",
              "run_provenance.json", "RUN_COMPLETE.json"):
        assert (out / f).is_file(), f
    done = json.loads((out / "RUN_COMPLETE.json").read_text())
    assert done["cpu_only"] and not done["gpu_used"] and done["source_caches_unchanged"]
    from src.wsi_pipeline.cpu_only import cuda_initialised
    assert not cuda_initialised()
    for f in ("scripts/analysis/analyze_repr_geometry.py", "scripts/analysis/audit_repr_embeddings.py", "src/wsi_pipeline/repr_geometry.py"):
        assert "import torch" not in (Path(__file__).resolve().parents[2] / f).read_text()
    aud = list(csv.DictReader(open(out / "embedding_audit.csv")))[0]
    assert aud["n_slides_full"] == "24" and aud["n_slides_in_panel_splits"] == "22" and aud["n_cases_panel_splits"] == "11"
    assert aud["n_tiles_unknown"] == "1" and aud["single_frozen_sha"] == "True"
    g = {r["scope"]: r for r in csv.DictReader(open(out / "global_preservation.csv"))}
    assert g["panel_splits"]["n_slides"] == "22" and g["all_cached"]["n_slides"] == "24"
    assert g["panel_splits"]["bootstrap_unit"] == "cases"
    assert float(g["all_cached"]["linear_cka"]) > 0.9                 # rotation + scale + small noise
    ps = list(csv.DictReader(open(out / "per_slide_global.csv")))
    assert any(r["n_tiles"] == "-1" for r in ps)                      # unknown n_tiles kept, not invented
    lt = [r for r in csv.DictReader(open(out / "local_topology.csv")) if r["metric"] == "jaccard" and r["metric_space"] == "euclidean"]
    assert {r["k"] for r in lt} == {"5", "10", "20"}
    assert all(0 <= float(r["chance_level"]) <= 1 for r in lt)
    # nothing written outside tmp_path / caches unchanged
    assert not list((root / "results").glob("**/*")) if (root / "results").exists() else True


def test_fresh_dir_only_and_abort(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.analysis import analyze_repr_geometry as an
    from src.wsi_pipeline import repr_geometry as rg

    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.setenv("EAF_WSI_ROOT", str(root))
    monkeypatch.setattr(rg, "DATASETS", {"missing_v1": "x"})
    with pytest.raises(FileNotFoundError):
        an.main(["--n-boot", "5", "--out-base", str(tmp_path / "o")])
    out = next((tmp_path / "o").iterdir())
    assert json.loads((out / "RUN_ABORTED.json").read_text())["status"] == "aborted"
