import importlib.util
from pathlib import Path

import h5py
import numpy as np

spec = importlib.util.spec_from_file_location(
    "cache_lowres_tiles", Path(__file__).resolve().parents[2] / "scripts/features/cache_lowres_tiles.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_trident_mpp0_from_patch_footprint(tmp_path):
    # Valentino: TRIDENT 20x/512 px tiles span 2048 level-0 px -> 0.125 um/px (openslide reports mpp-x 115454)
    p = tmp_path / "s_patches.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("coords", data=np.zeros((2, 2), np.int64)).attrs["patch_size_level0"] = 2048.0
    assert mod.trident_mpp0(p) == 0.125


def test_wsi_exts_cover_surgen_czi_and_cptac_dicom():
    """SURGEN is CZI, CPTAC is IDC DICOM (slide id = .dcm stem); both scripts index the raw WSIs with WSI_EXTS."""
    import ast

    exporter = Path(__file__).resolve().parents[2] / "scripts/features/export_baseline_embeddings.py"
    node = next(n for n in ast.parse(exporter.read_text()).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "WSI_EXTS")
    for exts in (mod.WSI_EXTS, ast.literal_eval(node.value)):
        assert {".czi", ".dcm", ".svs"} <= set(exts)


def test_eagle_grid_passes_read_threads(monkeypatch):
    seen = {}

    class Slide:
        properties = {"openslide.mpp-x": "0.5"}
        dimensions = (2000, 2000)

        def close(self):
            pass

    monkeypatch.setattr(mod.be, "open_wsi", lambda p: Slide())
    monkeypatch.setattr(mod.be, "read_tiles", lambda slide, grid, size, px, threads, info: (
        seen.update(threads=threads), info.update(level0_fallback=False), [np.zeros((224, 224, 3), np.uint8)] * len(grid))[-1])
    grid, size, info = mod.eagle_grid(Path("x.svs"), read_threads=14)
    assert seen["threads"] == 14 and info["n_grid"] == len(mod.be.stamp_grid(2000, 2000, 0.5)[0]) and len(grid) == 0
