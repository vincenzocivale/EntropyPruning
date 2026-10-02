"""CZI branch of OpenSlideCoordinateDataset + backwards compatibility of the OpenSlide branch (no GPU, tmp_path only)."""
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

from src.wsi_pipeline import czi_reader as cr
from src.wsi_pipeline import patch_dataset as pd_
from tests.helpers.no_gpu import forbid_gpu
from tests.wsi_pipeline.test_czi_reader import FakeBackend, FakeDoc, Rect, metadata_dict


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    cr.set_backend(None)
    with forbid_gpu(monkeypatch):
        yield
    cr.set_backend(None)


def _coords(tmp_path, xy, p0):
    import h5py

    p = tmp_path / "s_patches.h5"
    with h5py.File(p, "w") as h:
        d = h.create_dataset("coords", data=np.asarray(xy, dtype=np.int64))
        d.attrs["patch_size_level0"] = p0
    return p


def _to_tensor(im):
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float()


def test_czi_branch_reads_window_with_origin_and_output_size(tmp_path):
    czi = tmp_path / "SR.czi"
    czi.write_bytes(b"x")
    doc = FakeDoc(Rect(-439200, 17280, 100000, 80000), metadata_dict(), {1.0: 1})
    cr.set_backend(FakeBackend(doc))
    ds = pd_.OpenSlideCoordinateDataset(czi, _coords(tmp_path, [[0, 0], [2048, 4096]], 2048), _to_tensor, output_size=448)
    assert ds.patch_size_level0 == 2048 and len(ds) == 2
    img, xy = ds[1]
    assert img.shape == (3, 448, 448) and xy.tolist() == [2048, 4096]
    roi, zoom, _ = doc.read_calls[0]
    assert roi == (-439200 + 2048, 17280 + 4096, 2048, 2048) and zoom == 0.25
    assert img[0, 0, 0] == 200  # RGB red channel


def test_non_czi_still_uses_openslide_and_never_touches_czi_reader(tmp_path, monkeypatch):
    calls = {}

    class FakeSlide:
        def __init__(self, path):
            calls["path"] = path

        def read_region(self, loc, level, size):
            calls["read"] = (loc, level, size)
            return Image.new("RGBA", size, (10, 20, 30, 255))

    fake = types.SimpleNamespace(OpenSlide=FakeSlide, OpenSlideCache=lambda n: n)
    monkeypatch.setitem(sys.modules, "openslide", fake)
    monkeypatch.setattr(cr, "open_czi", lambda *a, **k: (_ for _ in ()).throw(AssertionError("CZI path used for non-CZI")))
    monkeypatch.setattr(cr, "read_window", lambda *a, **k: (_ for _ in ()).throw(AssertionError("CZI path used for non-CZI")))
    svs = tmp_path / "a.svs"
    svs.write_bytes(b"x")
    ds = pd_.OpenSlideCoordinateDataset(svs, _coords(tmp_path, [[1024, 2048]], 1024), _to_tensor, output_size=448)
    img, xy = ds[0]
    assert calls["read"] == ((1024, 2048), 0, (1024, 1024)) and img.shape == (3, 448, 448) and xy.tolist() == [1024, 2048]
    assert tuple(img[:, 0, 0].tolist()) == (10.0, 20.0, 30.0)


def test_is_czi_dispatch_is_by_extension_case_insensitive(tmp_path):
    for name, expect in (("a.czi", True), ("a.CZI", True), ("a.svs", False), ("a.ndpi", False), ("a.tif", False)):
        ds = pd_.OpenSlideCoordinateDataset(tmp_path / name, _coords(tmp_path, [[0, 0]], 512), _to_tensor, output_size=448)
        assert ds._is_czi() is expect
