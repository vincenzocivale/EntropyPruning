"""Synthetic tests for the CZI reader adapter (no real CZI library, no GPU, no writes outside tmp_path)."""
from __future__ import annotations

import builtins
import importlib
import struct
import sys
from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from tests.helpers.no_gpu import forbid_gpu

from src.wsi_pipeline import czi_reader as cr

Rect = namedtuple("Rect", "x y w h")


def make_czi_file(path, attachments=("Label", "SlidePreview", "Thumbnail")) -> None:
    """Minimal ZISRAWFILE header + ZISRAWATTDIR (enough for the attachment-name parser)."""
    att_pos = 512
    head = bytearray(512)
    head[0:10] = b"ZISRAWFILE"
    struct.pack_into("<q", head, 32 + 72, att_pos)
    seg = bytearray(32 + 256 + 128 * len(attachments))
    seg[0:12] = b"ZISRAWATTDIR"
    struct.pack_into("<i", seg, 32, len(attachments))
    for i, name in enumerate(attachments):
        off = 32 + 256 + 128 * i
        seg[off:off + 2] = b"A1"
        seg[off + 48:off + 48 + len(name)] = name.encode()
    path.write_bytes(bytes(head) + bytes(seg))


class FakeDoc:
    def __init__(self, rect, md, ratios, ptypes=None, scenes=None):
        self.total_bounding_rectangle = rect
        self.metadata = md
        self._ratios = ratios
        self.pixel_types = ptypes if ptypes is not None else {0: "Bgr24"}
        self.scenes_bounding_rectangle = scenes if scenes is not None else {0: rect}
        self.read_calls = []

    def enumerate_subblocks(self, func):
        i = 0
        for ratio, count in self._ratios.items():
            for _ in range(count):
                info = SimpleNamespace(logicalRect=Rect(0, 0, int(512 * ratio), 512), physicalSize=SimpleNamespace(w=512, h=512))
                if not func(i, info):
                    return
                i += 1

    def read(self, roi, zoom, plane):
        self.read_calls.append((roi, zoom, plane))
        h, w = max(int(roi[3] * zoom), 1), max(int(roi[2] * zoom), 1)
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[..., 0], arr[..., 2] = 10, 200  # BGR: blue=10, red=200
        return arr


class FakeBackend:
    def __init__(self, doc):
        self.doc, self.closed, self.opened = doc, 0, []

    def open_czi(self, path):
        outer = self
        outer.opened.append(str(path))

        class _Ctx:
            def __enter__(self_inner):
                return outer.doc

            def __exit__(self_inner, *a):
                outer.closed += 1

        return _Ctx()


def metadata_dict(dist_x="1.1E-07", dist_y="1.1E-07", magnification="40", size_s="1", size_m="12", scenes=1):
    scene = [{"@Index": str(i), "@Name": f"S{i}", "PyramidInfo": {"PyramidLayersCount": "4", "MinificationFactor": "2"}} for i in range(scenes)]
    return {"ImageDocument": {"Metadata": {
        "Scaling": {"Items": {"Distance": [{"@Id": "X", "Value": dist_x, "DefaultUnitFormat": "µm"}, {"@Id": "Y", "Value": dist_y}]}},
        "Information": {
            "Image": {"SizeC": "1", "SizeS": size_s, "SizeM": size_m, "PixelType": "Bgr24", "ComponentBitCount": "8", "OriginalCompressionMethod": "JpgXr",
                      "Dimensions": {"Channels": {"Channel": {"@Id": "Channel:0", "@Name": "TL Brightfield",
                                                              "CustomAttributes": {"MM.TotalMagnification": "39.5"}}},
                                     "S": {"Scenes": {"Scene": scene if scenes > 1 else scene[0]}}}},
            "Instrument": {"Objectives": {"Objective": {"@Id": "Objective:1", "@Name": "Plan-Apo 40x", "LensNA": "0.95", "NominalMagnification": "40"}}},
        }}}}


@pytest.fixture(autouse=True)
def _reset_backend():
    cr.set_backend(None)
    yield
    cr.set_backend(None)


@pytest.fixture()
def czi_path(tmp_path):
    p = tmp_path / "SR_test.czi"
    make_czi_file(p)
    return p


def _backend(ratios=None, md=None, rect=Rect(-8, 0, 4000, 2000), **kw):
    doc = FakeDoc(rect, md or metadata_dict(), ratios or {1.0: 10, 2.0: 4, 4.0: 1}, **kw)
    return FakeBackend(doc)


def test_module_imports_without_backend_and_without_torch(monkeypatch):
    real_import = builtins.__import__

    def _no_czi(name, *a, **k):
        if name.startswith("pylibCZIrw"):
            raise ImportError("blocked for test")
        return real_import(name, *a, **k)

    real_import_module = importlib.import_module

    def _no_czi_module(name, *a, **k):
        if name.startswith("pylibCZIrw"):
            raise ImportError("blocked for test")
        return real_import_module(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _no_czi)
    monkeypatch.setattr(importlib, "import_module", _no_czi_module)  # the reader loads its backend lazily through this
    monkeypatch.delitem(sys.modules, "pylibCZIrw", raising=False)
    monkeypatch.delitem(sys.modules, "pylibCZIrw.czi", raising=False)
    mod = importlib.reload(cr)  # import must succeed with the library blocked
    assert mod.backend_available() is False
    src = open(mod.__file__).read()
    assert "import torch" not in src


def test_missing_lib_raises_clear_error(monkeypatch, czi_path):
    real_import = importlib.import_module

    def _boom(name, *a, **k):
        if name.startswith("pylibCZIrw"):
            raise ModuleNotFoundError("No module named 'pylibCZIrw'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", _boom)
    with pytest.raises(cr.CziBackendUnavailable) as e:
        cr.read_czi_metadata(czi_path)
    assert "pip install pylibCZIrw" in str(e.value)
    assert isinstance(e.value, ImportError)
    assert cr.backend_versions()["backend_injected"] is False


def test_metadata_parsing_units_and_levels(czi_path):
    be = _backend()
    m = cr.read_czi_metadata(czi_path, backend=be)
    assert (m["width"], m["height"]) == (4000, 2000)
    assert (m["origin_x"], m["origin_y"]) == (-8, 0)
    assert m["mpp_x"] == pytest.approx(0.11) and m["mpp_y"] == pytest.approx(0.11)  # metres -> micrometres
    assert m["mpp_isotropic"] and m["mpp"] == pytest.approx(0.11)
    assert m["objective_nominal_magnification"] == 40.0 and m["total_magnification"] == pytest.approx(39.5)
    assert m["pixel_types"] == ["Bgr24"] and m["is_rgb_like"] and m["n_channels"] == 1
    assert m["n_levels"] == 3 and m["level_downsamples"] == [1.0, 2.0, 4.0]
    assert m["level_dimensions"] == [[4000, 2000], [2000, 1000], [1000, 500]]
    assert m["level_subblock_counts"] == [10, 4, 1] and m["pyramid_source"] == "subblocks"
    assert m["is_mosaic"] and not m["is_multi_scene"] and m["n_scenes"] == 1
    assert m["has_thumbnail"] and m["has_label"] and m["has_macro"]
    assert m["file_size_bytes"] == czi_path.stat().st_size
    assert m["warnings"] == []
    assert be.closed == 1  # handle closed
    assert be.doc.read_calls == []  # metadata path decodes no pixels


def test_metadata_flags_missing_and_implausible_mpp(czi_path):
    md = metadata_dict()
    md["ImageDocument"]["Metadata"]["Scaling"] = None
    m = cr.read_czi_metadata(czi_path, backend=_backend(md=md))
    assert m["mpp"] is None and "missing_mpp" in m["warnings"]
    m2 = cr.read_czi_metadata(czi_path, backend=_backend(md=metadata_dict("2.5E-03", "2.5E-03")))  # 2500 um/px
    assert any(w.startswith("implausible_mpp") for w in m2["warnings"])


def test_anisotropic_and_multiscene(czi_path):
    be = _backend(md=metadata_dict("1E-07", "2E-07", scenes=2, size_s="2"), scenes={0: Rect(0, 0, 10, 10), 1: Rect(20, 0, 10, 10)})
    m = cr.read_czi_metadata(czi_path, backend=be)
    assert m["mpp_isotropic"] is False and m["is_multi_scene"] and m["n_scenes"] == 2


def test_pyramid_falls_back_to_metadata_when_no_subblock_enumeration(czi_path):
    doc = FakeDoc(Rect(0, 0, 1600, 800), metadata_dict(), {})
    doc.enumerate_subblocks = lambda func: None  # no headers reported
    m = cr.read_czi_metadata(czi_path, backend=FakeBackend(doc))
    assert m["pyramid_source"] == "metadata" and m["n_levels"] == 4 and m["level_downsamples"] == [1.0, 2.0, 4.0, 8.0]


def test_attachments_without_label(tmp_path):
    p = tmp_path / "a.czi"
    make_czi_file(p, attachments=("Thumbnail", "EventList"))
    assert cr.read_attachment_names(p) == ["Thumbnail", "EventList"]
    m = cr.read_czi_metadata(p, backend=_backend())
    assert m["has_thumbnail"] and not m["has_label"] and not m["has_macro"]
    bad = tmp_path / "b.czi"
    bad.write_bytes(b"not a czi" * 20)
    with pytest.raises(ValueError):
        cr.read_attachment_names(bad)


def test_thumbnail_is_small_rgb_and_capped(czi_path):
    be = _backend(rect=Rect(0, 0, 100000, 60000))
    arr = cr.read_thumbnail(czi_path, max_size=512, backend=be)
    assert arr.dtype == np.uint8 and arr.shape[2] == 3 and max(arr.shape[:2]) <= 512
    assert arr[0, 0, 0] == 200 and arr[0, 0, 2] == 10  # BGR -> RGB
    roi, zoom, plane = be.doc.read_calls[0]
    assert zoom == pytest.approx(512 / 100000) and plane == {"C": 0, "Z": 0, "T": 0}
    with pytest.raises(ValueError):
        cr.read_thumbnail(czi_path, max_size=513, backend=be)


def test_read_region_is_a_stub():
    with pytest.raises(NotImplementedError):
        cr.read_region(None, (0, 0), 0, (256, 256))


def test_trident_magnification_and_tile_plan():
    assert cr.trident_magnification_from_mpp(0.111) == 80 and cr.trident_magnification_from_mpp(0.25) == 40
    assert cr.trident_magnification_from_mpp(0.5) == 20 and cr.trident_magnification_from_mpp(None) is None
    plan = cr.plan_tiles(253696, 143872, 0.11118506602624069, tissue_fraction=0.4)
    assert plan["downsample_to_target"] == pytest.approx(4.497, abs=1e-3) and plan["needs_resize"] is True
    assert plan["pyramid_level_for_target"] == 2 and plan["grid_tiles"] == 6820 and plan["est_tiles"] == 2728
    exact = cr.plan_tiles(1000, 1000, 0.25)
    assert exact["needs_resize"] is False and exact["pyramid_level_for_target"] == 1
    assert cr.plan_tiles(10, 10, None)["est_tiles"] is None


def test_forbid_gpu_guard_and_no_torch_needed(monkeypatch, czi_path):
    with forbid_gpu(monkeypatch):
        cr.read_czi_metadata(czi_path, backend=_backend())
    torch = sys.modules.get("torch")
    assert torch is None or not torch.cuda.is_initialized()


def test_module_writes_nothing(tmp_path, czi_path):
    before = sorted(p.name for p in tmp_path.iterdir())
    cr.read_czi_metadata(czi_path, backend=_backend())
    cr.read_thumbnail(czi_path, backend=_backend())
    assert sorted(p.name for p in tmp_path.iterdir()) == before
