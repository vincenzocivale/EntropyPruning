"""CPU/synthetic checks for the EAGLE selector pre-pass (src/wsi_pipeline/baseline_encoders.py)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
from PIL import Image  # noqa: E402

from src.wsi_pipeline import baseline_encoders as be  # noqa: E402
from src.wsi_pipeline.numpy_store import read_array, read_metadata  # noqa: E402


def _stamp_canny_fcn(patch):
    """Verbatim logic of STAMP-Benchmark@4fb4a31 stamp/preprocessing/helpers/concurrent_canny_rejection.py::canny_fcn."""
    tile2array = np.array(Image.fromarray(patch).convert("L"))
    edge = cv2.Canny(tile2array, 40, 100)
    edge = (edge / np.max(edge) if np.max(edge) != 0 else 0)
    edge = (((np.sum(np.sum(edge)) / (tile2array.shape[0] * tile2array.shape[1])) * 100)
            if (tile2array.shape[0] * tile2array.shape[1]) != 0 else 0)
    return edge < 2.0


def _tiles():
    rng = np.random.default_rng(0)
    white = np.full((224, 224, 3), 240, np.uint8)
    noise = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    grad = np.tile(np.linspace(0, 255, 224, dtype=np.uint8)[None, :, None], (224, 1, 3))
    tiles = [white, noise, grad, np.zeros_like(white)]
    for n_lines in (1, 2, 3, 5, 8):  # straddle the 2 % edge-pixel threshold
        t = white.copy()
        for i in range(n_lines):
            t[:, 10 + 20 * i: 14 + 20 * i] = 30
        tiles.append(t)
    return tiles


def test_canny_filter_matches_stamp():
    tiles = _tiles()
    ours = [be.canny_rejected(t) for t in tiles]
    assert ours == [_stamp_canny_fcn(t) for t in tiles]
    assert ours[0] and not ours[1] and ours[3]          # blank rejected, tissue-like noise kept
    assert len(set(ours[4:])) == 2                      # the threshold is actually exercised


def test_stamp_grid_geometry():
    coords, size = be.stamp_grid(10000, 8000, 0.25)
    # STAMP: stride=ceil(10000/8)=1250 -> round(1250*0.25/2)=156 px chunks -> 1248 px -> 5 cols; 8000 -> 125 -> 1000 -> 4 rows
    assert coords.shape == (20, 2) and size == round(224 * 1250 / 156)
    assert abs(size - 448 / 0.25) < 0.01 * size
    assert coords[:, 0].max() + size <= 10000 + size and coords.min() == 0


class _FakeSlide:
    """20x slide with a 4x-downsampled level 1 (the layout Yottixel's level-1 read assumes)."""

    def __init__(self, img0):
        self.levels = [img0, img0.reshape(img0.shape[0] // 4, 4, img0.shape[1] // 4, 4, 3).mean((1, 3)).astype(np.uint8)]
        self.level_downsamples = (1.0, 4.0)

    def read_region(self, loc, level, size):
        d = int(self.level_downsamples[level])
        x, y = loc[0] // d, loc[1] // d
        return Image.fromarray(self.levels[level][y:y + size[1], x:x + size[0]]).convert("RGBA")


def test_yottixel_rgb_features_match_official_5x_read():
    img0 = np.random.default_rng(0).integers(0, 255, (2048, 2048, 3), dtype=np.uint8)
    slide, coords = _FakeSlide(img0), np.array([[0, 0], [512, 1024], [1536, 1536]])
    f = be.yottixel_rgb_features(slide, coords, 512, threads=1)
    # official (helper_functions.py L137-145, 20x): read_region(level 1, 250 px for 1000 px@20x) -> no resize ->
    # (rgb / 255).mean; for a 512 px@20x tile the level-1 window is 128 px
    for (x, y), row in zip(coords, f):
        region = np.array(slide.read_region((x, y), 1, (128, 128)).convert("RGB"))
        assert np.allclose(row, (region / 255.).reshape(-1, 3).mean(axis=0))


def test_score_to_selection_plumbing(tmp_path):
    from third_party.eagle.CHIEF import CHIEF

    torch.manual_seed(0)
    chief = CHIEF(size_arg="small", dropout=True, n_classes=2).eval()   # random init: plumbing only
    feats = torch.randn(40, 768)
    scores = be.chief_scores(chief, feats)
    assert scores.shape == (40,)
    sel = be.eagle_topk(scores, 25)
    assert len(sel) == 25 and np.all(np.diff(sel) > 0)
    assert set(sel) == set(torch.topk(scores, 25).indices.tolist())
    assert len(be.eagle_topk(scores[:10], 25)) == 10                   # EAGLE: k = min(k, N)

    coords = np.stack([np.arange(40) * 4096, np.zeros(40, int)], 1)
    path = be.write_selection_scores(tmp_path / "s.npyd", slide_id="s", coords=coords, scores=scores.numpy(),
                                     patch_size_level0=4096, scorer="chief_attention_raw")
    assert np.allclose(read_array(path, "selection_scores"), scores.numpy())
    assert read_metadata(path)["scorer"] == "chief_attention_raw"

    ts = pytest.importorskip("src.wsi_pipeline.tile_selection")
    high = np.array([[x + dx, dy] for x in coords[sel, 0] for dx in (0, 1024, 2048, 3072) for dy in (0, 1024)])
    idx = np.asarray(ts.map_lowres_to_highres(coords[sel], 4096, high, 1024))
    assert len(idx) == len(high)


def test_ctranspath_architecture_cpu():
    adapter = be.CTransPathAdapter(None)          # vendored STAMP Swin-T + ConvStem, no weights
    out = adapter.extract_final(torch.randn(2, 3, 224, 224))
    assert tuple(out.tile_embeddings.shape) == (2, 768)


def test_missing_gated_weights_message(monkeypatch, tmp_path):
    monkeypatch.setenv("EAF_WSI_ROOT", str(tmp_path))
    monkeypatch.delenv("EAF_CHIEF_CKPT", raising=False)
    with pytest.raises(FileNotFoundError, match="gated"):
        be.weights_path("chief")


def test_read_tiles_level0_fallback_on_corrupt_pyramid(monkeypatch):
    """OpenSlide errors are sticky: a corrupt pyramid level -> re-read every tile at level 0 on a fresh handle."""
    import openslide

    class Fake:
        level_downsamples = (1.0, 4.0)
        _filename = "fake.svs"

        def __init__(self, broken):
            self.broken = broken

        def read_region(self, xy, level, size):
            if self.broken:
                raise openslide.OpenSlideError("Not a JPEG file")
            return Image.new("RGBA", size, (level, 0, 0, 255))

        def close(self):
            pass

    monkeypatch.setattr(openslide, "OpenSlide", lambda path: Fake(False))
    info: dict = {}
    tiles = be.read_tiles(Fake(True), np.zeros((3, 2), np.int64), 64, 16, threads=2, info=info)
    assert info["level0_fallback"] and len(tiles) == 3 and tiles[0].getpixel((0, 0))[0] == 0
    info = {}
    assert be.read_tiles(Fake(False), np.zeros((1, 2), np.int64), 64, 16, info=info)[0].getpixel((0, 0))[0] == 1
    assert info["level0_fallback"] is False


def test_czi_slide_open_dims_mpp_and_threaded_window_reads(tmp_path):
    """SURGEN CZI: OpenSlide cannot open it; the EAGLE grid/Virchow2 reads go through czi_reader (per-thread handles,
    bounding-rectangle origin added, deepest level with >= out_px then bicubic), as in the CZI tile-cache path."""
    from src.wsi_pipeline import czi_reader as cr
    from tests.wsi_pipeline.test_czi_reader import FakeBackend, FakeDoc, Rect, metadata_dict

    czi = tmp_path / "SR.czi"
    czi.write_bytes(b"x")
    doc = FakeDoc(Rect(-439200, 17280, 100000, 80000), metadata_dict(dist_x="1.112E-07", dist_y="1.112E-07"), {1.0: 1})
    backend = FakeBackend(doc)
    cr.set_backend(backend)
    try:
        slide = be.open_wsi(czi)
        assert isinstance(slide, cr.CziDocument)
        assert be.wsi_dimensions(slide) == (100000, 80000)
        assert be.slide_mpp(slide) == pytest.approx(0.1112)
        info: dict = {}
        coords = np.array([[0, 0], [4029, 8058], [8058, 0]], np.int64)
        tiles = be.read_tiles(slide, coords, 4029, 224, threads=2, info=info)
        slide.close()
    finally:
        cr.set_backend(None)
    assert info["level0_fallback"] is False and len(tiles) == 3
    assert all(t.size == (224, 224) and t.getpixel((0, 0)) == (200, 0, 10) for t in tiles)  # BGR -> RGB
    rois = sorted(r for r, _, _ in doc.read_calls)
    assert rois[0][:2] == (-439200, 17280) and (-439200 + 4029, 17280 + 8058) in [r[:2] for r in rois]
    assert {z for _, z, _ in doc.read_calls} == {1 / 16}  # 4029 // 32 < 224 <= 4029 // 16 -> level 4
    assert backend.closed == len(backend.opened)  # every per-thread handle (and the slide) closed


def test_slide_mpp_czi_missing_scaling_uses_fallback(tmp_path):
    from src.wsi_pipeline import czi_reader as cr
    from tests.wsi_pipeline.test_czi_reader import FakeBackend, FakeDoc, Rect

    czi = tmp_path / "SR.czi"
    czi.write_bytes(b"x")
    cr.set_backend(FakeBackend(FakeDoc(Rect(0, 0, 10, 10), {}, {1.0: 1})))
    try:
        slide = be.open_wsi(czi)
        assert be.slide_mpp(slide, 0.125) == 0.125
        with pytest.raises(ValueError, match="implausible"):
            be.slide_mpp(slide)
        slide.close()
    finally:
        cr.set_backend(None)
