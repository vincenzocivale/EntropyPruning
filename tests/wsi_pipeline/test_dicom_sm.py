"""DICOM SM adapter (src/wsi_pipeline/dicom_sm.py): synthetic checks always; real-slide checks (CPU, 1 JPEG + 1 JPEG 2000
CPTAC extended slide, read-only) when ``$EAF_WSI_ROOT`` holds the raw DICOM tree."""
from __future__ import annotations

import io
import math
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.wsi_pipeline import dicom_sm as dsm

ROOT = Path(os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI"))
RAW = ROOT / "datasets/downstream/wsi_level/cptac_v1_ext/raw"
JPEG_SLIDE = ("C3L-00004-21", "cptac_ccrcc/C3L-00004/2.25.250991216276522460435740022565647508760/"
              "SM_1.3.6.1.4.1.5962.99.1.153003905.1356649658.1640830543745.2.0")
J2K_SLIDE = ("01OV007-9b90eb78-2f50-4aeb-b010-d642f9", "cptac_ov/01OV007/2.25.82555117780104587154518994269118964472/"
             "SM_1.3.6.1.4.1.5962.99.1.269390216.268309207.1640946930056.2.0")
_HAVE_RAW = (RAW / JPEG_SLIDE[1]).is_dir() and (RAW / J2K_SLIDE[1]).is_dir()
# read-only on the real store; the guard forbids os.symlink with a real-store target, so real slides are opened in place
# (OpenSlide finds the sibling instances in the raw series dir itself; stage_series is covered by the synthetic test above
# and by scripts/features/stage_cptac_ext_dicom.py on the full set)
real = lambda f: pytest.mark.real_read_only(pytest.mark.skipif(not _HAVE_RAW, reason="CPTAC_EXT raw DICOM tree absent")(f))  # noqa: E731


def test_ycbcr_to_rgb_image_values_and_alpha():
    rgba = np.zeros((1, 3, 4), np.uint8)
    rgba[0, 0] = (255, 128, 128, 255)      # white in YCbCr
    rgba[0, 1] = (0, 128, 128, 255)        # black
    rgba[0, 2] = (0, 0, 0, 0)              # outside the slide: stays 0, not green
    out = np.asarray(dsm.ycbcr_to_rgb_image(Image.fromarray(rgba, "RGBA")))
    assert out[0, 0].tolist() == [255, 255, 255, 255]
    assert out[0, 1].tolist() == [0, 0, 0, 255]
    assert out[0, 2].tolist() == [0, 0, 0, 0]


def test_needs_ybr_fix_only_for_dicom_j2k_ybr():
    base = {"openslide.vendor": "dicom", "dicom.TransferSyntaxUID": "1.2.840.10008.1.2.4.91", "dicom.PhotometricInterpretation": "YBR_ICT"}
    assert dsm.needs_ybr_fix(base)
    assert not dsm.needs_ybr_fix({**base, "dicom.PhotometricInterpretation": "RGB"})            # J2K already RGB
    assert not dsm.needs_ybr_fix({**base, "dicom.TransferSyntaxUID": "1.2.840.10008.1.2.4.50"})  # JPEG baseline: libjpeg converts
    assert not dsm.needs_ybr_fix({**base, "openslide.vendor": "aperio"})
    assert not dsm.needs_ybr_fix({})


def test_stage_series_rejects_bad_ids_and_foreign_links(tmp_path):
    info = dsm.SeriesInfo(str(tmp_path), [dsm.Instance(str(tmp_path / "a.dcm"), "VOLUME", 10, 10, 5, 5, 4, 0.5, 0.5, "jpeg", "x", "s", "c", "p", 20.0)])
    for bad in ("", "a/b", ".."):
        with pytest.raises(dsm.DicomSmError):
            dsm.stage_series(info, bad, tmp_path / "stage")
    link = dsm.stage_series(info, "S1", tmp_path / "stage")
    assert link.is_symlink() and link.name == "S1.dcm"
    dsm.stage_series(info, "S1", tmp_path / "stage")                        # idempotent
    other = dsm.SeriesInfo(str(tmp_path), [dsm.Instance(str(tmp_path / "b.dcm"), "VOLUME", 10, 10, 5, 5, 4, 0.5, 0.5, "jpeg", "x", "s", "c", "p", 20.0)])
    with pytest.raises(dsm.DicomSmError):                                    # never silently re-pointed
        dsm.stage_series(other, "S1", tmp_path / "stage")


@real
def test_series_scan_and_verify_jpeg_slide():
    import openslide
    import pydicom
    from pydicom.encaps import get_frame

    _, rel = JPEG_SLIDE
    info = dsm.scan_series(RAW / rel)
    assert len(info.volume) == 3 and {i.role for i in dsm.non_volume_instances(info)} == {"THUMBNAIL", "LABEL", "OVERVIEW"}
    base = info.base
    assert (base.width, base.height) == (25895, 23396) and base.codec == "jpeg" and base.mpp_x == pytest.approx(0.4942)
    assert info.volume[0].width > info.volume[1].width > info.volume[2].width     # largest VOLUME first = level 0
    staged = Path(base.path)
    v = dsm.verify_staged(staged, info)
    assert v["ok"], v["problems"]
    assert v["level_count"] == 3 and v["associated"] == ["label", "macro", "thumbnail"] and v["thumb_mad"] < dsm.THUMB_MAD_MAX
    # OpenSlide's tile == an independent decode (PIL) of the same DICOM frame (TILED_FULL: frames are row-major)
    ds = pydicom.dcmread(base.path)
    tw, th, ncols, nf = ds.Columns, ds.Rows, math.ceil(ds.TotalPixelMatrixColumns / ds.Columns), int(ds.NumberOfFrames)
    with openslide.OpenSlide(str(staged)) as slide:
        for ty, tx in ((40, 40), (60, 70)):
            frame = np.asarray(Image.open(io.BytesIO(get_frame(ds.PixelData, ty * ncols + tx, number_of_frames=nf))).convert("RGB")).astype(int)
            region = np.asarray(slide.read_region((tx * tw, ty * th), 0, (tw, th)).convert("RGB")).astype(int)
            assert np.abs(frame - region).max() <= 2
    # the unmodified file read at level 0 with the registered MPP: 0.4942 um/px -> a 512 px window is 253 um
    assert v["mpp_x"] == pytest.approx(0.4942, rel=1e-3)


@real
def test_jpeg2000_ybr_slide_is_colour_correct_after_fix():
    import openslide

    _, rel = J2K_SLIDE
    info = dsm.scan_series(RAW / rel)
    assert info.base.codec == "jpeg2000" and len(info.volume) == 4 and info.base.mpp_x == pytest.approx(0.2501)
    staged = Path(info.base.path)
    v = dsm.verify_staged(staged, info)           # installs the fix
    assert v["ok"], v["problems"]
    assert v["thumb_mad"] < 6.0, "J2K YBR slide must agree with its DICOM thumbnail (unfixed OpenSlide: MAD ~67)"
    with openslide.OpenSlide(str(staged)) as slide:
        assert dsm.needs_ybr_fix(slide.properties)
        lvl = slide.level_count - 1
        img = np.asarray(slide.read_region((0, 0), lvl, slide.level_dimensions[lvl]).convert("RGB"), dtype=float)
        bg = np.median(img.reshape(-1, 3), axis=0)
        assert bg.min() > 200 and (bg.max() - bg.min()) < 25, f"background must be near-white neutral, got {bg}"   # unfixed: (242,127,126)
    assert dsm.install_openslide_ybr_fix() is False   # idempotent


def test_dropped_level_is_pruned_from_the_stage_dir(tmp_path):
    """A damaged coarse level removed with SeriesInfo.without() disappears from the staged directory (symlink only)."""
    def inst(name, role, w):
        return dsm.Instance(str(tmp_path / name), role, w, w, 5, 5, 4, 0.5, 0.5, "jpeg", "x", "s", "c", "p", 20.0)
    info = dsm.SeriesInfo(str(tmp_path), [inst("l0.dcm", "VOLUME", 1000), inst("l1.dcm", "VOLUME", 250), inst("thumb.dcm", "THUMBNAIL", 40)])
    assert [i.width for i in info.volume] == [1000, 250] and info.base.path.endswith("l0.dcm")
    link = dsm.stage_series(info, "S1", tmp_path / "stage")
    names = sorted(p.name for p in link.parent.iterdir())
    assert names == ["S1.dcm", "l1.dcm", "thumb.dcm"]
    reduced = info.without([str(tmp_path / "l1.dcm")])
    assert [i.width for i in reduced.volume] == [1000]
    dsm.stage_series(reduced, "S1", tmp_path / "stage")
    assert sorted(p.name for p in link.parent.iterdir()) == ["S1.dcm", "thumb.dcm"]
    (link.parent / "regular.txt").write_text("keep")                       # regular files are never removed
    dsm.stage_series(reduced, "S1", tmp_path / "stage")
    assert (link.parent / "regular.txt").exists()
