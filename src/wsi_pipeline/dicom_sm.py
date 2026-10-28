"""DICOM VL-Whole-Slide-Microscopy (SM) adapter for the OpenSlide-based WSI pipeline (CPTAC extended cohorts).

OpenSlide >= 4.0 reads DICOM SM natively (JPEG baseline, JPEG 2000 and uncompressed frames), but only if (a) the path it
is given sits in a directory that holds the other instances of the SAME series and (b) the file stem is the slide id the
caches are keyed on. The raw IDC tree names every instance by a random uuid, so the pipeline (TRIDENT, ``patch_dataset``,
``cache_lowres_tiles``, ``export_baseline_embeddings``) would key the caches by uuid. This module adds the missing glue:

* :func:`scan_series` -- header-only scan of one series directory: which instances are VOLUME pyramid levels and which are
  THUMBNAIL / LABEL / OVERVIEW (never tiled), the base (level-0) VOLUME instance, geometry and codec;
* :func:`stage_series` -- a per-slide staging directory ``<stage_root>/<slide_id>/`` holding symlinks to every instance of
  the series, the level-0 VOLUME instance being ``<slide_id>.dcm``. Nothing is copied; the raw tree is never written;
* :func:`verify_staged` -- opens the staged slide with OpenSlide and checks it against the DICOM headers (level-0 size,
  number of pyramid levels == number of VOLUME instances, MPP == PixelSpacing, associated images) and against the
  DICOM THUMBNAIL instance (pixel/colour sanity of the coarsest level), so a slide that OpenSlide would silently read
  wrongly (e.g. only one pyramid level, wrong colour space) is reported, never tiled;
* :func:`damaged_coarse_levels` -- 3 of the 1243 CPTAC_EXT slides (2 OV J2K, 1 PDA JPEG) have a broken last tile row in
  their coarsest RESAMPLED levels (undecodable frame, or a teal fill that disagrees with the DICOM thumbnail) while the
  finer levels are intact; OpenSlide errors are sticky, so such a level would poison the handle. The damaged level
  instances are left out of the staged directory (level 0 is never dropped) and listed in the staging report;
* :func:`install_openslide_ybr_fix` -- OpenSlide 4.0.1 returns the RAW YCbCr samples of Aperio "J2K/YUV16" JPEG 2000 frames
  (DICOM PhotometricInterpretation ``YBR_ICT``, no MCT in the codestream) as if they were RGB: the background is salmon
  (242,127,126) and the tissue cyan. It does not convert them (JPEG baseline frames are fine). The fix wraps
  ``openslide.OpenSlide.read_region`` and applies the JFIF/BT.601 full-range YCbCr -> RGB transform for exactly those
  slides (detected from ``dicom.PhotometricInterpretation`` / ``dicom.TransferSyntaxUID`` in the slide properties).
  Verified on the CPTAC-OV slides against the DICOM thumbnail (MAD 2.7 / corr 0.99 vs MAD 67 / corr 0.18 unfixed).
  It is installed on import of ``patch_dataset`` / ``baseline_encoders`` and, for the TRIDENT subprocesses, through
  ``scripts/ops/openslide_dicom_fix/sitecustomize.py`` (see ``preprocess.run_trident_preprocessing``).

No pixel is decoded here except in :func:`verify_staged` (two small OpenSlide region reads at most).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from src.wsi_pipeline.cptac_ext_readiness import classify_image_type, codec_of

DICOM_SUFFIX = ".dcm"
J2K_TRANSFER_SYNTAXES = ("1.2.840.10008.1.2.4.90", "1.2.840.10008.1.2.4.91")
YBR_PHOTOMETRIC = ("YBR_ICT", "YBR_RCT")
HEADER_TAGS = [
    "SOPClassUID", "SeriesInstanceUID", "SOPInstanceUID", "ImageType", "ContainerIdentifier", "PatientID", "Rows", "Columns",
    "TotalPixelMatrixColumns", "TotalPixelMatrixRows", "NumberOfFrames", "NumberOfOpticalPaths", "SharedFunctionalGroupsSequence",
    "OpticalPathSequence", "PhotometricInterpretation",
]
VL_WSI_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.77.1.6"
MPP_REL_TOL = 1e-3


class DicomSmError(RuntimeError):
    pass


@dataclass
class Instance:
    path: str
    role: str                    # VOLUME | THUMBNAIL | LABEL | OVERVIEW | OTHER
    width: int                   # TotalPixelMatrixColumns (level width for VOLUME)
    height: int
    tile_w: int
    tile_h: int
    n_frames: int
    mpp_x: float | None          # um/px from PixelSpacing (None when absent)
    mpp_y: float | None
    codec: str
    transfer_syntax: str
    series_uid: str
    container_id: str
    patient_id: str
    objective_power: float | None


@dataclass
class SeriesInfo:
    series_dir: str
    instances: list[Instance] = field(default_factory=list)

    @property
    def volume(self) -> list[Instance]:
        return sorted((i for i in self.instances if i.role == "VOLUME"), key=lambda i: -(i.width * i.height))

    @property
    def base(self) -> Instance:
        vol = self.volume
        if not vol:
            raise DicomSmError(f"no VOLUME instance in {self.series_dir}")
        return vol[0]

    def without(self, paths: Sequence[str]) -> "SeriesInfo":
        """Copy of the series with the given instance files removed (damaged pyramid levels, see :func:`damaged_coarse_levels`)."""
        drop = {str(p) for p in paths}
        return SeriesInfo(self.series_dir, [i for i in self.instances if i.path not in drop])

    def summary(self) -> dict[str, Any]:
        b = self.base
        return {"n_instances": len(self.instances), "n_volume": len(self.volume), "base_file": b.path, "width": b.width,
                "height": b.height, "mpp_x": b.mpp_x, "mpp_y": b.mpp_y, "codec": b.codec,
                "objective_power": b.objective_power, "container_id": b.container_id, "patient_id": b.patient_id,
                "series_uid": b.series_uid, "roles": sorted({i.role for i in self.instances})}


def _f(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------------------- colour fix


def needs_ybr_fix(properties) -> bool:
    """True for a DICOM slide whose JPEG 2000 frames are raw YCbCr (``YBR_ICT``/``YBR_RCT``) that OpenSlide leaves unconverted."""
    try:
        return (properties.get("openslide.vendor") == "dicom"
                and properties.get("dicom.TransferSyntaxUID") in J2K_TRANSFER_SYNTAXES
                and str(properties.get("dicom.PhotometricInterpretation", "")).upper() in YBR_PHOTOMETRIC)
    except Exception:  # noqa: BLE001 - never break reading
        return False


def ycbcr_to_rgb_image(image):
    """JFIF / BT.601 full-range YCbCr -> RGB on an OpenSlide RGBA region; pixels with alpha 0 (outside the slide) stay 0."""
    import numpy as np
    from PIL import Image

    a = np.asarray(image.convert("RGBA"), dtype=np.float32)
    y, cb, cr = a[..., 0], a[..., 1] - 128.0, a[..., 2] - 128.0
    rgb = np.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], axis=-1)
    rgb = np.clip(np.rint(rgb), 0, 255)
    rgb[a[..., 3] == 0] = 0
    out = np.concatenate([rgb, a[..., 3:4]], axis=-1).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def install_openslide_ybr_fix() -> bool:
    """Idempotently wrap ``openslide.OpenSlide.read_region`` (see module docstring). Returns True when newly installed."""
    import openslide

    cls = openslide.OpenSlide
    original = getattr(cls, "read_region", None)
    if original is None or getattr(original, "_eaf_ybr_fix", False):  # no real OpenSlide (test doubles) or already installed
        return False

    def read_region(self, location, level, size):
        image = original(self, location, level, size)
        flag = getattr(self, "__dict__", {}).get("_eaf_ybr")
        if flag is None:
            flag = needs_ybr_fix(getattr(self, "properties", None) or {})
            try:
                self.__dict__["_eaf_ybr"] = flag
            except Exception:  # noqa: BLE001 - slotted test doubles: recompute next time
                pass
        return ycbcr_to_rgb_image(image) if flag else image

    read_region._eaf_ybr_fix = True  # type: ignore[attr-defined]
    read_region.__doc__ = original.__doc__
    cls.read_region = read_region
    return True


def read_instance(path: Path) -> Instance:
    import pydicom

    ds = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=HEADER_TAGS)
    fg = ds.get("SharedFunctionalGroupsSequence")
    ps = None
    if fg:
        pm = fg[0].get("PixelMeasuresSequence")
        ps = pm[0].get("PixelSpacing") if pm else None
    my, mx = ((_f(ps[0]) * 1000.0, _f(ps[1]) * 1000.0) if ps and len(ps) == 2 and None not in (_f(ps[0]), _f(ps[1])) else (None, None))
    ops = ds.get("OpticalPathSequence")
    ts = str(ds.file_meta.TransferSyntaxUID) if hasattr(ds, "file_meta") and "TransferSyntaxUID" in ds.file_meta else ""
    return Instance(path=str(path), role=classify_image_type(ds.get("ImageType")), width=int(ds.get("TotalPixelMatrixColumns", 0) or 0),
                    height=int(ds.get("TotalPixelMatrixRows", 0) or 0), tile_w=int(ds.get("Columns", 0) or 0),
                    tile_h=int(ds.get("Rows", 0) or 0), n_frames=int(ds.get("NumberOfFrames", 1) or 1), mpp_x=mx, mpp_y=my,
                    codec=codec_of(ts), transfer_syntax=ts, series_uid=str(ds.get("SeriesInstanceUID", "")),
                    container_id=str(ds.get("ContainerIdentifier", "")), patient_id=str(ds.get("PatientID", "")),
                    objective_power=_f(ops[0].get("ObjectiveLensPower")) if ops else None)


def scan_series(series_dir: Path) -> SeriesInfo:
    """Header-only scan of every ``*.dcm`` in ``series_dir`` (one directory == one slide pyramid in the IDC layout)."""
    series_dir = Path(series_dir)
    files = sorted(p for p in series_dir.iterdir() if p.suffix.lower() == DICOM_SUFFIX and p.is_file())
    if not files:
        raise DicomSmError(f"no .dcm files in {series_dir}")
    info = SeriesInfo(str(series_dir), [read_instance(p) for p in files])
    uids = {i.series_uid for i in info.instances}
    if len(uids) != 1:
        raise DicomSmError(f"{series_dir}: {len(uids)} distinct SeriesInstanceUIDs (expected exactly one)")
    bad = [i.path for i in info.instances if not i.width or not i.height]
    if bad:
        raise DicomSmError(f"{series_dir}: instance(s) without TotalPixelMatrix size: {bad[:2]}")
    return info


def stage_series(info: SeriesInfo, slide_id: str, stage_root: Path) -> Path:
    """Create ``<stage_root>/<slide_id>/`` with symlinks to every instance; return the path of ``<slide_id>.dcm``.

    The level-0 VOLUME instance is linked as ``<slide_id>.dcm`` (the file the pipeline opens and whose stem is the slide id);
    every other instance keeps its own uuid name, so OpenSlide's directory scan finds the whole pyramid. Idempotent; an
    existing link pointing elsewhere is an error (never silently re-pointed). Symlinks of this directory that are not part
    of ``info`` any more (a pyramid level dropped by :func:`damaged_coarse_levels`) are removed; regular files never are."""
    if not slide_id or any(c in slide_id for c in "/\\") or slide_id in (".", ".."):
        raise DicomSmError(f"unusable slide id {slide_id!r}")
    out = Path(stage_root) / slide_id
    out.mkdir(parents=True, exist_ok=True)
    base = Path(info.base.path)
    links = {out / f"{slide_id}{DICOM_SUFFIX}": base}
    for inst in info.instances:
        p = Path(inst.path)
        if p != base:
            links[out / p.name] = p
    for stale in out.iterdir():
        if stale not in links and stale.is_symlink():
            stale.unlink()
    for link, target in links.items():
        if link.is_symlink() or link.exists():
            if link.is_symlink() and Path(os.readlink(link)) == target:
                continue
            raise DicomSmError(f"{link} already exists and does not point to {target}")
        link.symlink_to(target)
    return out / f"{slide_id}{DICOM_SUFFIX}"


THUMB_MAD_MAX = 12.0  # mean abs diff (0-255) between the coarsest pyramid level and the DICOM THUMBNAIL; healthy slides: 2-6


def thumbnail_mad(slide) -> float | None:
    """MAD between the coarsest pyramid level (resized to the DICOM THUMBNAIL size) and the THUMBNAIL itself, or None."""
    import numpy as np
    from PIL import Image

    thumb = slide.associated_images.get("thumbnail")
    if thumb is None:
        return None
    thumb = thumb.convert("RGB")
    lvl = slide.level_count - 1
    img = slide.read_region((0, 0), lvl, slide.level_dimensions[lvl]).convert("RGB").resize(thumb.size, Image.BILINEAR)
    return float(np.abs(np.asarray(img, dtype=np.float32) - np.asarray(thumb, dtype=np.float32)).mean())


def _level_damage(staged: Path, level: int, *, block: int = 256, max_pixels: int = 300_000_000) -> dict[str, Any]:
    """Full decode of one pyramid level in ``block`` px windows with a fresh OpenSlide handle (an OpenSlide error is sticky:
    after one failed read every later call on the handle fails). Returns decode errors and, when the level is small enough
    to render, the MAD against the DICOM THUMBNAIL."""
    import numpy as np
    import openslide
    from PIL import Image

    slide = openslide.OpenSlide(str(staged))
    w, h = slide.level_dimensions[level]
    ds = slide.level_downsamples[level]
    errors, first = 0, ""
    canvas = np.zeros((h, w, 3), np.uint8) if w * h <= max_pixels else None
    for y in range(0, h, block):
        for x in range(0, w, block):
            try:
                tile = slide.read_region((int(round(x * ds)), int(round(y * ds))), level, (min(block, w - x), min(block, h - y)))
                if canvas is not None:
                    canvas[y:y + tile.size[1], x:x + tile.size[0]] = np.asarray(tile.convert("RGB"))
            except openslide.OpenSlideError as exc:
                errors += 1
                first = first or str(exc)[:80]
                slide = openslide.OpenSlide(str(staged))
    mad = None
    thumb = slide.associated_images.get("thumbnail")
    if canvas is not None and thumb is not None and not errors:
        thumb = thumb.convert("RGB")
        img = Image.fromarray(canvas).resize(thumb.size, Image.BILINEAR)
        mad = float(np.abs(np.asarray(img, dtype=np.float32) - np.asarray(thumb, dtype=np.float32)).mean())
    slide.close()
    return {"level": level, "decode_errors": errors, "first_error": first, "thumb_mad": mad}


def damaged_coarse_levels(staged: Path, info: SeriesInfo) -> list[dict[str, Any]]:
    """Coarse pyramid levels (never level 0) that cannot be used: a few CPTAC series (2 OV J2K, 1 PDA JPEG slide) have a
    broken last tile row in their coarsest RESAMPLED levels (undecodable frame, or teal fill that disagrees with the DICOM
    THUMBNAIL) while the finer levels are intact. Levels are tested coarsest first and the scan stops at the first healthy
    level; the damaged ones are returned as ``{instance path, level, decode_errors, thumb_mad, ...}`` so the caller can
    re-stage the series without them (the report lists them). Healthy := no decode error and MAD <= THUMB_MAD_MAX."""
    import openslide

    install_openslide_ybr_fix()
    vol = info.volume                                   # largest first == OpenSlide level order
    with openslide.OpenSlide(str(staged)) as s:
        dims = list(s.level_dimensions)
    out = []
    for level in range(len(dims) - 1, 0, -1):
        r = _level_damage(staged, level)
        bad = r["decode_errors"] > 0 or (r["thumb_mad"] is not None and r["thumb_mad"] > THUMB_MAD_MAX)
        if not bad:
            break
        inst = next((i for i in vol if (i.width, i.height) == tuple(dims[level])), None)
        if inst is None:
            raise DicomSmError(f"{staged}: cannot map level {level} {dims[level]} to a VOLUME instance")
        out.append({**r, "instance": inst.path, "size": list(dims[level])})
    return out


def verify_staged(staged: Path, info: SeriesInfo, *, read_probe: bool = True) -> dict[str, Any]:
    """Open ``staged`` with OpenSlide and compare with the DICOM headers. Returns a flat dict; ``ok`` is the verdict and
    ``problems`` lists every failed check (empty when ok). ``read_probe`` additionally decodes one 256 px region at the
    slide centre (exercises the codec, JPEG 2000 included) and records its mean intensity."""
    import openslide

    install_openslide_ybr_fix()
    base, n_vol = info.base, len(info.volume)
    problems: list[str] = []
    row: dict[str, Any] = {"staged": str(staged), "n_volume_instances": n_vol, "codec": base.codec}
    try:
        slide = openslide.OpenSlide(str(staged))
    except Exception as exc:  # noqa: BLE001 - reported, never raised: the caller lists the slide as skipped
        return {**row, "ok": False, "problems": [f"openslide_open_failed: {type(exc).__name__}: {exc}"]}
    try:
        row.update(level_count=slide.level_count, level0_width=slide.dimensions[0], level0_height=slide.dimensions[1],
                   level_downsamples=[round(float(d), 4) for d in slide.level_downsamples],
                   mpp_x=_f(slide.properties.get("openslide.mpp-x")), mpp_y=_f(slide.properties.get("openslide.mpp-y")),
                   associated=sorted(slide.associated_images.keys()), vendor=slide.properties.get("openslide.vendor", ""))
        if row["vendor"] != "dicom":
            problems.append(f"vendor={row['vendor']!r} (expected 'dicom')")
        if slide.dimensions != (base.width, base.height):
            problems.append(f"level0 size {slide.dimensions} != DICOM base {(base.width, base.height)}")
        if slide.level_count != n_vol:
            problems.append(f"OpenSlide pyramid has {slide.level_count} level(s) but the series has {n_vol} VOLUME instance(s)")
        want = (base.mpp_x, base.mpp_y)
        got = (row["mpp_x"], row["mpp_y"])
        if None in want or None in got or any(abs(g - w) / w > MPP_REL_TOL for g, w in zip(got, want)):
            problems.append(f"OpenSlide mpp {got} != DICOM PixelSpacing {want}")
        if read_probe and not problems:
            w, h = slide.dimensions
            x0, y0 = max(w // 2 - 128, 0), max(h // 2 - 128, 0)
            import numpy as np

            region = np.asarray(slide.read_region((x0, y0), 0, (256, 256)).convert("RGB"))
            row["probe_mean"] = float(region.mean())
            row["probe_std"] = float(region.std())
            row["thumb_mad"] = thumbnail_mad(slide)
            if row["thumb_mad"] is not None and row["thumb_mad"] > THUMB_MAD_MAX:
                problems.append(f"coarsest level differs from the DICOM thumbnail (MAD {row['thumb_mad']:.1f} > {THUMB_MAD_MAX}): colour/orientation")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"verify_failed: {type(exc).__name__}: {exc}")
    finally:
        slide.close()
    return {**row, "ok": not problems, "problems": problems}


def instance_dicts(info: SeriesInfo) -> list[dict[str, Any]]:
    return [asdict(i) for i in info.instances]


def non_volume_instances(info: SeriesInfo) -> Sequence[Instance]:
    """Instances that must never be tiled (THUMBNAIL / LABEL / OVERVIEW / OTHER)."""
    return [i for i in info.instances if i.role != "VOLUME"]
