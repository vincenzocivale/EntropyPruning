"""Metadata-first reader adapter for Zeiss CZI whole-slide files (SURGEN / SR386, Valentino BRAF).

Design constraints (CPU-only audit workflow):

* NO torch import and NO hard dependency on a CZI library. The backend (``pylibCZIrw``) is imported
  lazily on first use; ``import src.wsi_pipeline.czi_reader`` always works and a missing backend
  raises :class:`CziBackendUnavailable` (an ``ImportError``) with the install hint.
* Metadata-only by default. The pixel-reading helpers are :func:`read_thumbnail`, hard-capped
  at ``MAX_THUMBNAIL_PX`` pixels on the long side, decoded from the lowest pyramid resolution
  (``zoom = max_px / max(w, h)``). :func:`read_region` reads ONE explicit region (capped at
  ``MAX_REGION_LEVEL0_PIXELS``); there is no bulk/tile-extraction helper here on purpose.
* The backend is duck-typed (``open_czi(path)`` context manager with ``total_bounding_rectangle``,
  ``scenes_bounding_rectangle``, ``pixel_types``, ``metadata``, ``enumerate_subblocks``, ``read``),
  so tests can inject a fake through :func:`set_backend`.

CZI units: scaling ``Distance`` values are metres per pixel (SI) irrespective of the
``DefaultUnitFormat`` display string; this module converts them to micrometres (MPP).
"""
from __future__ import annotations

import importlib
import os
import struct
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

INSTALL_HINT = "python -m pip install pylibCZIrw==6.1.0  (pinned in environment.yml; installed in eaf_env 2026-10-02)"
MAX_THUMBNAIL_PX = 512
_BACKEND_OVERRIDE: Any = None
_ATTACHMENT_ROLES = {"thumbnail": "thumbnail", "label": "label", "slidepreview": "macro"}


class CziBackendUnavailable(ImportError):
    """Raised when a CZI backend is needed but no reader library can be imported."""


def set_backend(backend: Any) -> None:
    """Inject a backend module/object exposing ``open_czi`` (tests). ``None`` restores lazy import."""
    global _BACKEND_OVERRIDE
    _BACKEND_OVERRIDE = backend


def _load_backend() -> Any:
    if _BACKEND_OVERRIDE is not None:
        return _BACKEND_OVERRIDE
    try:
        return importlib.import_module("pylibCZIrw.czi")
    except Exception as exc:  # ImportError or a broken native library
        raise CziBackendUnavailable(
            f"No CZI reader available (pylibCZIrw could not be imported: {exc!r}). Install with: {INSTALL_HINT}"
        ) from exc


def backend_available() -> bool:
    try:
        _load_backend()
        return True
    except CziBackendUnavailable:
        return False


def backend_versions() -> dict:
    """Versions of the reader library (None when not installed); never raises."""
    out: dict = {}
    try:
        from importlib import metadata

        for pkg in ("pylibCZIrw", "numpy", "Pillow"):
            try:
                out[pkg] = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                out[pkg] = None
    except Exception:  # pragma: no cover
        pass
    out["backend_injected"] = _BACKEND_OVERRIDE is not None
    return out


# ---------------------------------------------------------------------------------------- open/close


class CziDocument:
    """Thin open/close wrapper (context manager) around the backend document."""

    def __init__(self, path: str | os.PathLike, backend: Any = None) -> None:
        self.path = str(path)
        self._backend = backend if backend is not None else _load_backend()
        self._ctx = self._backend.open_czi(self.path)
        self.doc = self._ctx.__enter__() if hasattr(self._ctx, "__enter__") else self._ctx
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if hasattr(self._ctx, "__exit__"):
            try:
                self._ctx.__exit__(None, None, None)
            except Exception:
                pass
        elif hasattr(self.doc, "close"):
            self.doc.close()

    def __enter__(self) -> "CziDocument":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_czi(path: str | os.PathLike, backend: Any = None) -> CziDocument:
    return CziDocument(path, backend)


def close_czi(document: CziDocument) -> None:
    document.close()


# ------------------------------------------------------------------------------------- parse helpers


def _as_list(value: Any) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _get(d: Any, *keys: str, default: Any = None) -> Any:
    cur = d
    for key in keys:
        if not isinstance(cur, Mapping) or key not in cur:
            return default
        cur = cur[key]
    return default if cur is None else cur


def _to_float(value: Any) -> float | None:
    try:
        out = float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _rect(r: Any) -> dict:
    return {"x": int(r.x), "y": int(r.y), "w": int(r.w), "h": int(r.h)}


def parse_scaling_mpp(md: Mapping | None) -> dict:
    """Pixel size from ``Scaling/Items/Distance``: metres per pixel -> micrometres (MPP)."""
    items = _as_list(_get(md or {}, "ImageDocument", "Metadata", "Scaling", "Items", "Distance"))
    vals: dict[str, float] = {}
    for it in items:
        if isinstance(it, Mapping):
            v = _to_float(it.get("Value"))
            if it.get("@Id") in ("X", "Y") and v is not None and v > 0:
                vals[it["@Id"]] = v * 1e6  # metres -> micrometres
    mpp_x, mpp_y = vals.get("X"), vals.get("Y")
    have = [v for v in (mpp_x, mpp_y) if v is not None]
    return {
        "mpp_x": mpp_x,
        "mpp_y": mpp_y,
        "mpp": (sum(have) / len(have)) if have else None,
        "mpp_isotropic": bool(mpp_x and mpp_y and abs(mpp_x - mpp_y) / max(mpp_x, mpp_y) < 1e-3),
        "mpp_unit": "um_per_pixel (CZI scaling is metres per pixel, x1e6)",
    }


def parse_objective(md: Mapping | None) -> dict:
    im = _get(md or {}, "ImageDocument", "Metadata", default={})
    obj = _as_list(_get(im, "Information", "Instrument", "Objectives", "Objective"))
    first = obj[0] if obj and isinstance(obj[0], Mapping) else {}
    nominal = _to_float(first.get("NominalMagnification"))
    name = first.get("@Name") or _get(im, "Scaling", "AutoScaling", "ObjectiveName")
    channels = _as_list(_get(im, "Information", "Image", "Dimensions", "Channels", "Channel"))
    total = None
    for ch in channels:
        total = _to_float(_get(ch, "CustomAttributes", "MM.TotalMagnification")) if isinstance(ch, Mapping) else None
        if total is not None:
            break
    return {
        "objective_nominal_magnification": nominal,
        "objective_name": name,
        "objective_na": _to_float(first.get("LensNA")),
        "total_magnification": total,
    }


def parse_channels(md: Mapping | None, backend_pixel_types: Mapping | None) -> dict:
    image = _get(md or {}, "ImageDocument", "Metadata", "Information", "Image", default={})
    channels = _as_list(_get(image, "Dimensions", "Channels", "Channel"))
    names = [str(c.get("@Name") or c.get("@Id")) for c in channels if isinstance(c, Mapping)]
    ptypes = sorted({str(v) for v in (backend_pixel_types or {}).values()})
    if not ptypes and _get(image, "PixelType"):
        ptypes = [str(image["PixelType"])]
    size_c = _to_float(_get(image, "SizeC"))
    return {
        "pixel_types": ptypes,
        "channel_names": names,
        "n_channels": int(size_c) if size_c else (len(names) or None),
        "component_bit_count": _to_float(_get(image, "ComponentBitCount")),
        "is_rgb_like": bool(ptypes) and all(p.lower().startswith(("bgr", "rgb")) for p in ptypes),
        "compression": _get(image, "OriginalCompressionMethod"),
    }


def parse_scenes_meta(md: Mapping | None) -> dict:
    image = _get(md or {}, "ImageDocument", "Metadata", "Information", "Image", default={})
    scenes = _as_list(_get(image, "Dimensions", "S", "Scenes", "Scene"))
    pyr = [_get(s, "PyramidInfo", default={}) for s in scenes if isinstance(s, Mapping)]
    size_s, size_m = _to_float(_get(image, "SizeS")), _to_float(_get(image, "SizeM"))
    return {
        "meta_size_s": int(size_s) if size_s else None,
        "meta_size_m_mosaic_tiles": int(size_m) if size_m else None,
        "scene_names": [str(s.get("@Name")) for s in scenes if isinstance(s, Mapping)],
        "meta_pyramid_layers_count": (_to_float(pyr[0].get("PyramidLayersCount")) if pyr else None),
        "meta_minification_factor": (_to_float(pyr[0].get("MinificationFactor")) if pyr else None),
        "meta_size_x": _to_float(_get(image, "SizeX")),
        "meta_size_y": _to_float(_get(image, "SizeY")),
    }


def pyramid_from_subblocks(doc: Any, width: int, height: int) -> dict | None:
    """Real pyramid structure from sub-block headers (no pixel data): ratio = logical / physical size."""
    if not hasattr(doc, "enumerate_subblocks"):
        return None
    counts: dict[float, int] = {}

    def _cb(_index, info) -> bool:
        phys = max(float(info.physicalSize.w), 1.0)
        ratio = round(float(info.logicalRect.w) / phys, 3)
        counts[ratio] = counts.get(ratio, 0) + 1
        return True

    doc.enumerate_subblocks(_cb)
    if not counts:
        return None
    ds = sorted(counts)
    return {
        "level_downsamples": ds,
        "level_dimensions": [[int(-(-width // d)), int(-(-height // d))] for d in ds],
        "level_subblock_counts": [counts[d] for d in ds],
    }


def pyramid_from_meta(width: int, height: int, layers: float | None, factor: float | None) -> dict | None:
    if not layers or not factor:
        return None
    ds = [float(factor) ** i for i in range(int(layers))]
    return {"level_downsamples": ds, "level_dimensions": [[int(-(-width // d)), int(-(-height // d))] for d in ds],
            "level_subblock_counts": None}


def read_attachment_names(path: str | os.PathLike) -> list[str]:
    """Names of the CZI attachments (``Thumbnail``, ``Label``, ``SlidePreview`` ...) by parsing the
    ZISRAWFILE header and the attachment directory only (a few KB read; no pixel data)."""
    with open(path, "rb") as fh:
        head = fh.read(32 + 80)
        if len(head) < 112 or not head.startswith(b"ZISRAWFILE"):
            raise ValueError(f"not a CZI file (missing ZISRAWFILE): {path}")
        (att_pos,) = struct.unpack_from("<q", head, 32 + 72)
        if att_pos <= 0:
            return []
        fh.seek(att_pos)
        seg = fh.read(32 + 256)
        if len(seg) < 288 or not seg.startswith(b"ZISRAWATTDIR"):
            return []
        (count,) = struct.unpack_from("<i", seg, 32)
        if not 0 <= count <= 10000:
            return []
        raw = fh.read(128 * count)
    names: list[str] = []
    for i in range(min(count, len(raw) // 128)):
        entry = raw[i * 128:(i + 1) * 128]
        names.append(entry[48:128].split(b"\0", 1)[0].decode("ascii", "replace"))
    return names


def attachment_flags(names: Iterable[str]) -> dict:
    low = {n.lower() for n in names}
    return {f"has_{role}": key in low for key, role in _ATTACHMENT_ROLES.items()}


# --------------------------------------------------------------------------------------- main API


def read_czi_metadata(path: str | os.PathLike, backend: Any = None) -> dict:
    """Metadata-only description of one CZI file (no pixel decoding)."""
    p = Path(path)
    out: dict = {"path": str(p), "file_size_bytes": p.stat().st_size, "warnings": []}
    with open_czi(p, backend) as handle:
        doc = handle.doc
        rect = doc.total_bounding_rectangle
        width, height = int(rect.w), int(rect.h)
        try:
            md = doc.metadata
        except Exception as exc:  # metadata xml unparsable
            md, out["warnings"] = None, out["warnings"] + [f"metadata_unreadable:{exc!r}"]
        scenes_rects = {}
        try:
            scenes_rects = {int(k): _rect(v) for k, v in dict(doc.scenes_bounding_rectangle).items()}
        except Exception:
            pass
        try:
            ptypes = dict(doc.pixel_types)
        except Exception:
            ptypes = {}
        out.update({
            "width": width, "height": height,
            "origin_x": int(rect.x), "origin_y": int(rect.y),
            "bounding_box": _rect(rect),
            "n_scenes": len(scenes_rects) or None,
            "scene_bounding_rectangles": scenes_rects,
        })
        out.update(parse_scaling_mpp(md))
        out.update(parse_objective(md))
        out.update(parse_channels(md, ptypes))
        meta_scene = parse_scenes_meta(md)
        out.update(meta_scene)
        pyr = pyramid_from_subblocks(doc, width, height)
        out["pyramid_source"] = "subblocks" if pyr else None
        if pyr is None:
            pyr = pyramid_from_meta(width, height, meta_scene["meta_pyramid_layers_count"], meta_scene["meta_minification_factor"])
            out["pyramid_source"] = "metadata" if pyr else "none"
        pyr = pyr or {"level_downsamples": [1.0], "level_dimensions": [[width, height]], "level_subblock_counts": None}
        out.update(pyr)
        out["n_levels"] = len(pyr["level_downsamples"])
    n_m = out.get("meta_size_m_mosaic_tiles")
    out["is_mosaic"] = bool(n_m and n_m > 1)
    out["is_multi_scene"] = bool((out["n_scenes"] or 0) > 1 or (meta_scene["meta_size_s"] or 0) > 1)
    try:
        names = read_attachment_names(p)
        out["attachments"] = names
        out.update(attachment_flags(names))
    except Exception as exc:
        out["attachments"] = None
        out.update({"has_thumbnail": None, "has_label": None, "has_macro": None})
        out["warnings"].append(f"attachments_unreadable:{exc!r}")
    if out["mpp"] is None:
        out["warnings"].append("missing_mpp")
    elif not 0.02 <= out["mpp"] <= 5.0:
        out["warnings"].append(f"implausible_mpp:{out['mpp']:.4g}")
    return out


def read_thumbnail(source: "str | os.PathLike | CziDocument", max_size: int = MAX_THUMBNAIL_PX, backend: Any = None):
    """Decode a tiny overview (<= ``MAX_THUMBNAIL_PX`` on the long side) as an RGB uint8 array.

    Used only to verify that decoding works; the requested zoom hits the lowest pyramid level.
    """
    import numpy as np  # lazy: keep the module importable in minimal environments

    max_size = int(max_size)
    if not 1 <= max_size <= MAX_THUMBNAIL_PX:
        raise ValueError(f"thumbnail size must be in [1, {MAX_THUMBNAIL_PX}] (got {max_size}); tile extraction is out of scope")
    own = not isinstance(source, CziDocument)
    handle = open_czi(source, backend) if own else source
    try:
        rect = handle.doc.total_bounding_rectangle
        zoom = min(1.0, max_size / float(max(rect.w, rect.h)))
        arr = np.asarray(handle.doc.read(roi=(int(rect.x), int(rect.y), int(rect.w), int(rect.h)), zoom=zoom,
                                         plane={"C": 0, "Z": 0, "T": 0}))
    finally:
        if own:
            handle.close()
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr[:, :, ::-1].copy()  # pylibCZIrw returns BGR


# Hard cap on the level-0 area a single read may cover (guards against accidental bulk reads): 8192 x 8192 px.
MAX_REGION_LEVEL0_PIXELS = 8192 * 8192


def _to_rgb_uint8(arr):
    import numpy as np

    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr[:, :, ::-1].copy()  # pylibCZIrw returns BGR


def read_region(source: "str | os.PathLike | CziDocument", location: Sequence[int], level: int, size: Sequence[int], *,
                zoom: float | None = None, backend: Any = None):
    """Read ONE region as an RGB uint8 array (H, W, 3); mirrors TRIDENT ``CZIWSI.read_region``.

    * ``location`` = (x, y) in TRIDENT level-0 coordinates, i.e. RELATIVE to the CZI total bounding rectangle
      (which can have a negative origin, e.g. SURGEN x0 = -439200): the origin (x0, y0) is added here.
    * ``level`` = synthetic power-of-two TRIDENT level (downsample ``2**level``); ``size`` = (w, h) in pixels AT
      THAT LEVEL, so the level-0 ROI is ``ceil(size * 2**level)`` and the library is asked for ``zoom = 1/2**level``
      (served from the stored pyramid sub-blocks, no full-resolution decode).
    * ``zoom`` overrides the default ``1/2**level`` (used by :func:`read_window` to hit an exact output size).
    * Reading is capped at ``MAX_REGION_LEVEL0_PIXELS`` level-0 pixels (no accidental bulk reads).
    Background pixels (holes in the mosaic) are black, like TRIDENT.
    """
    level = int(level)
    if level < 0:
        raise ValueError(f"level must be >= 0 (got {level})")
    w, h = int(size[0]), int(size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid size={tuple(size)}")
    ds = float(2 ** level)
    roi_w, roi_h = int(-(-w * ds // 1)), int(-(-h * ds // 1))
    if roi_w * roi_h > MAX_REGION_LEVEL0_PIXELS:
        raise ValueError(f"region of {roi_w}x{roi_h} level-0 px exceeds the {MAX_REGION_LEVEL0_PIXELS}-px read cap")
    z = float(zoom) if zoom is not None else 1.0 / ds
    if not 0.0 < z <= 1.0:
        raise ValueError(f"zoom must be in (0, 1] (got {z})")
    own = not isinstance(source, CziDocument)
    handle = open_czi(source, backend) if own else source
    try:
        rect = handle.doc.total_bounding_rectangle
        roi = (int(rect.x) + int(location[0]), int(rect.y) + int(location[1]), roi_w, roi_h)
        arr = handle.doc.read(roi=roi, zoom=z, plane={"C": 0, "Z": 0, "T": 0})
    finally:
        if own:
            handle.close()
    return _to_rgb_uint8(arr)


def window_pyramid_level(window_px: int, output_size: int) -> int:
    """Deepest synthetic pyramid level whose read of the window still has >= ``output_size`` px per side."""
    level = 0
    while int(window_px) // (2 ** (level + 1)) >= int(output_size):
        level += 1
    return level


def read_window(source: "str | os.PathLike | CziDocument", location: Sequence[int], window_px: int, output_size: int, *,
                backend: Any = None):
    """Level-0 ``window_px`` x ``window_px`` window at TRIDENT coords ``location`` delivered at ``output_size`` px.

    CZI counterpart of ``OpenSlideCoordinateDataset``'s "read window, BICUBIC-resize to the encoder input".
    Implementation choice (validated by ``scripts/evaluation/validate_surgen_czi_read.py``): read the window from the
    deepest stored pyramid level that still has >= ``output_size`` px (SURGEN 2048 -> level 2, 512 px, exactly TRIDENT's
    own ``CZIWSI.read_region`` call, zoom 1/4; 16x fewer pixels than a level-0 decode) and finish with PIL BICUBIC to
    ``output_size``. This reproduces the image TRIDENT's patch-encoder flow sees (512 -> 448). A full-resolution decode
    + BICUBIC differs slightly because the scanner pyramid is not an exact decimation of level 0 (quantified in the
    validation report); a direct ``zoom = output/window`` library read was rejected (it failed the declared
    tolerance against TRIDENT's flow in the first validation run).
    """
    window_px, output_size = int(window_px), int(output_size)
    if window_px <= 0 or output_size <= 0:
        raise ValueError("window_px and output_size must be positive")
    level = window_pyramid_level(window_px, output_size)
    side = -(-window_px // (2 ** level))
    arr = read_region(source, location, level, (side, side), backend=backend)
    if arr.shape[0] != output_size or arr.shape[1] != output_size:
        arr = _np_resize(arr, output_size)
    return arr


def _np_resize(arr, size: int):
    import numpy as np
    from PIL import Image

    return np.asarray(Image.fromarray(arr).resize((size, size), Image.Resampling.BICUBIC))


# ------------------------------------------------------------------- tile / scale planning (no I/O)


def trident_magnification_from_mpp(mpp: float | None) -> int | None:
    """Mirror of TRIDENT ``WSI._fetch_magnification`` bucketing (informational only)."""
    if mpp is None:
        return None
    for limit, mag in ((0.16, 80), (0.2, 60), (0.3, 40), (0.6, 20), (1.2, 10), (2.4, 5)):
        if mpp < limit:
            return mag
    return None


def plan_tiles(width: int, height: int, mpp: float | None, target_mpp: float = 0.5, patch_size: int = 512,
               tissue_fraction: float = 0.4) -> dict:
    """Grid tile count at the frozen recipe (20x = 0.5 um/px, 512 px, stride 512) from dimensions only."""
    if not mpp:
        return {"downsample_to_target": None, "grid_tiles": None, "est_tiles": None, "needs_resize": None,
                "pyramid_level_for_target": None}
    ds = target_mpp / mpp
    side_um = patch_size * target_mpp
    cols, rows = int(width * mpp // side_um), int(height * mpp // side_um)
    grid = max(cols, 0) * max(rows, 0)
    level = 0
    while 2 ** (level + 1) <= ds * 1.1:
        level += 1
    return {"downsample_to_target": ds, "grid_tiles": grid, "est_tiles": int(round(grid * tissue_fraction)),
            "needs_resize": abs(ds / (2 ** level) - 1.0) > 0.1, "pyramid_level_for_target": level}
