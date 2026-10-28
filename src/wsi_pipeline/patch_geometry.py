"""Physical patch geometry of the TRIDENT -> CONCH -> TITAN pipeline (pure arithmetic, no I/O on slides).

Everything here mirrors, line by line, the behaviour of third-party code that the pipeline relies on, so the
CPU-only audit ``scripts/evaluation/audit_surgen_patch_geometry.py`` can reason about it without running any
model. Source references (TRIDENT checkout ``$TRIDENT_REPO``):

* ``trident/wsi_objects/WSI.py::_fetch_magnification`` -- level-0 magnification is BUCKETED from the MPP
  (mpp < 0.16 -> 80x, < 0.2 -> 60x, < 0.3 -> 40x, < 0.6 -> 20x, ...).
* ``trident/wsi_objects/WSI.py::extract_tissue_coords`` -- patching is created with ``src_mag=self.mag`` and
  ``dst_mag=target_mag`` (NOT with the measured MPP).
* ``trident/wsi_objects/WSIPatcher.py::__init__`` -- ``src_pixel_size = 10/src_mag`` (nominal), ``dst_pixel_size
  = 10/dst_mag``, ``downsample = dst/src``, ``patch_size_src = round(patch_size*downsample)`` (python ``round``),
  lattice step = ``patch_size_src - overlap_src`` in level-0 px, saved coords = top-left corners (level-0 px).
* ``WSIPatcher._prepare`` / ``WSI.get_best_level_and_custom_downsample`` -- pyramid level choice
  (tolerance 0.1), ``patch_size_level = round(patch_size_src / int(level_downsample))``; the patch read at that
  level is resized to ``patch_size`` (``get_tile_xy``).
* ``trident/IO.py::coords_to_h5`` -- attribute ``patch_size_level0 = patch_size * src_mag // target_mag``.
* ``trident/wsi_objects/CZIWSI.py::_lazy_initialize`` -- CZI levels are SYNTHETIC powers of two (1, 2, 4, ...).
* TITAN (``MahmoodLab/TITAN`` ``vision_transformer.py::preprocess_features``): grid index
  ``floor((coords - coords.min) / patch_size_lv0)`` scattered with ``index_add_`` (colliding tiles are SUMMED);
  ALiBi bias = -slope * Euclidean distance in GRID units. ``modeling_titan.py`` documents ``patch_size_lv0`` as
  "1024 if slide is 40x, 512 if slide is 20x", i.e. the lattice step in level-0 px.
"""
from __future__ import annotations

import ast
import glob
import math
from typing import Iterable, Sequence

import numpy as np

# --------------------------------------------------------------------------------- TRIDENT arithmetic


def trident_mag_bucket(mpp: float | None) -> int | None:
    """``WSI._fetch_magnification``: nominal level-0 magnification bucketed from the MPP (None when > 2.4)."""
    if mpp is None:
        return None
    for limit, mag in ((0.16, 80), (0.2, 60), (0.3, 40), (0.6, 20), (1.2, 10), (2.4, 5)):
        if mpp < limit:
            return mag
    return None


def czi_level_downsamples(width: int, height: int) -> list[float]:
    """``CZIWSI._lazy_initialize``: synthetic pyramid, halve until the short side is <= 512 px."""
    ds = [1.0]
    w, h = int(width), int(height)
    while min(w, h) > 512:
        ds.append(ds[-1] * 2.0)
        w, h = int(math.ceil(w / 2.0)), int(math.ceil(h / 2.0))
    return ds


def best_level_and_custom_downsample(level_downsamples: Sequence[float], downsample: float,
                                     tolerance: float = 0.01) -> tuple[int, float]:
    """Copy of ``WSI.get_best_level_and_custom_downsample`` (the patcher calls it with tolerance 0.1)."""
    for level, ld in enumerate(level_downsamples):
        if abs(ld - downsample) <= tolerance:
            return level, 1.0
    if downsample >= level_downsamples[0]:
        closest_level, closest = None, None
        for level, ld in enumerate(level_downsamples):
            if ld <= downsample:
                closest_level, closest = level, ld
            else:
                break
        if closest_level is not None:
            return closest_level, downsample / closest
    else:
        for level, ld in enumerate(level_downsamples):
            if ld >= downsample:
                return level, ld / downsample
    raise ValueError(f"No suitable level found for downsample {downsample}.")


def trident_patching(mpp: float, level_downsamples: Sequence[float], *, patch_size: int = 512, target_mag: int = 20,
                     overlap: int = 0) -> dict:
    """What TRIDENT ``--mag target_mag --patch-size patch_size --overlap overlap`` really does for one slide.

    ``mpp`` is the measured level-0 MPP (um/px). Returns both the ACTUAL behaviour (nominal-magnification
    arithmetic) and the physically IDEAL one (true MPP), plus the discrepancy.
    """
    mag = trident_mag_bucket(mpp)
    if mag is None:
        raise ValueError(f"mpp={mpp} is outside TRIDENT's supported range")
    dst_px = 10.0 / target_mag
    src_px_nominal = 10.0 / mag
    ds_nominal = dst_px / src_px_nominal
    patch_size_src = round(patch_size * ds_nominal)  # python round() (banker's) exactly as in WSIPatcher
    overlap_src = round(overlap * ds_nominal)
    step = patch_size_src - overlap_src
    level, _ = best_level_and_custom_downsample(level_downsamples, ds_nominal, tolerance=0.1)
    level_ds = int(level_downsamples[level])
    patch_size_level = round(patch_size_src / level_ds)
    resize_factor = patch_size / patch_size_level  # get_tile_xy resizes level read -> patch_size
    fov_um = patch_size_src * mpp
    ds_true = dst_px / mpp
    ideal_window = patch_size * ds_true
    ideal_level, ideal_custom = best_level_and_custom_downsample(level_downsamples, ds_true, tolerance=0.1) \
        if ds_true >= level_downsamples[0] else (0, 1.0)
    return {
        "mpp_level0": float(mpp), "mag_bucket": mag, "src_pixel_nominal_um": src_px_nominal, "dst_pixel_um": dst_px,
        "downsample_nominal": ds_nominal, "patch_size_src_px": int(patch_size_src), "step_px": int(step),
        "level_used": int(level), "level_downsample": level_ds, "patch_size_level_px": int(patch_size_level),
        "resize_after_read": float(resize_factor),
        "patch_size_level0_attr": int(patch_size * mag // target_mag),
        "fov_um_actual": float(fov_um), "fov_um_target": float(patch_size * dst_px),
        "effective_mpp_um_per_px": float(fov_um / patch_size),
        "fov_scale_error": float(fov_um / (patch_size * dst_px) - 1.0),
        "downsample_true": float(ds_true), "window_px_ideal": float(ideal_window),
        "ideal_level": int(ideal_level), "ideal_resize_factor": float(ideal_custom),
        "ideal_round_error_px": float(round(ideal_window) - ideal_window),
    }


def grid_tile_count(width: int, height: int, step: int) -> int:
    """Number of lattice positions ``WSIPatcher._compute_cols_rows`` enumerates (before tissue masking)."""
    return int(math.ceil(width / step)) * int(math.ceil(height / step))


def positional_drift_um(width_px: int, mpp: float, window_px_float: float, window_px_used: int) -> float:
    """Accumulated physical position error along one row if the ideal (non-integer) window is rounded."""
    n_cols = width_px / window_px_used
    return abs(window_px_float - window_px_used) * mpp * n_cols


# ------------------------------------------------------------------------------------ TITAN grid


def numpy_titan_grid(coords: np.ndarray, patch_size_lv0: int) -> np.ndarray:
    """numpy copy of the grid-index part of TITAN ``preprocess_features`` (offset, floor-div, re-offset)."""
    xy = np.asarray(coords, dtype=np.int64)[:, :2]
    g = (xy - xy.min(axis=0)) // int(patch_size_lv0)
    return g - g.min(axis=0)


def load_titan_preprocess(search: Iterable[str] | None = None):
    """Return TITAN's own ``preprocess_features`` function (the exact source from the HF module cache) or None.

    The function is extracted with ``ast`` and compiled against ``torch`` only (no model, no timm import).
    """
    patterns = list(search) if search else [
        "~/.cache/huggingface/modules/transformers_modules/MahmoodLab/TITAN/*/vision_transformer.py"]
    import os

    for pat in patterns:
        for path in sorted(glob.glob(os.path.expanduser(pat))):
            try:
                src = open(path, encoding="utf-8").read()
                node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "preprocess_features")
                import torch

                ns: dict = {"torch": torch}
                exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)  # noqa: S102
                fn = ns["preprocess_features"]
                fn.__source_path__ = path
                return fn
            except Exception:
                continue
    return None


def titan_grid_stats(coords: np.ndarray, patch_size_lv0: int, *, titan_fn=None) -> dict:
    """Occupancy statistics of the TITAN grid for ``coords`` and a given ``patch_size_lv0``.

    ``collisions`` = tiles that share a grid cell with another tile (TITAN would SUM their features via
    ``index_add_``): ``n_tiles - n_distinct_cells``. ``occupancy`` = occupied cells / bounding-box cells.
    ``mean_nn_grid`` = mean Euclidean distance (in grid units) from an occupied cell to its nearest other cell
    (1.0 on a dense contiguous grid). If ``titan_fn`` (the real function) is given the cell set is taken from
    it and cross-checked with the numpy version.
    """
    xy = np.asarray(coords, dtype=np.int64)[:, :2]
    n = int(len(xy))
    g = numpy_titan_grid(xy, patch_size_lv0)
    out: dict = {"patch_size_lv0": int(patch_size_lv0), "n_tiles": n}
    if n == 0:
        return out | {"n_cells": 0, "collisions": 0, "grid_h": 0, "grid_w": 0, "bbox_cells": 0, "occupancy": float("nan"),
                      "mean_nn_grid": float("nan"), "median_nn_grid": float("nan"), "titan_fn_agrees": None}
    cells = np.unique(g, axis=0)
    h, w = (g.max(axis=0) + 1).tolist()
    out.update({"n_cells": int(len(cells)), "collisions": int(n - len(cells)), "grid_h": int(h), "grid_w": int(w),
                "bbox_cells": int(h) * int(w), "occupancy": float(len(cells)) / (int(h) * int(w))})
    if len(cells) > 1:
        from scipy.spatial import cKDTree

        d, _ = cKDTree(cells.astype(np.float64)).query(cells.astype(np.float64), k=2)
        out["mean_nn_grid"], out["median_nn_grid"] = float(d[:, 1].mean()), float(np.median(d[:, 1]))
    else:
        out["mean_nn_grid"] = out["median_nn_grid"] = float("nan")
    out["titan_fn_agrees"] = None
    if titan_fn is not None:
        import torch

        feats = torch.ones((n, 1))
        _, _, mask = titan_fn(feats, torch.from_numpy(xy), int(patch_size_lv0))
        out["titan_fn_agrees"] = bool(int(mask.sum().item()) == len(cells))
    return out


def synthetic_lattice(n_cols: int, n_rows: int, step: int, *, tissue_fraction: float = 0.78, jitter_px: float = 0.0,
                      seed: int = 0, origin: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Regular lattice of top-left corners (col*step, row*step), thinned by an elliptical tissue mask."""
    rr, cc = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    cy, cx = (n_rows - 1) / 2.0, (n_cols - 1) / 2.0
    ry, rx = max(n_rows / 2.0, 1e-9), max(n_cols / 2.0, 1e-9)
    inside = ((rr - cy) / ry) ** 2 + ((cc - cx) / rx) ** 2 <= 1.0
    if tissue_fraction < 0.785:  # additionally thin deterministically towards the requested fraction
        rng = np.random.default_rng(seed)
        inside &= rng.random(inside.shape) < min(1.0, tissue_fraction / 0.785)
    cols, rows = cc[inside], rr[inside]
    xy = np.stack([cols * step + origin[0], rows * step + origin[1]], axis=1).astype(np.float64)
    if jitter_px:
        xy = xy + np.random.default_rng(seed + 1).normal(0.0, jitter_px, xy.shape)
    return np.rint(xy).astype(np.int64)


# ------------------------------------------------------------------------------ empirical step


def estimate_lattice_step(coords: np.ndarray, *, noise_tol: float = 0.0) -> dict:
    """Minimal non-zero coordinate difference and gcd per axis (and a robust step).

    With ``noise_tol == 0`` the values are exact integers (TRIDENT output): min diff and gcd of all unique
    differences. With ``noise_tol > 0`` unique values closer than ``noise_tol`` are first merged (cluster
    means), then the step is the median of the cluster gaps within 1.5x of the smallest gap.
    """
    xy = np.asarray(coords)[:, :2]
    res: dict = {}
    steps = []
    for name, col in (("x", xy[:, 0]), ("y", xy[:, 1])):
        u = np.unique(col)
        if noise_tol > 0 and len(u) > 1:
            groups, cur = [], [u[0]]
            for v in u[1:]:
                if v - cur[-1] <= noise_tol:
                    cur.append(v)
                else:
                    groups.append(np.mean(cur)), cur.clear(), cur.append(v)
            groups.append(np.mean(cur))
            u = np.asarray(groups)
        d = np.diff(u)
        d = d[d > 0]
        if len(d) == 0:
            res[f"min_diff_{name}"] = res[f"gcd_{name}"] = res[f"robust_step_{name}"] = None
            continue
        smallest = float(d.min())
        robust = float(np.median(d[d <= 1.5 * smallest]))
        res[f"min_diff_{name}"] = smallest if noise_tol else int(smallest)
        res[f"gcd_{name}"] = None if noise_tol else int(np.gcd.reduce(d.astype(np.int64)))
        res[f"robust_step_{name}"] = robust
        steps.append(robust)
    res["step_estimate"] = float(np.median(steps)) if steps else None
    return res


def titan_patch_size_lv0(coords, default: int = 512) -> int:
    """THE per-slide TITAN ``patch_size_lv0`` used by every TITAN / pruned-TITAN / token-baseline call in the repo.

    = the slide's level-0 lattice step: the minimum positive difference between unique coordinate values over
    both axes. For TRIDENT coords without overlap this equals the ``patch_size_level0`` attribute
    (``patch_size * src_mag // target_mag``: 512 at 20x, 1024 at 40x, 2048 on SURGEN's 80x bucket) and TITAN's
    own documentation ("1024 if slide is 40x, 512 if slide is 20x"); with it TITAN's grid indices
    ``floor((xy - min) / patch_size_lv0)`` are contiguous (one grid unit per lattice step). Same rule as
    ``src/models/wsi/alibi.py::_infer_tile_pitch`` (the WSI-EAF forecaster's geometry). ``default`` is returned
    when no axis has two distinct values (single-tile slides: the grid is then trivially one cell).
    Accepts numpy arrays or torch tensors ``[N, >=2]``."""
    if hasattr(coords, "detach"):
        coords = coords.detach().cpu().numpy()
    xy = np.asarray(coords)[:, :2].astype(np.int64)
    steps = [int(d[d > 0].min()) for d in (np.diff(np.unique(xy[:, a])) for a in (0, 1)) if (d > 0).any()]
    return min(steps) if steps else int(default)


# ------------------------------------------------------------------------------------ verdict


def classify_patch_size(p: int, step: int) -> dict:
    """How TITAN's grid sees a lattice of spacing ``step`` px when told ``patch_size_lv0 = p``."""
    if p == step:
        kind, ratio = "exact", 1.0
    elif p < step and step % p == 0:
        kind, ratio = f"sparse_x{step // p}", step / p
    elif p < step:
        kind, ratio = "irregular_gaps", step / p
    else:
        kind, ratio = "collisions", step / p
    return {"patch_size_lv0": int(p), "step_px": int(step), "grid_spacing_units": float(ratio), "kind": kind,
            "alibi_distance_inflation": float(ratio)}


def required_patch_size_level0(step_px: int, overlap_px: int = 0) -> int:
    """TITAN needs one grid unit per lattice step: ``patch_size_lv0`` == level-0 step (== TRIDENT attr if no overlap)."""
    return int(step_px)


def decide_verdict(*, trident_attr: int, empirical_steps: Sequence[float], reference_value: int,
                   hypothesis_collisions: dict[str, int]) -> dict:
    """Machine-readable decision. ``trident_attr``: ``patch_size_level0`` TRIDENT writes for the slide(s)."""
    steps = [s for s in empirical_steps if s]
    consistent = bool(steps) and all(abs(s - trident_attr) < 0.5 for s in steps)
    required = required_patch_size_level0(trident_attr)
    return {
        "patch_size_level0_required": required,
        "attr_matches_empirical_step": consistent,
        "reference_value": int(reference_value),
        "reference_command_correct": int(reference_value) == required,
        "reference_effect": classify_patch_size(int(reference_value), required),
        "hypotheses_with_collisions": sorted(k for k, v in hypothesis_collisions.items() if v > 0),
    }
