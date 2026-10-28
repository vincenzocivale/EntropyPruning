"""Training-free tile selectors for the `wsi_baselines_v1` comparison (see docs/wsi_baselines.md).

One entry point, ``select_tiles(method, coords, *, features, scores, budget, seed, patch_size_level0)``,
returns SORTED int64 indices into ``coords`` (level-0 xy of the tile top-left corners). ``budget`` is an
absolute ``int`` k or a ``float`` ratio in (0, 1]. ``patch_size_level0`` is the tile footprint / lattice step
at level 0 (512 at 20x, 1024 at 40x, 2048 on SURGEN); ``grid`` uses ``lattice_step(coords)`` and falls back to
it only for single-tile slides, so passing TITAN's ``patch_size_level0`` is safe.

Methods
  random_k     uniform without replacement, seeded.
  grid         keep every s-th lattice row/column (s from ``stride`` or nearest to 1/sqrt(ratio)); the s x s
               phase with the most tissue tiles is kept (deterministic).
  cluster_k    Yottixel mosaic (Kalra et al., MedIA 2020; github.com/KimiaLabMayo/yottixel @ 7ef1239,
               yottixel_kimianet/helper_functions.py::get_mosaic): k-means(9) on ``features`` = per-tile mean RGB at
               5x (baseline_encoders.yottixel_rgb_features), then per cluster spatial k-means with
               max(1, int(n_c * pct / 100.)) centres on (y, x), keeping the nearest not-yet-chosen tile to each centre.
  ttis         TTIS (Nguyen et al., MICCAI EMA4MICCAI 2026; github.com/QuIIL/TTIS @ ceb08d3):
               src/ttis/clustering.py::h_kmeans (k-means on coords into sqrt(K)=16 spatial clusters, then
               k-means on features into <=16 sub-clusters each; n_init=10, seed 2025) and
               src/ttis/sampling.py (farthest-point sampling inside each sub-cluster, max(1, int(n_c * ratio))
               points, started at the point nearest to the sub-cluster centroid = the official ``fps_centroid``
               view). Deviation: cuML ``k-means||`` -> sklearn ``k-means++`` (cuML is GPU-only, not in eaf_env);
               the attention / MUSK-prompt views and their softmax-weighted MIL fusion need a task-trained MIL head
               and are not applicable to a frozen TITAN readout.
  topk_scores  top-k by a per-tile score (EAGLE: CHIEF attention).

``map_lowres_to_highres`` expands selected low-res tiles into the high-res (0.5 MPP) tiles they cover (EAGLE
zoom-in): by default high tiles whose CENTRE lies inside a selected low-res footprint (a 448 um EAGLE tile ->
1-4 tiles of 256 um, the "2x2 zoom"); ``mode="any"`` keeps every overlapping tile.
"""
from __future__ import annotations

import numpy as np

REFERENCES = {
    "ttis": {"repo": "https://github.com/QuIIL/TTIS", "commit": "ceb08d3bd8bc795845358850e314132b6231a921",
             "license": "none declared in repo (all rights reserved) -> re-implemented, not vendored"},
    "cluster_k": {"repo": "https://github.com/KimiaLabMayo/yottixel", "commit": "7ef1239ccab75fefc90c735e3576f0f47c12c10c",
                  "license": "research-only EULA (agreement.pdf), patented -> re-implemented, not vendored"},
}
METHODS = ("random_k", "grid", "cluster_k", "ttis", "topk_scores")


def budget_to_k(budget: int | float, n: int) -> int:
    """int -> min(n, k); float ratio in (0, 1] -> max(1, int(n * r)) (TTIS/Yottixel rounding)."""
    if isinstance(budget, (bool, np.bool_)) or n < 0:
        raise ValueError(f"bad budget {budget!r}")
    if isinstance(budget, (int, np.integer)):
        if budget < 1:
            raise ValueError(f"integer budget must be >= 1, got {budget}")
        return int(min(n, budget))
    r = float(budget)
    if not 0.0 < r <= 1.0:
        raise ValueError(f"ratio budget must be in (0, 1], got {r}")
    return int(min(n, max(1, int(n * r))))


def budget_ratio(budget: int | float, n: int) -> float:
    return min(1.0, float(budget) / max(n, 1)) if isinstance(budget, (int, np.integer)) else float(budget)


def lattice_step(coords: np.ndarray, default: int = 512) -> int:
    """Level-0 lattice step of a tile grid (``default`` for <2 tiles) = the shared TITAN geometry helper."""
    from src.wsi_pipeline.patch_geometry import titan_patch_size_lv0

    return titan_patch_size_lv0(coords, default=default)


def grid_stride_for_ratio(ratio: float) -> int:
    return max(1, int(round(1.0 / np.sqrt(float(ratio)))))


def _grid(coords: np.ndarray, stride: int, step: int) -> np.ndarray:
    g = (np.asarray(coords, dtype=np.int64) - np.asarray(coords, dtype=np.int64).min(0)) // int(step)
    if stride <= 1:
        return np.arange(len(g))
    phase = (g[:, 0] % stride) * stride + (g[:, 1] % stride)
    best = int(np.argmax(np.bincount(phase, minlength=stride * stride)))  # ties -> smallest phase
    return np.flatnonzero(phase == best)


def _kmeans_labels(x: np.ndarray, k: int, seed: int, n_init: int | str) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=int(k), random_state=seed, n_init=n_init).fit(x)
    return km.labels_, km.transform(x)


def _yottixel(coords, features, ratio: float, seed: int, n_feature_clusters: int = 9) -> np.ndarray:
    """Verbatim port of yottixel_kimianet/helper_functions.py::get_mosaic (L149-199) on pre-filtered tissue tiles."""
    if features is None:
        raise ValueError("cluster_k needs Yottixel's per-tile mean-RGB features (baseline_encoders.yottixel_rgb_features)")
    yx = np.asarray(coords, dtype=np.float64)[:, ::-1]  # official wsi_loc = [h, w] (L106, L182)
    n = len(yx)
    pct = round(float(ratio) * 100.0, 9)  # official percentage_selected (int percent)
    k1 = min(n_feature_clusters, n)  # L164
    # L166-170: KMeans(n_clusters, random_state=724), sklearn default n_init
    labels, _ = _kmeans_labels(np.asarray(features, dtype=np.float64), k1, seed, "auto")
    out: list[int] = []
    for i in range(k1):
        members = np.flatnonzero(labels == i)
        if len(members) == 0:
            continue
        n_sel = max(1, int(len(members) * pct / 100.))  # L178
        if n_sel >= len(members):  # every member is chosen (official loop, without fitting k-means on n points)
            out.extend(members.tolist())
            continue
        _, ds = _kmeans_labels(yx[members], n_sel, seed, "auto")  # L180-184
        taken = np.zeros(len(members), dtype=bool)
        for j in range(n_sel):  # L188-197: nearest not-yet-chosen tile to each spatial centre
            for s in np.argsort(ds[:, j]):  # official default (quicksort) tie order
                if not taken[s]:
                    taken[s] = True
                    break
        out.extend(members[taken].tolist())
    return np.asarray(out, dtype=np.int64)


def fps(points, n_points: int, start_idx: int) -> np.ndarray:
    """Farthest point sampling: TTIS src/ttis/sampling.py::fps (single start), same torch ops on CPU so the
    selection is bit-identical to the official code (float32 ties included)."""
    import torch

    pc = torch.as_tensor(np.asarray(points, dtype=np.float32))
    distance = torch.ones(len(pc)) * 1e10
    out = torch.zeros(n_points, dtype=torch.long)
    farthest = torch.tensor(int(start_idx))
    for i in range(n_points):
        out[i] = farthest
        distance = torch.min(distance, torch.sum((pc - pc[farthest]) ** 2, -1))
        farthest = torch.max(distance, -1)[1]
    return out.numpy()


def ttis_clusters(coords, features, *, n_clusters: int = 256, seed: int = 2025, n_init: int = 10) -> list[np.ndarray]:
    """TTIS h_kmeans: list of global index arrays, one per non-empty (spatial, feature) sub-cluster, in official order."""
    k = int(round(np.sqrt(n_clusters)))
    if k * k != n_clusters:
        raise ValueError("n_clusters should be a square number.")
    xy = np.asarray(coords, dtype=np.float32)
    feats = np.asarray(features, dtype=np.float32)
    k_sp = min(k, len(xy))
    sp_labels, _ = _kmeans_labels(xy, k_sp, seed, n_init)
    clusters = []
    for i in range(k_sp):
        idx = np.flatnonzero(sp_labels == i)
        if len(idx) == 0:
            continue
        kf = min(len(idx), k)
        f_labels, _ = _kmeans_labels(feats[idx], kf, seed, n_init) if kf > 1 else (np.zeros(len(idx), int), None)
        for j in range(kf):
            g = idx[f_labels == j]
            if len(g):
                clusters.append(g)
    return clusters


def _nearest_to_centroid(pts: np.ndarray) -> int:
    """TTIS topk_dist(centroid, pts, 1) in torch (official tie-breaking)."""
    import torch

    p = torch.as_tensor(pts)
    return int(torch.topk(torch.sum((p - p.mean(dim=0)[None]) ** 2, dim=-1), 1, largest=False).indices[0])


def ttis_sample(features, clusters: list[np.ndarray], ratio: float) -> np.ndarray:
    """fps_centroid view of TTIS Sampling.run over pre-computed clusters (concatenated in cluster order)."""
    feats = np.asarray(features, dtype=np.float32)
    out = []
    for c in clusters:
        pts = feats[c]
        n_pts = len(c) if ratio >= 1.0 else max(1, int(len(c) * ratio))
        start = _nearest_to_centroid(pts)
        out.append(c[fps(pts, n_pts, start)])
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def topk_scores(scores: np.ndarray, budget: int | float) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.isfinite(s).all():
        raise ValueError("non-finite selection scores")
    return np.argsort(-s, kind="stable")[: budget_to_k(budget, len(s))]


def select_tiles(method: str, coords: np.ndarray, *, features: np.ndarray | None = None, scores: np.ndarray | None = None,
                 budget: int | float, seed: int = 0, patch_size_level0: int = 512, stride: int | None = None,
                 ttis_n_clusters: int = 256) -> np.ndarray:
    coords = np.asarray(coords)
    n = len(coords)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must be [N, 2], got {coords.shape}")
    for name, arr in (("features", features), ("scores", scores)):
        if arr is not None and len(arr) != n:
            raise ValueError(f"{name} has {len(arr)} rows, coords {n}")
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if method == "random_k":
        idx = np.random.default_rng(seed).choice(n, size=budget_to_k(budget, n), replace=False)
    elif method == "grid":
        # grid unit = the slide's own lattice step (robust to callers passing TITAN's 512 on a 1024/2048 lattice)
        idx = _grid(coords, stride if stride is not None else grid_stride_for_ratio(budget_ratio(budget, n)),
                    lattice_step(coords, default=patch_size_level0))
    elif method == "cluster_k":
        idx = _yottixel(coords, features, budget_ratio(budget, n), seed)
    elif method == "ttis":
        if features is None:
            raise ValueError("ttis needs per-tile features")
        idx = ttis_sample(features, ttis_clusters(coords, features, n_clusters=ttis_n_clusters, seed=seed), budget_ratio(budget, n))
    elif method == "topk_scores":
        if scores is None:
            raise ValueError("topk_scores needs scores")
        idx = topk_scores(scores, budget)
    else:
        raise ValueError(f"unknown method {method!r}; known {METHODS}")
    return np.unique(np.asarray(idx, dtype=np.int64))


def map_lowres_to_highres(low_coords: np.ndarray, low_size_l0: int | float, high_coords: np.ndarray,
                          high_size_l0: int | float, mode: str = "center") -> np.ndarray:
    """Sorted indices of high-res tiles covered by the low-res footprints [x, x + low_size_l0)^2 (level 0).

    mode="center": high tile centre inside a footprint; mode="any": any positive-area overlap."""
    lo = np.asarray(low_coords, dtype=np.float64).reshape(-1, 2)
    hi = np.asarray(high_coords, dtype=np.float64).reshape(-1, 2)
    if len(lo) == 0 or len(hi) == 0:
        return np.empty(0, dtype=np.int64)
    keep = np.zeros(len(hi), dtype=bool)
    for s in range(0, len(lo), 256):  # chunked broadcast, O(N_high * k_low)
        b = lo[s:s + 256][None]  # [1, k, 2]
        if mode == "center":
            c = (hi + high_size_l0 / 2.0)[:, None]
            inside = ((c >= b) & (c < b + low_size_l0)).all(-1)
        elif mode == "any":
            h = hi[:, None]
            inside = ((h < b + low_size_l0) & (h + high_size_l0 > b)).all(-1)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        keep |= inside.any(1)
    return np.flatnonzero(keep).astype(np.int64)

