"""CPU-only geometry of paired Full <-> EAF slide embeddings (numpy/scipy only; never imports torch).

Formulas
--------
* paired cosine: cos(a_i, b_i). Mean-centred cosine: same after subtracting each representation's OWN mean
  over the analysed slide set.
* linear CKA (feature-space form, columns centred): with Xc, Yc the column-centred matrices,
  ``CKA = ||Xc^T Yc||_F^2 / (||Xc^T Xc||_F * ||Yc^T Yc||_F)``  (identical to the Gram-matrix form
  HSIC(K,L)/sqrt(HSIC(K,K) HSIC(L,L)) with K = Xc Xc^T). Invariant to orthogonal transforms and isotropic scaling
  of either matrix. ``linear_cka(..., w=counts)`` is the exact CKA of the matrix in which slide i is repeated w_i times.
* distance correlation of pairs: Pearson / Spearman over the upper-triangle pair distances Full vs EAF
  (all pairs if N <= ``ALL_PAIRS_MAX_N`` else a deterministic sample).
* relative distortion: ``|d_E - s d_F| / (s d_F)`` with s = median(d_E / d_F) (scale-normalised) and
  ``|d_E - d_F| / d_F`` (unnormalised); per slide = mean over that slide's distances to all others.
* kNN retention: neighbour sets exclude self, ties broken by lower index (stable argsort);
  Jaccard = |NF & NE| / |NF | NE|, overlap = |NF & NE| / k. Chance: two independent uniform k-subsets of the other
  N-1 slides: E[overlap] = k/(N-1); E[Jaccard] = sum_m Hypergeom(m; N-1, k, k) * m / (2k - m).
* case-level bootstrap: cases are resampled with replacement together with all their slides (weights = number of
  times each slide is drawn). Weighted statistics equal the statistic of the duplicated sample; for pair statistics
  pairs of distinct slides (i, j) carry weight w_i * w_j (duplicate-with-itself zero-distance pairs are excluded).
"""
from __future__ import annotations

import csv
import hashlib
import os
from math import comb
from pathlib import Path

import numpy as np

ALL_PAIRS_MAX_N = 1500
PAIR_SAMPLE_SIZE = 1_000_000
DATASETS = {"bracs_v1": "bracs", "mut_het_rcc_v1": "mut-het-rcc", "ucla_lung_v1": "ucla_lung"}
SPLITS_REL = "datasets/downstream/wsi_level/pathobench_v1/splits"
KS = (5, 10, 20)


# ---------------------------------------------------------------- splits / cases
def read_panel_splits(root, split_dir_name: str) -> dict:
    """Union over tasks of official ``<task>/k=all.tsv``: returns {slide_id: case_id}. Read-only."""
    base = Path(root) / SPLITS_REL / split_dir_name
    out = {}
    for f in sorted(base.glob("*/k=all.tsv")):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if out.setdefault(r["slide_id"], r["case_id"]) != r["case_id"]:
                    raise ValueError(f"inconsistent case for slide {r['slide_id']} in {f}")
    return out


# ---------------------------------------------------------------- basic metrics
def _unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1.0, n)


def paired_cosine(a, b, centre: bool = False):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if centre:
        a, b = a - a.mean(0), b - b.mean(0)
    return np.einsum("ij,ij->i", _unit(a), _unit(b))


def linear_cka(x, y, w=None) -> float:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if w is None:
        xc, yc = x - x.mean(0), y - y.mean(0)
    else:
        w = np.asarray(w, np.float64)
        keep = w > 0
        x, y, w = x[keep], y[keep], w[keep]
        sw = w.sum()
        xc = np.sqrt(w)[:, None] * (x - (w[:, None] * x).sum(0) / sw)
        yc = np.sqrt(w)[:, None] * (y - (w[:, None] * y).sum(0) / sw)
    num = np.linalg.norm(xc.T @ yc, "fro") ** 2
    den = np.linalg.norm(xc.T @ xc, "fro") * np.linalg.norm(yc.T @ yc, "fro")
    return float(num / den) if den > 0 else float("nan")


def pairwise_distances(x, metric: str = "euclidean"):
    x = np.asarray(x, np.float64)
    if metric == "cosine":
        u = _unit(x)
        d = 1.0 - u @ u.T
        np.clip(d, 0.0, 2.0, out=d)
    elif metric == "euclidean":
        sq = (x * x).sum(1)
        d2 = sq[:, None] + sq[None, :] - 2.0 * x @ x.T
        np.maximum(d2, 0.0, out=d2)
        d = np.sqrt(d2)
    else:
        raise ValueError(metric)
    d = (d + d.T) / 2.0
    np.fill_diagonal(d, 0.0)
    return d


def sample_pairs(n: int, m: int, seed: int):
    """Deterministic sample of <= m unique pairs i<j (fixed seed)."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=m)
    j = rng.integers(0, n, size=m)
    ok = i != j
    lo, hi = np.minimum(i, j)[ok], np.maximum(i, j)[ok]
    key = np.unique(lo.astype(np.int64) * n + hi)
    return key // n, key % n


def pair_vectors(dF, dE, seed: int, all_pairs_max_n: int = ALL_PAIRS_MAX_N, sample_size: int = PAIR_SAMPLE_SIZE):
    n = dF.shape[0]
    if n <= all_pairs_max_n:
        i, j = np.triu_indices(n, 1)
        mode = "all_pairs"
    else:
        i, j = sample_pairs(n, sample_size, seed)
        mode = f"sample_{len(i)}_seed{seed}"
    return dF[i, j], dE[i, j], mode


def distance_correlations(dF, dE, seed=0, **kw) -> dict:
    from scipy.stats import pearsonr, spearmanr
    f, e, mode = pair_vectors(dF, dE, seed, **kw)
    return dict(pearson=float(pearsonr(f, e)[0]), spearman=float(spearmanr(f, e)[0]), pair_mode=mode, n_pairs=int(len(f)))


def median_ratio_scale(dF, dE) -> float:
    i, j = np.triu_indices(dF.shape[0], 1)
    f, e = dF[i, j], dE[i, j]
    m = f > 0
    return float(np.median(e[m] / f[m]))


def relative_distortion_matrix(dF, dE, s: float):
    """|dE - s dF| / (s dF) with 0 where dF == 0 (returned with the validity mask)."""
    mask = dF > 0
    r = np.zeros_like(dF)
    r[mask] = np.abs(dE[mask] - s * dF[mask]) / (s * dF[mask])
    return r, mask


def distortion_summary(dF, dE) -> dict:
    s = median_ratio_scale(dF, dE)
    i, j = np.triu_indices(dF.shape[0], 1)
    out = dict(scale_s=s)
    for tag, sc in (("norm", s), ("raw", 1.0)):
        r, mask = relative_distortion_matrix(dF, dE, sc)
        v = r[i, j][mask[i, j]]
        out[f"rel_distortion_{tag}_mean"] = float(v.mean())
        out[f"rel_distortion_{tag}_median"] = float(np.median(v))
        out[f"_per_slide_{tag}"] = r.sum(1) / np.maximum(mask.sum(1), 1)
    return out


# ---------------------------------------------------------------- kNN
def knn_indices(x, k: int, metric: str = "euclidean"):
    d = pairwise_distances(x, metric)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def knn_retention(nf, ne):
    """per-row (jaccard, overlap) of two (N,k) neighbour index arrays."""
    k = nf.shape[1]
    inter = np.array([len(set(a) & set(b)) for a, b in zip(nf.tolist(), ne.tolist())], np.float64)
    return inter / (2 * k - inter), inter / k


def chance_knn(n: int, k: int) -> dict:
    """Expected overlap / Jaccard of two independent uniform k-subsets of the other n-1 slides."""
    pool = n - 1
    if k > pool:
        return dict(overlap=float("nan"), jaccard=float("nan"))
    tot = comb(pool, k)
    ej = 0.0
    for m in range(0, k + 1):
        if k - m > pool - k:
            continue
        p = comb(k, m) * comb(pool - k, k - m) / tot
        ej += p * m / (2 * k - m)
    return dict(overlap=k / pool, jaccard=ej)


# ---------------------------------------------------------------- bootstrap over cases
def case_bootstrap_weights(case_ids, n_rep: int, seed: int):
    """(n_rep, N) integer draw counts per slide; every slide of a resampled case is drawn together."""
    case_ids = np.asarray(case_ids)
    uniq, inv = np.unique(case_ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_rep, len(uniq)))
    counts = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws])
    return counts[:, inv].astype(np.float64)


def ci_of_weighted_mean(values, W, alpha=0.05):
    values = np.asarray(values, np.float64)
    reps = (W @ values) / W.sum(1)
    return float(np.percentile(reps, 100 * alpha / 2)), float(np.percentile(reps, 100 * (1 - alpha / 2)))


def bootstrap_pair_stats(dF, dE, s, W):
    """Weighted Pearson of Euclidean-type pair distances and weighted mean rel. distortion (fixed scale s)."""
    n = dF.shape[0]
    R, mask = relative_distortion_matrix(dF, dE, s)
    mats = dict(f=dF, e=dE, ff=dF * dF, ee=dE * dE, fe=dF * dE, r=R, m=mask.astype(np.float64))
    mom = {k: np.einsum("rn,rn->r", W @ v, W) for k, v in mats.items()}
    sw = W.sum(1) ** 2 - (W * W).sum(1)          # sum_{i != j} w_i w_j
    mf, me = mom["f"] / sw, mom["e"] / sw
    cov = mom["fe"] / sw - mf * me
    vf, ve = mom["ff"] / sw - mf ** 2, mom["ee"] / sw - me ** 2
    pearson = cov / np.sqrt(np.maximum(vf * ve, 1e-300))
    return pearson, mom["r"] / np.maximum(mom["m"], 1)


def pctl_ci(v, alpha=0.05):
    v = np.asarray(v)
    return float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))


def summarize(v) -> dict:
    v = np.asarray(v, np.float64)
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return dict(mean=float(v.mean()), median=float(q[2]), q05=float(q[0]), q25=float(q[1]), q75=float(q[3]), q95=float(q[4]), n=int(len(v)))


# ---------------------------------------------------------------- misc io
def fingerprint_dirs(dirs) -> str:
    """sha256 of the sorted listing (relative path, size, mtime_ns) of every file under the directories."""
    h = hashlib.sha256()
    for d in map(Path, dirs):
        rows = []
        for dp, _dn, fn in os.walk(d):
            for f in fn:
                p = Path(dp) / f
                st = p.stat()
                rows.append(f"{p.relative_to(d)}\t{st.st_size}\t{st.st_mtime_ns}")
        h.update(str(d).encode())
        for r in sorted(rows):
            h.update(r.encode() + b"\n")
    return h.hexdigest()


def write_csv_exclusive(path, rows, fieldnames=None):
    rows = list(rows)
    fieldnames = fieldnames or list(rows[0].keys())
    with open(path, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
