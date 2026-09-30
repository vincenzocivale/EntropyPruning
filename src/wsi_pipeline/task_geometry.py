"""CPU-only, purely descriptive class-conditioned geometry of Full vs EAF slide embeddings on the OFFICIAL test samples.

Nothing here fits a classifier or feeds back into any benchmark. Definitions (all on the raw embeddings, no scaling):

Samples x_i (rows), integer classes y_i in {0..K-1}, (frequency) weights w_i >= 0 (w = 1 for point estimates; case
multiplicities in the bootstrap). N = sum_i w_i, n_c = sum_{i in c} w_i, mu_c = class centroid, mu = overall centroid.

* Intra-class dispersion  D_c = sum_{i in c} w_i ||x_i - mu_c||^2 / n_c   (mean squared distance to the class centroid,
  = tr of the class covariance with 1/n normalisation); RMS radius R_c = sqrt(D_c).
* Within-class scatter trace  tr(S_W) = sum_c n_c D_c / N  (pooled, class-size weighted); rms_within = sqrt(tr S_W).
* Between-class scatter trace  tr(S_B) = sum_c n_c ||mu_c - mu||^2 / N ;  tr(S_T) = tr(S_W) + tr(S_B) (total scatter,
  = mean squared distance to the overall centroid).
* Centroid distance  d_ab = ||mu_a - mu_b||.  Binary: the single d_01. Multiclass: the macro-average over ALL class pairs
  (centroid_dist_macro; for K=2 it equals d_01) and the minimum pairwise distance (centroid_dist_min).
* Normalised separation (scale free, PRIMARY):  J = tr(S_B) / tr(S_W)  (trace ratio; for K=2 and equal-size classes
  J = ||mu_1-mu_0||^2 / (4 tr S_W) up to the class-size weights; it generalises to K classes unchanged).
  Pairwise d'_ab = ||mu_a - mu_b|| / sqrt((D_a + D_b) / 2); dprime_pair_macro = mean over all class pairs (K=2: the single d').
* Direction-based d' (no isotropy assumption, no classifier): for each fold and class pair (a, b) the direction
  u = mu_b^train - mu_a^train is estimated from the OFFICIAL TRAIN part of that fold ONLY (train centroids); the test
  samples of classes a and b are projected on u and d'_dir = (m_b - m_a) / sqrt((s_a^2 + s_b^2)/2) with sample variances
  (ddof = 1, frequency weights in the bootstrap). A fold value is the mean over its class pairs (K=2: one pair); the
  reported value is the mean over folds (folds/pairs with < 2 test samples of a class are skipped). Test labels are
  used only to split the projected TEST samples into their classes, never to choose the direction.
* Scale: mean_sq_norm = sum w ||x||^2 / N (uncentred) and tr(S_T); relative change (EAF - Full)/Full is reported too.

All quantities are translation invariant except mean_sq_norm; J and d' are invariant to global scaling; every quantity is
invariant to orthogonal rotations of the embedding space.
"""
from __future__ import annotations

import csv
import hashlib
import warnings
import zlib
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Mapping, Sequence

import numpy as np

SCALARS = ("tr_SW", "rms_within", "tr_SB", "tr_ST", "fisher_J", "centroid_dist_macro", "centroid_dist_min",
           "dprime_pair_macro", "mean_sq_norm")
DIRECTION = "dprime_direction"
HEADLINE_QUANTITIES = ("tr_SW", "centroid_dist_macro", "fisher_J", "dprime_pair_macro", DIRECTION)
CROSSREF_QUANTITIES = ("fisher_J", DIRECTION)


class SamplesMismatchError(ValueError):
    pass


def _nanmean(a: np.ndarray, axis=0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


# ------------------------------------------------------------------------------------------- core formulas


def weighted_geometry(X: np.ndarray, y: np.ndarray, K: int, W: np.ndarray | None = None, require: np.ndarray | None = None) -> dict:
    """Class-conditioned geometry of (X, y) for each row of the weight matrix W (B, n) (default one row of ones).

    Returns arrays of shape (B,) (per-class arrays (B, K)): disp_class, rms_class, the SCALARS, and ``lost`` (bool:
    a required class has zero weight, or fewer than two required classes -> class-conditioned quantities are NaN).
    ``require``: bool (K,) classes that must be present (default: the classes present in y)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    n, d = X.shape
    W = np.ones((1, n)) if W is None else np.atleast_2d(np.asarray(W, dtype=np.float64))
    B = W.shape[0]
    if require is None:
        require = np.bincount(y, minlength=K) > 0
    req = np.flatnonzero(require)
    tot = W.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        msn = np.where(tot > 0, (W @ (X * X).sum(1)) / tot, np.nan)
    nc = np.stack([W @ (y == c).astype(float) for c in range(K)], axis=1)
    lost = (nc[:, req] <= 0).any(1) | (len(req) < 2)
    Xc = X - X.mean(0)                     # translation invariance; removes the mean-dominated cancellation
    sqn = (Xc * Xc).sum(1)
    M = np.full((B, K, d), np.nan)
    D = np.full((B, K), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for c in req:
            Wc = W * (y == c)[None, :]
            ncc = nc[:, c]
            mu = (Wc @ Xc) / ncc[:, None]
            M[:, c] = mu
            D[:, c] = np.maximum((Wc @ sqn) / ncc - (mu * mu).sum(1), 0.0)
        ncr = nc[:, req]
        Nreq = ncr.sum(1)
        mu_all = np.einsum("bk,bkd->bd", ncr, M[:, req]) / Nreq[:, None]
        trSW = (ncr * D[:, req]).sum(1) / Nreq
        trSB = (ncr * ((M[:, req] - mu_all[:, None, :]) ** 2).sum(2)).sum(1) / Nreq
        dists, dps = [], []
        for a, b in combinations(req, 2):
            dab = np.sqrt(((M[:, a] - M[:, b]) ** 2).sum(1))
            dists.append(dab)
            den = np.sqrt((D[:, a] + D[:, b]) / 2.0)
            dps.append(np.where(den > 0, dab / den, np.nan))
        dists = np.stack(dists, 1) if dists else np.full((B, 1), np.nan)
        dps = np.stack(dps, 1) if dps else np.full((B, 1), np.nan)
        J = np.where(trSW > 0, trSB / trSW, np.nan)
    out = {"disp_class": D, "rms_class": np.sqrt(D), "tr_SW": trSW, "rms_within": np.sqrt(trSW), "tr_SB": trSB,
           "tr_ST": trSW + trSB, "fisher_J": J, "centroid_dist_macro": dists.mean(1), "centroid_dist_min": dists.min(1),
           "dprime_pair_macro": dps.mean(1), "mean_sq_norm": msn}
    for k in ("disp_class", "rms_class") + tuple(s for s in SCALARS if s != "mean_sq_norm"):
        v = out[k]
        out[k] = np.where(lost[:, None] if v.ndim == 2 else lost, np.nan, v)
    out["lost"] = lost
    return out


def fisher_ratio(X: np.ndarray, y: np.ndarray, K: int | None = None) -> float:
    K = int(np.max(y)) + 1 if K is None else K
    return float(weighted_geometry(X, y, K)["fisher_J"][0])


# ---------------------------------------------------------------------------------- train-only direction


@dataclass
class DirectionEntry:
    fold: str
    pair: tuple
    cols: np.ndarray        # sample indices (into the global sample table) of the test samples of the pair
    is_b: np.ndarray        # bool per entry: sample is of class b
    proj: np.ndarray        # projection on the unit train centroid-difference direction
    direction: np.ndarray


def train_direction(Xtr: np.ndarray, ytr: np.ndarray, a: int, b: int) -> np.ndarray | None:
    """Unit vector mu_b - mu_a from TRAIN samples only (None if a class is absent from train or the centroids coincide)."""
    ma, mb = ytr == a, ytr == b
    if not ma.any() or not mb.any():
        return None
    u = np.asarray(Xtr[mb], dtype=np.float64).mean(0) - np.asarray(Xtr[ma], dtype=np.float64).mean(0)
    nu = float(np.linalg.norm(u))
    return u / nu if nu > 0 else None


def fold_direction_entries(fold: str, X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, K: int) -> list[DirectionEntry]:
    """Directions come from X[tr], y[tr] only. y[te] is used only to assign the projected test samples to a class."""
    ents = []
    for a, b in combinations(range(K), 2):
        u = train_direction(X[tr], y[tr], a, b)
        if u is None:
            continue
        sel = te[(y[te] == a) | (y[te] == b)]
        if len(sel) == 0:
            continue
        ents.append(DirectionEntry(fold, (a, b), sel, y[sel] == b, np.asarray(X[sel], dtype=np.float64) @ u, u))
    return ents


def weighted_pair_dprime(ent: DirectionEntry, W: np.ndarray) -> np.ndarray:
    """Standardised mean difference (m_b - m_a)/sqrt((s_a^2+s_b^2)/2) of the projections, per weight row (NaN if a class
    has weight <= 1 or both variances are 0). ``W`` is (B, n_global)."""
    Ws = W[:, ent.cols]
    out = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for is_b in (False, True):
            m = ent.is_b == is_b
            w, p = Ws[:, m], ent.proj[m]
            nw = w.sum(1)
            mean = (w @ p) / nw
            var = np.maximum((w @ (p * p)) / nw - mean ** 2, 0.0) * nw / (nw - 1.0)
            var = np.where(nw > 1, var, np.nan)
            out.append((mean, var))
        (ma, va), (mb, vb) = out
        den = np.sqrt((va + vb) / 2.0)
        return np.where(den > 0, (mb - ma) / den, np.nan)          # 0/0 or x/0 (e.g. one duplicated sample per class) is undefined, never inf


def direction_dprime_by_fold(entries_by_fold: Mapping[str, Sequence[DirectionEntry]], W: np.ndarray) -> np.ndarray:
    """(B, n_folds) fold values: mean over the fold's pairs (NaN pairs skipped)."""
    cols = []
    for fname, ents in entries_by_fold.items():
        if ents:
            cols.append(_nanmean(np.stack([weighted_pair_dprime(e, W) for e in ents], 1), axis=1))
        else:
            cols.append(np.full(W.shape[0], np.nan))
    return np.stack(cols, 1) if cols else np.full((W.shape[0], 1), np.nan)


# ------------------------------------------------------------------------------------ task-level analysis


@dataclass
class FoldSpec:
    name: str
    tr: np.ndarray
    te: np.ndarray


def flatten(g: Mapping, class_labels: Sequence[str]) -> dict[str, np.ndarray]:
    out = {q: np.asarray(g[q]) for q in SCALARS}
    for k, lab in enumerate(class_labels):
        out[f"disp_class_{lab}"] = g["disp_class"][:, k]
        out[f"rms_class_{lab}"] = g["rms_class"][:, k]
    return out


def scope_quantities(X: np.ndarray, y: np.ndarray, K: int, class_labels: Sequence[str], pooled_idx: np.ndarray,
                     folds: Sequence[FoldSpec], dir_entries: Mapping[str, Sequence[DirectionEntry]], W: np.ndarray,
                     scopes: Sequence[str] = ("pooled", "fold_mean")) -> dict[tuple, np.ndarray]:
    """(scope, quantity) -> (B,) for weights W (B, n_global). 'pooled': geometry of the pooled test samples;
    'fold_mean': mean over folds of the per-fold test-set geometry (+ the train-direction d')."""
    res: dict[tuple, np.ndarray] = {}
    B = W.shape[0]
    if "pooled" in scopes:
        g = weighted_geometry(X[pooled_idx], y[pooled_idx], K, W[:, pooled_idx])
        for q, v in flatten(g, class_labels).items():
            res[("pooled", q)] = v
        res[("pooled", "_lost")] = g["lost"].astype(float)
    if "fold_mean" in scopes:
        per = []
        for f in folds:
            g = weighted_geometry(X[f.te], y[f.te], K, W[:, f.te])
            per.append(flatten(g, class_labels))
        for q in per[0]:
            res[("fold_mean", q)] = _nanmean(np.stack([p[q] for p in per], 1), axis=1)
        dd = direction_dprime_by_fold(dir_entries, W)
        res[("fold_mean", DIRECTION)] = _nanmean(dd, axis=1)
        res[("fold_mean", "_n_folds_valid")] = np.isfinite(dd).sum(1).astype(float)
    return res


def fold_rows(X: np.ndarray, y: np.ndarray, K: int, class_labels: Sequence[str], folds: Sequence[FoldSpec],
              dir_entries: Mapping[str, Sequence[DirectionEntry]]) -> list[dict]:
    """Per-fold point values (unit weights) on the fold's test set, plus the direction d' and, for binary tasks, the mean
    test projection of each class on the train direction."""
    rows = []
    n = X.shape[0]
    ones = np.ones((1, n))
    for f in folds:
        g = flatten(weighted_geometry(X[f.te], y[f.te], K, np.ones((1, len(f.te)))), class_labels)
        vals = {q: float(v[0]) for q, v in g.items()}
        ents = dir_entries.get(f.name, [])
        pairs = [float(weighted_pair_dprime(e, ones)[0]) for e in ents]
        vals[DIRECTION] = float(_nanmean(np.array(pairs))) if pairs else float("nan")
        if K == 2 and ents:
            e = ents[0]
            for is_b, lab in ((False, class_labels[0]), (True, class_labels[1])):
                m = e.is_b == is_b
                vals[f"dir_proj_mean_class_{lab}"] = float(e.proj[m].mean()) if m.any() else float("nan")
        rows.append({"fold": f.name, "n_train": int(len(f.tr)), "n_test": int(len(f.te)),
                     "class_counts": {class_labels[c]: int((y[f.te] == c).sum()) for c in range(K)}, "values": vals})
    return rows


@dataclass
class QuantityBoot:
    delta_reps: np.ndarray
    rel_reps: np.ndarray
    n_valid: int
    n_invalid: int
    invalid_reasons: dict = field(default_factory=dict)


def percentile_ci(d: np.ndarray) -> tuple[float, float]:
    if len(d) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def case_bootstrap_weights(clusters: Sequence[str], n_bootstrap: int, seed: int, task_id: str, chunk: int = 500):
    """Yield (W_case_counts (B, n_cases), case_position_of_each_sample, digest) chunks: ONE case draw per replicate, seeded
    exactly like the panel evaluator (SeedSequence([seed, crc32(task_id)]), chunks of 500, draw_patient_weights)."""
    from src.wsi_pipeline.repeated_cv_bootstrap import draw_patient_weights
    uniq, pidx = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(task_id.encode())]))
    for lo in range(0, n_bootstrap, chunk):
        yield draw_patient_weights(len(uniq), min(chunk, n_bootstrap - lo), rng), pidx


def paired_case_bootstrap(Xa: np.ndarray, Xb: np.ndarray, y: np.ndarray, K: int, class_labels: Sequence[str],
                          pooled_idx: np.ndarray, folds: Sequence[FoldSpec], sample_cases: Sequence[str],
                          dir_a: Mapping, dir_b: Mapping, *, n_bootstrap: int, seed: int, task_id: str,
                          scopes: Sequence[str] = ("pooled", "fold_mean"), chunk: int = 500) -> tuple[dict, str]:
    """Case-clustered bootstrap with ONE shared draw for Full (a) and EAF (b). Samples of a drawn case (all its slides)
    receive the case multiplicity as weight. Returns {(scope, quantity): QuantityBoot}, draw digest. A replicate is
    invalid for a quantity if it is non-finite for either representation (a lost class makes every class-conditioned
    quantity NaN; reasons are counted)."""
    n = Xa.shape[0]
    pooled_cases = np.asarray(sample_cases)[pooled_idx]
    digest = hashlib.sha256()
    dl: dict[tuple, list] = {}
    rl: dict[tuple, list] = {}
    reasons: dict[tuple, dict] = {}
    for counts, pidx in case_bootstrap_weights(pooled_cases, n_bootstrap, seed, task_id, chunk):
        digest.update(counts.tobytes())
        W = np.zeros((counts.shape[0], n))
        W[:, pooled_idx] = counts[:, pidx]
        qa = scope_quantities(Xa, y, K, class_labels, pooled_idx, folds, dir_a, W, scopes)
        qb = scope_quantities(Xb, y, K, class_labels, pooled_idx, folds, dir_b, W, scopes)
        for key, va in qa.items():
            if key[1].startswith("_"):
                continue
            vb = qb[key]
            with np.errstate(invalid="ignore", divide="ignore"):
                d = vb - va
                r = d / va
            dl.setdefault(key, []).append(d)
            rl.setdefault(key, []).append(r)
            bad = ~np.isfinite(d)
            if bad.any():
                if key[0] == "pooled":
                    lost = qa[("pooled", "_lost")] > 0
                    split = {"lost_class": bad & lost, "non_finite": bad & ~lost}
                else:
                    nof = (qa[("fold_mean", "_n_folds_valid")] == 0) if key[1] == DIRECTION else np.zeros_like(bad)
                    split = {"no_valid_fold": bad & nof, "non_finite": bad & ~nof}
                rs = reasons.setdefault(key, {})
                for name, m in split.items():
                    if m.any():
                        rs[name] = rs.get(name, 0) + int(m.sum())
    out = {}
    for key, parts in dl.items():
        alld = np.concatenate(parts)
        allr = np.concatenate(rl[key])
        ok = np.isfinite(alld)
        out[key] = QuantityBoot(alld[ok], allr[ok & np.isfinite(allr)], int(ok.sum()), int((~ok).sum()), reasons.get(key, {}))
    return out, digest.hexdigest()


# ------------------------------------------------------------------------------------ samples-match-panel


def verify_samples_match_panel(task_id: str, sample_ids: Sequence[str], case_ids: Sequence[str], labels: Sequence[str],
                               folds: Sequence[FoldSpec], predictions: Sequence[Mapping], split_audit: Sequence[Mapping],
                               dataset: str, task: str, reps: Sequence[str]) -> None:
    """Assert that, for every representation and fold, the test (sample_id, case_id, label) triples used here equal those of
    the source run's predictions.csv, and that n_train / n_test equal the source split_audit.csv. Raises
    SamplesMismatchError otherwise."""
    pred = {}
    for r in predictions:
        if r["dataset"] == dataset and r["task"] == task:
            pred.setdefault((r["representation"], r["fold"]), set()).add((r["sample_id"], r["case_id"], str(r["y_true"])))
    audit = {r["fold"]: r for r in split_audit if r["dataset"] == dataset and r["task"] == task}
    mine_folds = {}
    for f in folds:
        mine_folds[f.name] = {(sample_ids[i], case_ids[i], str(labels[i])) for i in f.te}
        if len(mine_folds[f.name]) != len(f.te):
            raise SamplesMismatchError(f"{task_id} {f.name}: duplicate sample ids among test samples")
    for rep in reps:
        got_folds = {fold for (r, fold) in pred if r == rep}
        if got_folds != set(mine_folds):
            raise SamplesMismatchError(f"{task_id} {rep}: folds differ (only here: {sorted(set(mine_folds) - got_folds)[:3]}, "
                                       f"only source: {sorted(got_folds - set(mine_folds))[:3]})")
        for fname, mine in mine_folds.items():
            theirs = pred[(rep, fname)]
            if mine != theirs:
                raise SamplesMismatchError(
                    f"{task_id} {rep} {fname}: test samples differ from the source run predictions "
                    f"(only here {sorted(mine - theirs)[:3]}, only source {sorted(theirs - mine)[:3]})")
    for f in folds:
        a = audit.get(f.name)
        if a is None:
            raise SamplesMismatchError(f"{task_id} {f.name}: no split_audit row in the source run")
        if int(a["n_test"]) != len(f.te) or int(a["n_train"]) != len(f.tr):
            raise SamplesMismatchError(f"{task_id} {f.name}: n_train/n_test {len(f.tr)}/{len(f.te)} != source "
                                       f"{a['n_train']}/{a['n_test']}")


def read_csv_rows(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))
