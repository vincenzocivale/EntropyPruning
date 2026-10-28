"""Frozen-embedding evaluation suite for THUNDER tile benchmarks (downstream heads only).

* ``linear_probe``   -- the exact protocol of ``scripts/evaluation/evaluate_tile_thunder.py``
                        (StandardScaler + class-balanced LogisticRegression, C chosen on val
                        balanced accuracy, refit on train+val), additionally returning the test
                        probabilities so that paired bootstrap CIs and calibration can be computed.
* ``knn_classification`` -- THUNDER ``knn`` task semantics (L2-normalised dot product,
                        majority vote over the top-k train neighbours, ties -> smallest label,
                        k chosen on val macro-F1 from ``K_VALS``), vectorised in torch.
* ``simple_shot``    -- THUNDER ``simple_shot`` semantics (SimpleShot: support-mean centring,
                        class prototypes, 1-NN on normalised vectors; majority vote over the
                        1000 official ``train_few_shot`` episodes per shot count).
* ``expected_calibration_error`` -- THUNDER's ECE (M=5 equal-width confidence bins).
* ``paired_bootstrap`` -- paired test-set bootstrap of Delta balanced accuracy / Delta AUROC.
* ``cosine_fidelity`` / ``linear_cka`` -- embedding fidelity vs the Full embeddings.

Nothing here touches EAF training; labels are used only by these evaluation heads.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

K_VALS = (1, 3, 5, 10, 20, 30, 40, 50)  # THUNDER config/task/knn.yaml
DEFAULT_C_GRID = (0.01, 0.1, 1.0, 10.0)  # evaluate_tile_thunder.py default


# --------------------------------------------------------------------------------------
# Classification metrics
# --------------------------------------------------------------------------------------


def classification_metrics(y_true: np.ndarray, pred: np.ndarray, proba: np.ndarray | None = None) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
    }
    if proba is not None:
        classes = np.unique(y_true)
        if len(classes) == 2:
            out["auroc"] = float(roc_auc_score(y_true, proba[:, 1]))
        elif len(classes) > 2:
            try:
                out["auroc_ovr_macro"] = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
            except ValueError:
                pass
    return out


# --------------------------------------------------------------------------------------
# Linear probe (identical protocol to evaluate_tile_thunder.fit_and_score)
# --------------------------------------------------------------------------------------


def _choose_c(X_train, y_train, X_val, y_val, c_grid) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_train)
    train = scaler.transform(X_train)
    val = scaler.transform(X_val)
    best = None
    for c in c_grid:
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
        clf.fit(train, y_train)
        score = balanced_accuracy_score(y_val, clf.predict(val))
        candidate = (float(score), -float(c), float(c))
        if best is None or candidate > best:
            best = candidate
    return best[2]


def linear_probe(X_train, y_train, X_val, y_val, X_test, y_test, c_grid: Iterable[float] = DEFAULT_C_GRID):
    """Returns (metrics, test_proba [n_test, n_fit_classes], fitted class labels)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    c = _choose_c(X_train, y_train, X_val, y_val, list(c_grid))
    X_fit = np.concatenate([X_train, X_val])
    y_fit = np.concatenate([y_train, y_val])
    scaler = StandardScaler().fit(X_fit)
    clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
    clf.fit(scaler.transform(X_fit), y_fit)
    X_test_s = scaler.transform(X_test)
    pred = clf.predict(X_test_s)
    proba = clf.predict_proba(X_test_s)
    metrics = {"C": c, **classification_metrics(y_test, pred, proba)}
    return metrics, proba, clf.classes_


# --------------------------------------------------------------------------------------
# kNN (THUNDER semantics)
# --------------------------------------------------------------------------------------


def _l2n(x):
    import torch

    return torch.nn.functional.normalize(torch.as_tensor(x, dtype=torch.float32), dim=-1)


def knn_predict(keys, key_labels, queries, k_vals: Iterable[int], *, n_classes: int, chunk: int = 4096,
                device: str = "cpu") -> dict[int, np.ndarray]:
    import torch

    k_vals = sorted(set(int(k) for k in k_vals))
    keys_t = _l2n(keys).to(device)
    labels_t = torch.as_tensor(np.asarray(key_labels), dtype=torch.long, device=device)
    kmax = min(max(k_vals), keys_t.shape[0])
    preds: dict[int, list[np.ndarray]] = {k: [] for k in k_vals}
    queries_t = _l2n(queries)
    for start in range(0, queries_t.shape[0], chunk):
        q = queries_t[start : start + chunk].to(device)
        sims = q @ keys_t.T
        idx = sims.topk(kmax, dim=-1).indices
        neigh = labels_t[idx]  # [q, kmax]
        onehot = torch.nn.functional.one_hot(neigh, n_classes).cumsum(dim=1)  # votes for the first j neighbours
        for k in k_vals:
            votes = onehot[:, min(k, kmax) - 1]
            preds[k].append(votes.argmax(dim=-1).cpu().numpy())  # first max -> smallest label (np.bincount)
    return {k: np.concatenate(v) for k, v in preds.items()}


def knn_classification(X_train, y_train, X_val, y_val, X_test, y_test, *, n_classes: int,
                       k_vals: Iterable[int] = K_VALS, device: str = "cpu") -> dict[str, Any]:
    val_preds = knn_predict(X_train, y_train, X_val, k_vals, n_classes=n_classes, device=device)
    val_f1 = {k: classification_metrics(y_val, p)["macro_f1"] for k, p in val_preds.items()}
    best_k = max(val_f1, key=lambda k: (val_f1[k], -k))  # strict '>' in THUNDER -> first (smallest) k on ties
    test_pred = knn_predict(X_train, y_train, X_test, [best_k], n_classes=n_classes, device=device)[best_k]
    return {"best_k": int(best_k), "val_macro_f1_at_best_k": float(val_f1[best_k]),
            **classification_metrics(y_test, test_pred)}


# --------------------------------------------------------------------------------------
# SimpleShot few-shot (THUNDER semantics)
# --------------------------------------------------------------------------------------


def simple_shot(train_embs, test_embs, test_labels, few_shot: dict, *, n_classes: int,
                device: str = "cpu") -> dict[str, dict[str, float]]:
    """``few_shot`` = data['train_few_shot'] from the THUNDER split json: {nb_shot: {images, labels}}."""
    import torch

    train_t = torch.as_tensor(np.asarray(train_embs), dtype=torch.float32, device=device)
    test_t = torch.as_tensor(np.asarray(test_embs), dtype=torch.float32, device=device)
    results: dict[str, dict[str, float]] = {}
    for nb_shot in sorted(few_shot, key=lambda s: int(s)):
        episodes = few_shot[nb_shot]
        images, labels = episodes["images"], episodes["labels"]
        votes = torch.zeros(test_t.shape[0], n_classes, dtype=torch.int32, device=device)
        for ep_images, ep_labels in zip(images, labels):
            support = train_t[torch.as_tensor(np.asarray(ep_images), dtype=torch.long, device=device)]
            mean = support.mean(dim=0)
            support = support - mean
            ep_labels = np.asarray(ep_labels).astype(int)
            classes = list(dict.fromkeys(ep_labels.tolist()))  # first-appearance order, as THUNDER's label2embs
            protos = torch.stack([support[torch.as_tensor(ep_labels == c, device=device)].mean(dim=0) for c in classes])
            protos = torch.nn.functional.normalize(protos, dim=-1)
            queries = torch.nn.functional.normalize(test_t - mean, dim=-1)
            nearest = (queries @ protos.T).argmax(dim=-1)
            pred = torch.as_tensor(classes, device=device)[nearest]
            votes[torch.arange(votes.shape[0], device=device), pred] += 1
        final = votes.argmax(dim=-1).cpu().numpy()  # bincount().argmax(): ties -> smallest label
        results[str(nb_shot)] = {"n_episodes": len(images), **classification_metrics(np.asarray(test_labels), final)}
    return results


# --------------------------------------------------------------------------------------
# Calibration (THUNDER ECE definition)
# --------------------------------------------------------------------------------------


def expected_calibration_error(proba: np.ndarray, y_true: np.ndarray, class_labels: np.ndarray | None = None,
                               bins: int = 5) -> float:
    """ECE with ``bins`` equal-width confidence bins (THUNDER utils/calibration_metrics, M=5)."""
    proba = np.asarray(proba, dtype=np.float64)
    labels = np.asarray(class_labels) if class_labels is not None else np.arange(proba.shape[1])
    confidence = proba.max(axis=1)
    pred = labels[proba.argmax(axis=1)]
    correct = (pred == np.asarray(y_true)).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        weight = in_bin.mean()
        if weight > 0:
            ece += abs(confidence[in_bin].mean() - correct[in_bin].mean()) * weight
    return float(ece)


def negative_log_likelihood(proba: np.ndarray, y_true: np.ndarray, class_labels: np.ndarray) -> float:
    index = {c: i for i, c in enumerate(np.asarray(class_labels).tolist())}
    cols = np.array([index.get(int(y), -1) for y in y_true])
    p = np.where(cols >= 0, proba[np.arange(len(cols)), np.clip(cols, 0, None)], 0.0)
    return float(-np.log(np.clip(p, 1e-12, 1.0)).mean())


# --------------------------------------------------------------------------------------
# Paired bootstrap
# --------------------------------------------------------------------------------------


def _weighted_auc(scores: np.ndarray, positive: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Mann-Whitney AUROC under per-sample bootstrap weights; ties count 1/2. weights: [B, n] -> [B]."""
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    pos = positive[order].astype(np.float64)
    w = weights[:, order].astype(np.float64)
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    wpos = np.add.reduceat(w * pos, starts, axis=1)
    wneg = np.add.reduceat(w * (1.0 - pos), starts, axis=1)
    neg_before = np.cumsum(wneg, axis=1) - wneg
    num = (wpos * (neg_before + 0.5 * wneg)).sum(axis=1)
    den = wpos.sum(axis=1) * wneg.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _auroc_under_weights(proba: np.ndarray, y: np.ndarray, class_labels: np.ndarray, weights: np.ndarray):
    classes = np.unique(y)
    col = {c: i for i, c in enumerate(np.asarray(class_labels).tolist())}
    if len(classes) == 2:
        return _weighted_auc(proba[:, col[int(classes[1])]], y == classes[1], weights)
    per_class = [_weighted_auc(proba[:, col[int(c)]], y == c, weights) for c in classes if int(c) in col]
    return np.nanmean(np.stack(per_class, axis=0), axis=0)


def _balacc_under_weights(pred: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    classes = np.unique(y)
    member = (y[:, None] == classes[None, :]).astype(np.float32)  # [n, C]
    hit = member * (pred == y)[:, None]
    support = weights.astype(np.float32) @ member
    correct = weights.astype(np.float32) @ hit
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(support > 0, correct / support, np.nan)
    return np.nanmean(recall, axis=1)


def paired_bootstrap(y: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray, class_labels: np.ndarray, *,
                     n_boot: int = 1000, seed: int = 0, chunk: int = 100) -> dict[str, float]:
    """Delta = metric(a) - metric(b) on identical resamples of the test set (a = arm, b = Full)."""
    y = np.asarray(y)
    labels = np.asarray(class_labels)
    pred_a = labels[np.asarray(proba_a).argmax(axis=1)]
    pred_b = labels[np.asarray(proba_b).argmax(axis=1)]
    n = len(y)
    rng = np.random.default_rng(seed)
    d_ba, d_auc = [], []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(b, n))
        weights = np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float32)
        d_ba.append(_balacc_under_weights(pred_a, y, weights) - _balacc_under_weights(pred_b, y, weights))
        d_auc.append(_auroc_under_weights(proba_a, y, labels, weights) - _auroc_under_weights(proba_b, y, labels, weights))
    d_ba = np.concatenate(d_ba)
    d_auc = np.concatenate(d_auc)
    ones = np.ones((1, n), dtype=np.float32)
    point_ba = float(_balacc_under_weights(pred_a, y, ones)[0] - _balacc_under_weights(pred_b, y, ones)[0])
    point_auc = float(_auroc_under_weights(proba_a, y, labels, ones)[0] - _auroc_under_weights(proba_b, y, labels, ones)[0])
    return {
        "n_boot": int(n_boot),
        "delta_balanced_accuracy": point_ba,
        "delta_balanced_accuracy_ci_low": float(np.nanpercentile(d_ba, 2.5)),
        "delta_balanced_accuracy_ci_high": float(np.nanpercentile(d_ba, 97.5)),
        "delta_auroc": point_auc,
        "delta_auroc_ci_low": float(np.nanpercentile(d_auc, 2.5)),
        "delta_auroc_ci_high": float(np.nanpercentile(d_auc, 97.5)),
    }


# --------------------------------------------------------------------------------------
# Embedding fidelity
# --------------------------------------------------------------------------------------


def cosine_fidelity(arm: np.ndarray, full: np.ndarray) -> dict[str, float]:
    a = np.asarray(arm, dtype=np.float64)
    f = np.asarray(full, dtype=np.float64)
    cos = (a * f).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(f, axis=1)).clip(1e-12)
    return {"cosine_mean": float(cos.mean()), "cosine_median": float(np.median(cos)),
            "cosine_p05": float(np.percentile(cos, 5))}


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA (Kornblith et al. 2019) between two [n, d] feature matrices (feature-space form)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    cross = np.linalg.norm(y.T @ x, "fro") ** 2
    return float(cross / (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")))
