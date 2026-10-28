"""PathoBench classification/survival dispatch (Phase 2A, Sections 5-6).

Consumes the OFFICIAL PathoBench `k=all.tsv` fold columns exactly as encoded
-- never regenerates a random split. Two fold semantics exist in
`pathobench_core_v1` and must not be conflated:

- **k-fold** (BRACS, MUT-HET-RCC, OS_VALENTINO): `fold_0..fold_4`, each
  column a disjoint CV fold; a consumer typically reports one metric per
  fold and averages.
- **Monte Carlo** (UCLA Lung, Valentino MSI): `fold_0..fold_49`, each column
  its OWN independent train/test resample over the full case set -- not a
  50-way partition. A consumer must score all 50 and average; treating
  `fold_0` as "fold 0 of a 50-fold CV" is a protocol violation.

`classify_fold_semantics()` distinguishes these from the split file alone
(number of fold columns), so callers never hardcode it per task.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

FoldSemantics = Literal["k_fold", "monte_carlo"]

# Canonical evaluator identity for this module's classification dispatch --
# PathoBench classification is scored under the same PRIMARY strict-linear
# protocol as evaluate_wsi_downstream.py's evaluate_linear_probe/
# evaluate_train_test (frozen raw embedding -> LogisticRegression, Patho-Bench
# default), never eagle_fig2_mlp.
EVALUATOR_STRICT_LINEAR_PROBE = "strict_linear_probe"

# THE single strict-linear-probe definition for the whole repo (PathoBench panel/extension,
# evaluate_wsi_downstream.py, tcga_benchmark, external_benchmark all import it).
# = the official Patho-Bench linear-probe default (mahmoodlab/Patho-Bench @ 660e770):
#   advanced_usage/configs/linprobe/linprobe.yaml:1-10   COST 0.5, BALANCED True
#   patho_bench/ExperimentFactory.py:82                   max_iter=10000
#   patho_bench/experiments/LinearProbeExperiment.py:71-78 LogisticRegression(C, max_iter, class_weight="balanced"), lbfgs default
# Raw (unscaled) slide embeddings -- Patho-Bench applies no StandardScaler.
# Corrected 2026-10-09; the previous C=1 + train-only StandardScaler recipe under-regularised
# 768-d TITAN embeddings and every result produced with it is invalid.
STRICT_LINEAR_PROBE_LOGREG_KWARGS: dict = {"C": 0.5, "class_weight": "balanced", "max_iter": 10000, "solver": "lbfgs"}  # lbfgs = sklearn default, explicit
STRICT_LINEAR_PROBE_PREPROCESSING = "none (raw embeddings, Patho-Bench default; no scaler)"


def strict_linear_probe_classifier(seed: int):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(random_state=seed, **STRICT_LINEAR_PROBE_LOGREG_KWARGS)

# PathoBench convention observed in this repo's local splits: 5 columns are a
# genuine k-fold CV partition; the datasets that instead use resampling
# (UCLA Lung, Valentino MSI/subtype) declare 50 independent fold_N columns.
# There is no in-file flag distinguishing the two conventions, so this
# threshold is the same heuristic already implicitly relied on by the
# Phase 1.5 audit (5 vs 50 verified against every pathobench_core_v1 split
# file); if a future PathoBench dataset ships e.g. 10 columns, this must be
# resolved from that dataset's own config.yaml/README, not guessed.
_KFOLD_COLUMN_COUNTS = {5}
_MONTE_CARLO_COLUMN_COUNTS = {50}


@dataclass(frozen=True)
class PathoBenchSplitRow:
    case_id: str
    slide_id: str
    label: str
    folds: dict[str, str]


@dataclass(frozen=True)
class PathoBenchSplit:
    rows: tuple[PathoBenchSplitRow, ...]
    fold_columns: tuple[str, ...]
    semantics: FoldSemantics

    def train_test_ids(self, fold_column: str) -> tuple[list[str], list[str]]:
        train = [r.slide_id for r in self.rows if r.folds.get(fold_column) == "train"]
        test = [r.slide_id for r in self.rows if r.folds.get(fold_column) == "test"]
        return train, test


def classify_fold_semantics(fold_columns: list[str]) -> FoldSemantics:
    n = len(fold_columns)
    if n in _KFOLD_COLUMN_COUNTS:
        return "k_fold"
    if n in _MONTE_CARLO_COLUMN_COUNTS:
        return "monte_carlo"
    raise ValueError(
        f"unrecognized PathoBench fold column count={n}; expected one of "
        f"{_KFOLD_COLUMN_COUNTS} (k-fold) or {_MONTE_CARLO_COLUMN_COUNTS} (Monte Carlo). "
        "Resolve this dataset's actual convention from its own config.yaml/README "
        "before dispatching -- do not guess."
    )


def load_pathobench_split(path: Path, task_col: str) -> PathoBenchSplit:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        fold_columns = [c for c in (reader.fieldnames or []) if c.startswith("fold_")]
        rows = [
            PathoBenchSplitRow(
                case_id=row["case_id"], slide_id=row["slide_id"], label=row.get(task_col, ""),
                folds={c: row[c] for c in fold_columns},
            )
            for row in reader
        ]
    semantics = classify_fold_semantics(fold_columns)
    return PathoBenchSplit(rows=tuple(rows), fold_columns=tuple(fold_columns), semantics=semantics)


@dataclass(frozen=True)
class FoldResult:
    fold_column: str
    status: str
    n_train: int = 0
    n_test: int = 0
    auroc: float | None = None
    accuracy: float | None = None
    reason: str = ""


def evaluate_classification_fold(
    split: PathoBenchSplit, fold_column: str, embeddings: dict[str, "object"], *, seed: int = 42
) -> FoldResult:
    """Fit a logistic-regression linear probe on `fold_column`'s train ids,
    score on its test ids. `embeddings` maps slide_id -> 1D feature vector
    (already resolved from a representation cache by the caller -- this
    function never touches a cache path itself). Mirrors
    evaluate_wsi_downstream.py::evaluate_linear_probe's classifier choice for
    consistency across the codebase, but each PathoBench fold is scored
    independently (no CV re-split), per the official protocol."""
    import numpy as np
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.preprocessing import LabelEncoder

    train_ids, test_ids = split.train_test_ids(fold_column)
    label_by_id = {r.slide_id: r.label for r in split.rows}

    train_ids = [i for i in train_ids if i in embeddings]
    test_ids = [i for i in test_ids if i in embeddings]
    if len(train_ids) < 2 or len(test_ids) < 1:
        return FoldResult(fold_column, "skipped", len(train_ids), len(test_ids), reason="not enough embedded slides")

    y_train_raw = [label_by_id[i] for i in train_ids]
    y_test_raw = [label_by_id[i] for i in test_ids]
    encoder = LabelEncoder().fit(y_train_raw + y_test_raw)
    if len(set(y_train_raw)) < 2:
        return FoldResult(fold_column, "skipped", len(train_ids), len(test_ids), reason="train fold has a single class")

    X_train = np.stack([embeddings[i] for i in train_ids])
    X_test = np.stack([embeddings[i] for i in test_ids])
    clf = strict_linear_probe_classifier(seed).fit(X_train, encoder.transform(y_train_raw))

    y_test = encoder.transform(y_test_raw)
    preds = clf.predict(X_test)
    result = FoldResult(fold_column, "ok", len(train_ids), len(test_ids), accuracy=float(accuracy_score(y_test, preds)))
    if len(encoder.classes_) == 2 and len(set(y_test)) == 2:
        proba = clf.predict_proba(X_test)[:, 1]
        result = FoldResult(fold_column, "ok", len(train_ids), len(test_ids), auroc=float(roc_auc_score(y_test, proba)), accuracy=result.accuracy)
    return result


def evaluate_pathobench_classification(
    split_path: Path, task_col: str, embeddings: dict[str, "object"], *, seed: int = 42
) -> dict:
    """Dispatch entry point: loads the official split, classifies its fold
    semantics, scores every fold_N column, and aggregates. Returns per-fold
    results plus the mean metric across folds -- the aggregation a
    Monte-Carlo split protocol requires (average over all 50 resamples), and
    the aggregation a k-fold protocol conventionally reports too."""
    split = load_pathobench_split(split_path, task_col)
    fold_results = [evaluate_classification_fold(split, fc, embeddings, seed=seed) for fc in split.fold_columns]
    ok = [r for r in fold_results if r.status == "ok"]
    aurocs = [r.auroc for r in ok if r.auroc is not None]
    accs = [r.accuracy for r in ok if r.accuracy is not None]
    return {
        "evaluator": EVALUATOR_STRICT_LINEAR_PROBE,
        "aggregation_method": "mean_per_fold_metric",
        "classifier_hyperparameters": {**STRICT_LINEAR_PROBE_LOGREG_KWARGS, "random_state": seed},
        "semantics": split.semantics,
        "n_folds": len(split.fold_columns),
        "n_folds_ok": len(ok),
        # FoldResult is a frozen dataclass and is not natively JSON-serializable;
        # convert every fold result to a plain dict here (the same asdict()
        # pattern RunProvenance.write() uses for its own dataclass) so every
        # downstream json.dumps() call -- including run_benchmark.py's final
        # summary print, which does not pass default=str -- can serialize this
        # payload without relying on a blanket str() fallback.
        "fold_results": [asdict(r) for r in fold_results],
        "mean_auroc": (sum(aurocs) / len(aurocs)) if aurocs else None,
        "mean_accuracy": (sum(accs) / len(accs)) if accs else None,
    }


# --------------------------------------------------------------------------
# Survival (Section 6) -- interface only, NOT_READY.
# --------------------------------------------------------------------------

SURVIVAL_NOT_READY_REASON = (
    "No survival evaluator is implemented. Phase 2B investigated the upstream "
    "mahmoodlab/Patho-Bench source (github.com/mahmoodlab/Patho-Bench, "
    "ExperimentFactory.coxnet()/CoxNetExperiment, fetched 2026-09-25) and confirmed "
    "the mechanics: sksurv.linear_model.CoxnetSurvivalAnalysis(alphas=[alpha], "
    "l1_ratio=l1_ratio, max_iter=100000) when l1_ratio>0, else "
    "CoxPHSurvivalAnalysis(alpha=alpha, n_iter=100000); no feature scaling; one model "
    "fit per official fold via CoxNetExperiment.train()/test(); concordance index via "
    "model.score(eval_x, eval_y); bootstrap CI within a fold (num_bootstraps=100, "
    "np.random.choice with replacement) and mean+-SD aggregation across folds; fixed "
    "seed=0 (BaseExperiment.set_seed); slide->patient pooling controlled by the "
    "factory's own `combine_slides_per_patient` flag (not inside CoxNetExperiment "
    "itself). BUT: `alpha` and `l1_ratio` have NO default value in "
    "ExperimentFactory.coxnet() -- they are required caller-supplied hyperparameters, "
    "and PathoBench's own ExperimentFactory.sweep() runs every (alpha, l1_ratio) "
    "combination without selecting or reporting a winner (no built-in validation-based "
    "model selection). No task-specific config in the local repo or upstream source "
    "found during this investigation pins the exact alpha/l1_ratio pair used to "
    "produce PathoBench's own published crc_outcomes/OS_VALENTINO concordance-index "
    "number. Guessing a grid or a single value here would be inventing CoxNet "
    "settings, which Phase 2B instructions explicitly forbid. This stays NOT_READY "
    "until that specific hyperparameter provenance is located (e.g. a PathoBench "
    "paper appendix, an official run script, or a maintainer clarification) -- the "
    "mechanics above are otherwise fully reproducible with `sksurv` (not currently "
    "installed in eaf_env) once the missing hyperparameter value is known. Valentino "
    "representation generation must NOT be skipped because of this: the same "
    "embeddings are required by pathobench_valentino_msi, which IS ready to dispatch."
)


@dataclass(frozen=True)
class SurvivalDispatchResult:
    status: str = "NOT_READY"
    reason: str = SURVIVAL_NOT_READY_REASON


def evaluate_pathobench_survival(*_args, **_kwargs) -> SurvivalDispatchResult:
    return SurvivalDispatchResult()
