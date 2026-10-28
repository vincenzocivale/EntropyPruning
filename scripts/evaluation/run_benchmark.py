#!/usr/bin/env python
"""Registry-driven downstream evaluation dispatcher.

    python scripts/evaluation/run_benchmark.py \\
        --benchmark external_v1 --representation full_tile__full_wsi

    python scripts/evaluation/run_benchmark.py \\
        --benchmark external_v1 --representation eaf_final --evaluator strict_linear_probe

    python scripts/evaluation/run_benchmark.py \\
        --benchmark pathobench_core_v1 --representation full_tile__full_wsi --execute

Two evaluator identities exist codebase-wide (see
scripts/evaluation/evaluate_wsi_downstream.py Section 1 and
docs/wsi_evaluation.md):

- `strict_linear_probe` (default): PRIMARY representation-quality protocol --
  frozen raw embedding -> LogisticRegression (Patho-Bench default, C=0.5, no scaler). Used
  for external_v1 (`evaluate_train_test`) and pathobench_core_v1
  (`evaluate_pathobench_classification`, official k=all.tsv folds).
- `eagle_fig2_mlp`: SECONDARY, EAGLE-compatible comparison protocol only (2-
  layer MLP, 5-fold ensemble). Only implemented for external_v1's
  `eagle_fig2_external` tasks; PathoBench has no MLP path and requesting it
  there is rejected.

Without `--execute` this only resolves and prints the run plan (which tasks,
which evaluator, which representations, which cache paths) -- a dry run.
Every dry-run task's dispatch status is `PLANNED` (evaluator + inputs are
resolved, nothing has executed) or `NOT_READY` (no evaluator exists, e.g.
survival) -- never a status implying execution occurred.

With `--execute`, this dispatches for real: PathoBench tasks whose
representation cache is present on disk are scored in-process via
`evaluate_pathobench_classification()`; external tasks whose per-cohort cache
directories are present on disk are dispatched via
`subprocess.run(scripts/evaluation/evaluate_wsi_downstream.py ...)` (the
exact argv `_external_dispatch_command` builds). A task whose cache isn't on
disk yet reports `READY_FOR_EXECUTION` (resolved and would run once a cache
exists) rather than fabricating a result.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline.metadata_registry import (  # noqa: E402
    load_and_validate,
    resolve_eaf_final,
    resolve_legacy_teacher_cache_dir,
    resolve_legacy_tile_cache_dir,
    verify_eaf_final_checkpoint_hashes,
)
from src.wsi_pipeline.pathobench_eval import evaluate_pathobench_classification, evaluate_pathobench_survival  # noqa: E402
from src.wsi_pipeline.result_schema import RunProvenance  # noqa: E402

EVALUATOR_STRICT_LINEAR_PROBE = "strict_linear_probe"
EVALUATOR_EAGLE_FIG2_MLP = "eagle_fig2_mlp"
VALID_EVALUATORS = (EVALUATOR_STRICT_LINEAR_PROBE, EVALUATOR_EAGLE_FIG2_MLP)

# Dry-run / not-yet-executed dispatch statuses. Never a status implying
# execution occurred -- that vocabulary (`EXECUTED`/`EXECUTION_FAILED`/
# `SKIPPED_NO_CACHE`) only appears in execute_plan()'s real outcomes.
STATUS_PLANNED = "PLANNED"
STATUS_NOT_READY = "NOT_READY"


class NotReadyError(RuntimeError):
    pass


class InvalidEvaluatorError(ValueError):
    pass


def _evaluator_for_task(task, requested_evaluator: str | None) -> str:
    """Resolve the canonical evaluator identity for one task, honoring an
    explicit `--evaluator` override but rejecting combinations that have no
    implementation (Section 8): eagle_fig2_mlp has no PathoBench path, and a
    survival task has no classification evaluator of any kind."""
    if task.task_type == "survival":
        return STATUS_NOT_READY

    default = EVALUATOR_EAGLE_FIG2_MLP if task.benchmark_family == "external" else EVALUATOR_STRICT_LINEAR_PROBE
    evaluator = requested_evaluator or default

    if evaluator == EVALUATOR_EAGLE_FIG2_MLP and task.benchmark_family != "external":
        raise InvalidEvaluatorError(
            f"task {task.task_id!r} (benchmark_family={task.benchmark_family!r}) has no eagle_fig2_mlp "
            "implementation -- the EAGLE 2-layer-MLP protocol is only implemented for external_v1 tasks. "
            "Use --evaluator strict_linear_probe (the default) for PathoBench."
        )
    return evaluator


def build_plan(
    benchmark_id: str, representation_id: str, data_root: Path | None, *, evaluator: str | None = None,
) -> dict:
    if evaluator is not None and evaluator not in VALID_EVALUATORS:
        raise InvalidEvaluatorError(f"unknown --evaluator {evaluator!r}; must be one of {VALID_EVALUATORS}")

    registry = load_and_validate()
    if not registry.is_valid:
        raise ValueError("metadata registry failed validation: " + "; ".join(registry.errors))

    if benchmark_id not in registry.benchmarks:
        raise KeyError(f"unknown benchmark {benchmark_id!r}; declared={sorted(registry.benchmarks)}")
    manifest = registry.benchmarks[benchmark_id]

    requested_representation_id = representation_id
    is_eaf_final = representation_id == "eaf_final"
    if is_eaf_final:
        resolved = resolve_eaf_final(registry.representations)
        if resolved is None:
            raise NotReadyError(
                "representation=eaf_final is unresolved: no pre-downstream HISTAI/EAF "
                "validation-only selection has been recorded in configs/registry/representations.toml. "
                "Pick an explicit candidate (e.g. --representation src00_keep15) or resolve eaf_final first."
            )
        representation_id = resolved

    if representation_id not in registry.representations:
        raise KeyError(f"unknown representation {representation_id!r}; declared={sorted(registry.representations)}")
    representation = registry.representations[representation_id]

    layout = StoreLayout.from_root(data_root)
    plan_tasks = []
    for task_id in manifest.tasks:
        task = registry.tasks[task_id]
        resolved_evaluator = _evaluator_for_task(task, evaluator)
        dispatch_status = STATUS_NOT_READY if resolved_evaluator == STATUS_NOT_READY else STATUS_PLANNED

        ds_ids = (*task.train_datasets, *task.test_datasets)
        cache_paths = {}
        for ds_id in ds_ids:
            ds = registry.datasets.get(ds_id)
            if ds is None:
                continue
            cache_paths[ds_id] = {
                "tile_cache_dir": str(resolve_legacy_tile_cache_dir(layout, ds, representation) or ""),
                "wsi_representation_dir": str(resolve_legacy_teacher_cache_dir(layout, ds, representation) or ""),
            }

        split_source = getattr(task, "split_source", None)
        plan_tasks.append(
            {
                "task_id": task_id,
                "task_type": task.task_type,
                "evaluation_protocol": task.evaluation_protocol,
                "evaluator": resolved_evaluator,
                "dispatch_status": dispatch_status,
                "canonical_target": task.canonical_target,
                "train_datasets": list(task.train_datasets),
                "test_datasets": list(task.test_datasets),
                "cache_paths": cache_paths,
                "split_path": str(layout.root / split_source) if split_source else None,
            }
        )

    return {
        "benchmark_id": benchmark_id,
        "representation_id": representation_id,
        "requested_representation_id": requested_representation_id,
        "representation_condition": representation.condition,
        "fe_validity": representation.fe_validity,
        "evaluator": evaluator or "(per-task default)",
        "is_eaf_final": is_eaf_final,
        "wsi_eaf_checkpoint": representation.wsi_eaf_checkpoint if is_eaf_final else "",
        "tasks": plan_tasks,
    }


def _external_dispatch_command(
    layout: StoreLayout, task: dict, representation_id: str, *, evaluator: str = EVALUATOR_EAGLE_FIG2_MLP,
    pruned_checkpoint_path: str | None = None,
) -> dict:
    """Build the exact evaluate_wsi_downstream.py invocation for one external
    task -- reuses that script's existing evaluators (never reimplements
    them): `--classifier mlp` for eagle_fig2_mlp (run_fig2_protocol /
    evaluate_fig2_protocol), `--classifier logreg` for strict_linear_probe
    (run_cross_cohort / evaluate_train_test, the PRIMARY external_v1
    protocol).

    external tasks pool a TCGA cache_key with a CPTAC cache_key, which are
    physically distinct directory trees (no shared parent), resolved via one
    --cohort-root entry per pooled cohort rather than a single shared root."""
    cohort_roots_wsi = {
        Path(v["wsi_representation_dir"]).name: v["wsi_representation_dir"]
        for v in task["cache_paths"].values() if v["wsi_representation_dir"]
    }
    cohort_roots_tile = {
        Path(v["tile_cache_dir"]).name: v["tile_cache_dir"]
        for v in task["cache_paths"].values() if v["tile_cache_dir"]
    }

    # eaf_final (live WSI-EAF forward pass): there is never a materialized
    # wsi_representation_dir on disk for this representation -- cohort
    # identity and --train-cohort/--test-cohort membership must be derived
    # from the Tile-EAF (src02_keep15) cache instead, and the WSI-EAF
    # checkpoint is passed via --pruned-checkpoint so evaluate_wsi_downstream.py
    # computes the WSI-EAF embedding live from tile embeddings rather than
    # reading a precomputed one.
    # experiment-id/variant-id are required by evaluate_wsi_downstream.py's
    # argparse and gate a hard lookup into experiment_registry.py against
    # configs/experiments/registry.toml -- identical for both evaluators
    # (strict_linear_probe / eagle_fig2_mlp); only --classifier differs.
    # NOTE: by the time this function runs, `representation_id` may already
    # be the RESOLVED concrete candidate (e.g. "src01_keep15"), not the
    # literal string "eaf_final" -- resolve_eaf_final() substitutes it in
    # build_plan() before this is called. The live-forward-pass branch
    # (pruned_checkpoint_path truthy) is therefore the only reliable signal
    # that this dispatch is the eaf_final variant.
    experiment_variant_args = [
        "--experiment-id", "wsi_eval_downstream_conch15_titan",
        "--variant-id", "eaf_final" if pruned_checkpoint_path else "full_baseline",
    ]

    if pruned_checkpoint_path:
        if not cohort_roots_tile:
            return {"status": "BLOCKED_RAW", "reason": f"task {task['task_id']}: no dataset resolved a Tile-EAF (src02_keep15) cache directory at all"}
        classifier = "mlp" if evaluator == EVALUATOR_EAGLE_FIG2_MLP else "logreg"
        argv = [
            sys.executable, "scripts/evaluation/evaluate_wsi_downstream.py",
            *experiment_variant_args,
            "--teacher-wsi-root", str(layout.caches),  # unused placeholder: no --pruned-checkpoint model reads this
            "--pruned-checkpoint", pruned_checkpoint_path,
        ]
        for c in cohort_roots_tile:
            argv += ["--train-cohort" if _is_train_cohort(task, c, key="tile_cache_dir") else "--test-cohort", c]
        argv += ["--classifier", classifier, "--task", task["canonical_target"]]
        for cohort, path in cohort_roots_tile.items():
            argv += ["--tile-cohort-root", f"{cohort}={path}"]
        return {"status": "READY_TO_DISPATCH", "argv": argv}

    if not cohort_roots_wsi:
        return {"status": "BLOCKED_RAW", "reason": f"task {task['task_id']}: no dataset resolved a WSI representation directory at all"}

    classifier = "mlp" if evaluator == EVALUATOR_EAGLE_FIG2_MLP else "logreg"
    argv = [
        sys.executable, "scripts/evaluation/evaluate_wsi_downstream.py",
        *experiment_variant_args,
        "--teacher-wsi-root", str(layout.caches),  # placeholder default root; every real cohort is overridden below
    ]
    for c in cohort_roots_wsi:
        argv += ["--train-cohort" if _is_train_cohort(task, c) else "--test-cohort", c]
    argv += ["--classifier", classifier, "--task", task["canonical_target"]]
    for cohort, path in cohort_roots_wsi.items():
        argv += ["--cohort-root", f"{cohort}={path}"]
    if representation_id != "full_tile__full_wsi":
        for cohort, path in cohort_roots_tile.items():
            argv += ["--tile-cohort-root", f"{cohort}={path}"]
    return {"status": "READY_TO_DISPATCH", "argv": argv}


def _is_train_cohort(task: dict, cohort: str, key: str = "wsi_representation_dir") -> bool:
    train_cache_cohorts = {Path(v[key]).name for k, v in task["cache_paths"].items() if k in task["train_datasets"] and v[key]}
    return cohort in train_cache_cohorts


def _cache_has_content(paths: list[Path]) -> bool:
    return any(p.is_dir() and any(p.iterdir()) for p in paths)


def _load_slide_embeddings(cache_dir: Path) -> dict[str, "object"]:
    """Load every slide_embedding under one representation cache directory,
    keyed by slide_id (filename stem). Used only for real --execute dispatch
    against a representation cache that already exists on disk (synthetic in
    tests, real HISTAI/TCGA/CPTAC caches in production) -- never generates a
    representation."""
    import numpy as np

    from src.wsi_pipeline.io import read_wsi_output_record
    from src.wsi_pipeline.numpy_store import preferred_path

    embeddings: dict[str, "object"] = {}
    if not cache_dir.is_dir():
        return embeddings
    stems = {p.stem for p in cache_dir.iterdir() if p.is_file() or p.is_dir()}
    for stem in stems:
        path = preferred_path(cache_dir / f"{stem}.h5")
        if not path.exists():
            continue
        record = read_wsi_output_record(path)
        embeddings[stem] = np.asarray(record.slide_embedding, dtype="float32").reshape(-1)
    return embeddings


def _execute_pathobench_task(task: dict, layout: StoreLayout) -> dict:
    cache_dirs = [Path(v["wsi_representation_dir"]) for v in task["cache_paths"].values() if v["wsi_representation_dir"]]
    if not _cache_has_content(cache_dirs):
        return {"status": "READY_FOR_EXECUTION", "reason": "no representation cache found on disk; not executed"}

    split_path = task.get("split_path")
    if not split_path:
        return {"status": "BLOCKED_SPLITS", "reason": "no official PathoBench split_source resolved for this task"}
    embeddings: dict[str, "object"] = {}
    for cache_dir in cache_dirs:
        embeddings.update(_load_slide_embeddings(cache_dir))
    if not embeddings:
        return {"status": "READY_FOR_EXECUTION", "reason": "cache directory present but empty; not executed"}

    result = evaluate_pathobench_classification(Path(split_path), task["canonical_target"], embeddings)
    return {"status": "EXECUTED", "result": result}


def _benchmark_family_for_task(task: dict) -> str:
    return "external_v1" if task["evaluation_protocol"] == "eagle_fig2_external" else "pathobench_core_v1"


def _write_namespaced_result(
    layout: StoreLayout, task: dict, evaluator: str, payload: dict, representation_id: str = "",
    *, variant_id: str | None = None,
) -> str:
    """Section 10: results/wsi_evaluation/<evaluator>/<benchmark>/<representation_id>/<task_id>/result.json
    -- the evaluator identity AND the (originally-requested, stable)
    representation identity are both part of the PATH, not only a field in
    the payload, so neither evaluator-vs-evaluator nor representation-vs-
    representation runs can ever silently collide/overwrite each other on
    disk. `representation_id` here is expected to be the stable,
    originally-requested id (e.g. "eaf_final" or "full_tile__full_wsi"),
    not an internally-resolved concrete checkpoint variant, so the path
    does not change across checkpoint updates."""
    if not representation_id:
        raise ValueError("_write_namespaced_result requires a non-empty representation_id to avoid namespace collisions")
    result_dir = (
        layout.root / "results" / "wsi_evaluation" / evaluator / _benchmark_family_for_task(task)
        / representation_id / task["task_id"]
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / "result.json"
    result_path.write_text(json.dumps(payload, indent=2, default=str))

    repo_root = Path(__file__).resolve().parents[2]
    checkpoint_paths = {}
    for ds_id, paths in task.get("cache_paths", {}).items():
        if paths.get("tile_cache_dir"):
            checkpoint_paths[f"{ds_id}.tile_cache_dir"] = None  # cache dirs, not checkpoints; hashed via manifest, not here
    provenance = RunProvenance.build_minimal(
        repo_root=repo_root,
        benchmark_id=_benchmark_family_for_task(task),
        task_id=task["task_id"],
        representation_id=representation_id,
        evaluator=evaluator,
        split_path=Path(task["split_path"]) if task.get("split_path") else None,
        command=" ".join(payload.get("argv", []) or []),
        config={
            "dispatch_status": payload.get("status"),
            "cache_paths": task.get("cache_paths", {}),
            "experiment_id": "wsi_eval_downstream_conch15_titan",
            "variant_id": variant_id or ("eaf_final" if representation_id == "eaf_final" else "full_baseline"),
        },
    )
    provenance.write(result_dir)
    return str(result_path)


def execute_plan(plan: dict, layout: StoreLayout) -> list[dict]:
    """Attempt real dispatch per task. Never fabricates a result: a task
    whose representation cache doesn't exist yet reports
    READY_FOR_EXECUTION, and a task whose evaluator is genuinely missing
    (survival) reports NOT_READY. A task whose cache IS present is actually
    executed (in-process for PathoBench, subprocess for external)."""
    is_eaf_final = bool(plan.get("is_eaf_final"))
    pruned_checkpoint_path: str | None = None
    eaf_final_readiness_error: str | None = None
    if is_eaf_final:
        registry = load_and_validate()
        if not registry.is_valid:
            eaf_final_readiness_error = "metadata registry failed validation: " + "; ".join(registry.errors)
        else:
            try:
                verify_eaf_final_checkpoint_hashes(layout, registry.representations)
            except ValueError as exc:
                eaf_final_readiness_error = str(exc)
            else:
                resolved_rep = registry.representations[plan["representation_id"]]
                pruned_checkpoint_path = str(layout.root / resolved_rep.wsi_eaf_checkpoint)

    outcomes = []
    for task in plan["tasks"]:
        if task["evaluator"] == STATUS_NOT_READY:
            result = evaluate_pathobench_survival()
            outcomes.append({"task_id": task["task_id"], "status": result.status, "reason": result.reason})
            continue

        is_external = task["evaluation_protocol"] == "eagle_fig2_external"
        if is_external:
            if is_eaf_final and eaf_final_readiness_error is not None:
                outcomes.append({
                    "task_id": task["task_id"], "status": "READINESS_FAILED",
                    "reason": f"eaf_final checkpoint verification failed: {eaf_final_readiness_error}",
                })
                continue

            dispatch = _external_dispatch_command(
                layout, task, plan["representation_id"], evaluator=task["evaluator"],
                pruned_checkpoint_path=pruned_checkpoint_path,
            )
            if dispatch["status"] != "READY_TO_DISPATCH":
                outcomes.append({"task_id": task["task_id"], **dispatch})
                continue

            if is_eaf_final:
                # Readiness for the live WSI-EAF forward path depends on the
                # Tile-EAF (src02_keep15) cache being present -- never on a
                # materialized WSI-EAF cache, which is intentionally never
                # built for this representation (see module docstring / brief).
                cache_dirs = [Path(v["tile_cache_dir"]) for v in task["cache_paths"].values() if v["tile_cache_dir"]]
                missing_reason = "no Tile-EAF (src02_keep15) cache found on disk; not executed"
            else:
                cache_dirs = [Path(v["wsi_representation_dir"]) for v in task["cache_paths"].values() if v["wsi_representation_dir"]]
                missing_reason = "no representation cache found on disk; not executed"
            if not _cache_has_content(cache_dirs):
                outcomes.append({
                    "task_id": task["task_id"], "status": "READY_FOR_EXECUTION",
                    "reason": missing_reason, "argv": dispatch["argv"],
                })
                continue
            repo_root = Path(__file__).resolve().parents[2]
            proc = subprocess.run(dispatch["argv"], cwd=repo_root, capture_output=True, text=True)
            outcome = {
                "task_id": task["task_id"],
                "status": "EXECUTED" if proc.returncode == 0 else "EXECUTION_FAILED",
                "argv": dispatch["argv"],
                "returncode": proc.returncode,
                "stdout_tail": proc.stdout[-2000:],
                "stderr_tail": proc.stderr[-2000:],
            }
            if outcome["status"] == "EXECUTED":
                outcome["result_path"] = _write_namespaced_result(
                    layout, task, task["evaluator"], outcome, plan.get("requested_representation_id", plan["representation_id"]),
                    variant_id="eaf_final" if is_eaf_final else "full_baseline",
                )
            outcomes.append(outcome)
        else:
            outcome = {"task_id": task["task_id"], **_execute_pathobench_task(task, layout)}
            if outcome["status"] == "EXECUTED":
                outcome["result_path"] = _write_namespaced_result(
                    layout, task, task["evaluator"], outcome, plan.get("requested_representation_id", plan["representation_id"]),
                    variant_id="eaf_final" if is_eaf_final else "full_baseline",
                )
            outcomes.append(outcome)
    return outcomes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--representation", required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument(
        "--evaluator", choices=VALID_EVALUATORS, default=None,
        help="Force strict_linear_probe (PRIMARY) or eagle_fig2_mlp (SECONDARY, external_v1 only). "
        "Default: strict_linear_probe for PathoBench, eagle_fig2_mlp for external_v1's eagle_fig2_external tasks.",
    )
    parser.add_argument("--execute", action="store_true", help="Actually dispatch (see execute_plan()). A cache-less task reports READY_FOR_EXECUTION instead of running.")
    args = parser.parse_args()

    try:
        plan = build_plan(args.benchmark, args.representation, args.data_root, evaluator=args.evaluator)
    except (KeyError, ValueError, NotReadyError, InvalidEvaluatorError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.execute:
        layout = StoreLayout.from_root(args.data_root)
        outcomes = execute_plan(plan, layout)
        print(json.dumps({"benchmark_id": plan["benchmark_id"], "representation_id": plan["representation_id"], "outcomes": outcomes}, indent=2))
        return 0

    print(json.dumps(plan, indent=2))
    not_ready = [t["task_id"] for t in plan["tasks"] if t["evaluator"] == STATUS_NOT_READY]
    if not_ready:
        print(f"\nNOTE: {len(not_ready)} task(s) have no ready evaluator (survival): {not_ready}", file=sys.stderr)
    if plan["representation_condition"] == "FE":
        print(f"\nWARNING: representation condition=FE, fe_validity={plan['fe_validity']!r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
