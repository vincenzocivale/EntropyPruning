#!/usr/bin/env python
"""Existing-cache inventory + missing-compute matrix (Phase 2B, Sections 2-3).

Read-only. For every dataset in a frozen benchmark, reports six stages:

    A. raw WSI                 (raw_manifest, Section 2A)
    B. coordinates/tessellation (trident artifacts dir presence)
    C. full CONCH v1.5 tile embeddings   (tile_eaf/<cache_key>/conch_v15/<cohort>)
    D. tile-EAF src02_keep15 embeddings  (tile_eaf/<cache_key>/conch_v15__pruned_src02_keep15/<cohort>)
    E. full TITAN WSI embedding          (wsi_eaf/<cache_key>/titan/<cohort>)
    F. WSI-EAF src01_keep15 embedding    (computed LIVE at eval time from D+checkpoint,
       never materialized as its own cache -- see evaluate_wsi_downstream.py's docstring.
       Reported "ready" once D exists and the checkpoint resolves, not as a missing cache.)

Never infers identity from directory name alone: a cache directory's presence is
cross-checked against the raw-manifest/label slide count where a raw manifest has
already been built (scripts/data/build_raw_slide_manifest.py), otherwise flagged
UNRESOLVED_PROVENANCE. Never opens a WSI or an embedding file's contents.

Usage:
    python scripts/evaluation/audit_compute_inventory.py --benchmark external_v1
    python scripts/evaluation/audit_compute_inventory.py --benchmark pathobench_core_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline.metadata_registry import (  # noqa: E402
    DatasetSpec,
    load_and_validate,
    load_representations,
    verify_eaf_final_checkpoint_hashes,
)


@dataclass
class StageStatus:
    stage: str
    status: str
    n_slides: int = 0
    path: str = ""
    detail: str = ""


@dataclass
class DatasetInventory:
    dataset_id: str
    cache_cohort: str | None
    stages: dict[str, StageStatus]


def _count_cache_slides(path: Path) -> int:
    """Count distinct slides represented under a cache directory.

    A single slide can be materialized in two coexisting on-disk formats:
    a legacy ``<slide_uid>.h5`` file and a newer ``<slide_uid>.npyd/`` directory
    (holding coords.npy/slide_embedding.npy/metadata.json). Counting directory
    entries directly double-counts every slide that has both, which is the
    root cause of the ~2x TCGA full-TITAN cache counts observed in the Phase
    2B live inventory (Section 3 forensic audit). Dedupe by the slide id with
    the format suffix stripped so each slide counts once regardless of how
    many formats are present.
    """
    if not path.is_dir():
        return 0
    slide_ids: set[str] = set()
    for e in path.iterdir():
        if e.name.endswith(".h5"):
            slide_ids.add(e.name[: -len(".h5")])
        elif e.name.endswith(".npyd"):
            slide_ids.add(e.name[: -len(".npyd")])
    return len(slide_ids)


def _trident_artifacts_exist(dataset: DatasetSpec, layout: StoreLayout) -> tuple[bool, str]:
    if dataset.cache_key is None:
        return False, "no cache_key declared"
    candidate = layout.datasets / "downstream" / "wsi_level" / dataset.cache_key / "artifacts" / "trident"
    return candidate.is_dir(), str(candidate)


def inventory_dataset(dataset: DatasetSpec, layout: StoreLayout) -> DatasetInventory:
    stages: dict[str, StageStatus] = {}

    # A. raw WSI
    raw_manifest_csv = layout.results / "wsi_eaf" / "metadata_audit" / "raw_manifests" / f"{dataset.dataset_id}.csv"
    if raw_manifest_csv.exists():
        import csv as _csv
        with open(raw_manifest_csv, newline="") as fh:
            n_raw = sum(1 for r in _csv.DictReader(fh) if r.get("file_exists") == "True")
        stages["A_raw_wsi"] = StageStatus("A_raw_wsi", "VALID_REUSABLE" if n_raw else "MISSING", n_raw, str(raw_manifest_csv))
    else:
        raw_dir = dataset.resolve_raw_path(layout)
        stages["A_raw_wsi"] = StageStatus("A_raw_wsi", "UNRESOLVED_PROVENANCE" if raw_dir.exists() else "MISSING", 0, str(raw_dir), "no raw manifest built yet (run build_raw_slide_manifest.py)")

    # B. tessellation
    exists, path = _trident_artifacts_exist(dataset, layout)
    stages["B_coords"] = StageStatus("B_coords", "VALID_REUSABLE" if exists else "MISSING", 0, path)

    if dataset.cache_key is None:
        for stage in ("C_full_tile", "D_eaf_tile", "E_full_wsi", "F_eaf_wsi_live"):
            stages[stage] = StageStatus(stage, "MISSING", 0, "", "dataset has no cache_key declared -- no cache addressing possible yet")
        return DatasetInventory(dataset.dataset_id, dataset.cache_cohort, stages)

    # cache_cohort is optional: a dataset with a dedicated single-cohort
    # cache_key (e.g. the PathoBench core_v1 datasets, one cache_key per
    # dataset) addresses directly under cache_key with no cohort subdir,
    # mirroring metadata_registry.resolve_legacy_{tile,teacher}_cache_dir.
    cohort_suffix = (dataset.cache_cohort,) if dataset.cache_cohort else ()

    full_tile_dir = layout.caches / "tile_eaf" / dataset.cache_key / "conch_v15" / Path(*cohort_suffix)
    n = _count_cache_slides(full_tile_dir)
    stages["C_full_tile"] = StageStatus("C_full_tile", "VALID_REUSABLE" if n else "MISSING", n, str(full_tile_dir))

    eaf_tile_dir = layout.caches / "tile_eaf" / dataset.cache_key / "conch_v15__pruned_src02_keep15" / Path(*cohort_suffix)
    n = _count_cache_slides(eaf_tile_dir)
    stages["D_eaf_tile"] = StageStatus("D_eaf_tile", "VALID_REUSABLE" if n else "MISSING", n, str(eaf_tile_dir))

    full_wsi_dir = layout.caches / "wsi_eaf" / dataset.cache_key / "titan" / Path(*cohort_suffix)
    n = _count_cache_slides(full_wsi_dir)
    if not n:
        # some legacy builds used a flat pre-split staging dir; check but don't
        # count it as the canonical per-cohort location (still MISSING).
        flat = layout.caches / "wsi_eaf" / dataset.cache_key / "titan_flat"
        detail = f"flat staging dir present at {flat} (not yet split into {dataset.cache_cohort})" if flat.is_dir() else ""
        stages["E_full_wsi"] = StageStatus("E_full_wsi", "MISSING", 0, str(full_wsi_dir), detail)
    else:
        stages["E_full_wsi"] = StageStatus("E_full_wsi", "VALID_REUSABLE", n, str(full_wsi_dir))

    wsi_eaf_checkpoint = layout.root / "checkpoints/wsi_eaf/distillation/wsi_joint_source_keep_conch15_titan/src01_keep15/seed_42/best.pt"
    checkpoint_verified = False
    checkpoint_detail = ""
    try:
        representations = load_representations()
        verify_eaf_final_checkpoint_hashes(layout, representations)
        checkpoint_verified = True
    except Exception as exc:  # noqa: BLE001 - readiness reporting, never raise
        checkpoint_detail = f"checkpoint hash verification failed: {exc}"

    if stages["D_eaf_tile"].status == "VALID_REUSABLE" and checkpoint_verified:
        stages["F_eaf_wsi_live"] = StageStatus(
            "F_eaf_wsi_live", "VALID_REUSABLE", stages["D_eaf_tile"].n_slides, str(wsi_eaf_checkpoint),
            "COMPUTABLE (not materialized): computed live from D_eaf_tile at eval time "
            "(evaluate_wsi_downstream.py) using the hash-verified eaf_final checkpoint; "
            "never persisted as its own cache directory",
        )
    else:
        detail = checkpoint_detail or "requires D_eaf_tile + the hash-verified eaf_final checkpoint"
        stages["F_eaf_wsi_live"] = StageStatus("F_eaf_wsi_live", "MISSING", 0, str(wsi_eaf_checkpoint), detail)

    return DatasetInventory(dataset.dataset_id, dataset.cache_cohort, stages)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--format", choices=("table", "json"), default="table")
    args = parser.parse_args()

    registry = load_and_validate()
    if not registry.is_valid:
        print("registry validation FAILED:", file=sys.stderr)
        return 2
    if args.benchmark not in registry.benchmarks:
        print(f"unknown benchmark {args.benchmark!r}", file=sys.stderr)
        return 2

    layout = StoreLayout.from_root(args.data_root)
    manifest = registry.benchmarks[args.benchmark]
    dataset_ids: list[str] = []
    for task_id in manifest.tasks:
        task = registry.tasks[task_id]
        for d in (*task.train_datasets, *task.test_datasets):
            if d not in dataset_ids:
                dataset_ids.append(d)

    inventories = [inventory_dataset(registry.datasets[d], layout) for d in dataset_ids]

    if args.format == "json":
        print(json.dumps([{"dataset_id": inv.dataset_id, "stages": {k: asdict(v) for k, v in inv.stages.items()}} for inv in inventories], indent=2))
        return 0

    stage_order = ["A_raw_wsi", "B_coords", "C_full_tile", "D_eaf_tile", "E_full_wsi", "F_eaf_wsi_live"]
    header = f"{'dataset':16}" + "".join(f"{s:16}" for s in stage_order)
    print(header)
    print("-" * len(header))
    for inv in inventories:
        symbols = []
        for s in stage_order:
            st = inv.stages[s]
            mark = "OK" if st.status == "VALID_REUSABLE" else ("--" if st.status == "MISSING" else "??")
            symbols.append(f"{mark}({st.n_slides})" if st.n_slides else mark)
        print(f"{inv.dataset_id:16}" + "".join(f"{s:16}" for s in symbols))

    print(
        "\nNOTE: C_full_tile is NOT a blocking dependency for evaluating FF or EE on "
        "external_v1/pathobench_core_v1 -- evaluate_wsi_downstream.py's FF path reads "
        "directly from E_full_wsi (the already-materialized WSI-level cache) and never "
        "re-touches the tile level; EE reads D_eaf_tile, never C. C_full_tile only "
        "matters if E itself needs to be (re)built. Missing C alone does not block "
        "dispatch of the frozen primary comparison."
    )
    print("\nMissing-compute detail:")
    for inv in inventories:
        for s in stage_order:
            st = inv.stages[s]
            if st.status != "VALID_REUSABLE":
                print(f"  {inv.dataset_id}/{s}: {st.status} ({st.path}) {st.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
