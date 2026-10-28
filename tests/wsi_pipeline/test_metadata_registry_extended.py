"""Tests for the extended-task additions to configs/registry/tasks.toml made
in the WSI dataset catalog documentation pass (docs/wsi_dataset_catalog.md).

No GPU, no real WSIs, no compute: everything here loads the committed
configs/registry/*.toml files read-only and asserts on registry structure.
"""
from __future__ import annotations

from pathlib import Path

from src.wsi_pipeline import metadata_registry as mr

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_REGISTRY_DIR = REPO_ROOT / "configs" / "registry"

# The exact frozen membership of pathobench_core_v1 and external_v1 as of
# 2026-09-25 (docs/wsi_evaluation.md Sections 3-4). Used to assert
# byte-identical membership before/after the extended-task registration in
# this pass.
FROZEN_PATHOBENCH_CORE_V1 = (
    "pathobench_bracs_coarse",
    "pathobench_mut_het_rcc_pbrm1",
    "pathobench_ucla_lung_progression",
    "pathobench_valentino_msi",
    "pathobench_valentino_os",
)
FROZEN_EXTERNAL_V1 = (
    "external_tcga_cptac_brca_pik3ca",
    "external_tcga_cptac_crc_kras",
    "external_tcga_cptac_crc_msi",
    "external_tcga_cptac_luad_egfr",
    "external_tcga_cptac_luad_stk11",
    "external_tcga_cptac_luad_tp53",
)

EXTENDED_TASK_IDS = (
    "pathobench_bracs_fine",
    "pathobench_mut_het_rcc_bap1",
    "pathobench_mut_het_rcc_setd2",
    "pathobench_valentino_molecular_subtype",
    "pathobench_valentino_pfs",
    "pathobench_surgen_os",
    "pathobench_surgen_died_within_5_years",
    "pathobench_surgen_braf",
    "pathobench_surgen_mmr",
    "pathobench_surgen_ras",
    "pathobench_valentino_braf_grading",
    "pathobench_valentino_braf_mmr",
    "pathobench_valentino_braf_tils",
    "pathobench_valentino_braf_synapto",
    "pathobench_valentino_braf_lymphovas_invasion",
)


def _load_real_registry() -> mr.MetadataRegistry:
    return mr.load_and_validate(REAL_REGISTRY_DIR)


def test_real_registry_is_valid() -> None:
    reg = _load_real_registry()
    assert reg.is_valid, reg.errors


def test_extended_task_ids_load_correctly() -> None:
    reg = _load_real_registry()
    for task_id in EXTENDED_TASK_IDS:
        assert task_id in reg.tasks, f"expected extended task {task_id!r} to be registered"
        task = reg.tasks[task_id]
        assert task.benchmark_family == "pathobench"
        assert task.task_type in mr.VALID_TASK_TYPES
        for ds in (*task.train_datasets, *task.test_datasets):
            assert ds in reg.datasets, f"{task_id} references unknown dataset {ds!r}"


def test_extended_tasks_not_members_of_pathobench_core_v1() -> None:
    reg = _load_real_registry()
    core_tasks = set(reg.benchmarks["pathobench_core_v1"].tasks)
    overlap = core_tasks & set(EXTENDED_TASK_IDS)
    assert not overlap, f"extended tasks leaked into pathobench_core_v1: {overlap}"


def test_extended_tasks_not_members_of_external_v1() -> None:
    reg = _load_real_registry()
    external_tasks = set(reg.benchmarks["external_v1"].tasks)
    overlap = external_tasks & set(EXTENDED_TASK_IDS)
    assert not overlap, f"extended tasks leaked into external_v1: {overlap}"


def test_core_v1_membership_unchanged() -> None:
    """pathobench_core_v1's frozen task list must be byte-identical to its
    pre-extension value -- adding extended tasks to tasks.toml must never
    silently alter benchmarks.toml membership."""
    reg = _load_real_registry()
    assert reg.benchmarks["pathobench_core_v1"].tasks == FROZEN_PATHOBENCH_CORE_V1
    assert reg.benchmarks["pathobench_core_v1"].status == "frozen"


def test_external_v1_membership_unchanged() -> None:
    reg = _load_real_registry()
    assert reg.benchmarks["external_v1"].tasks == FROZEN_EXTERNAL_V1
    assert reg.benchmarks["external_v1"].status == "frozen"


def test_surgen_tasks_resolve_to_one_dataset_representation() -> None:
    reg = _load_real_registry()
    surgen_tasks = [
        "pathobench_surgen_os",
        "pathobench_surgen_died_within_5_years",
        "pathobench_surgen_braf",
        "pathobench_surgen_mmr",
        "pathobench_surgen_ras",
    ]
    for task_id in surgen_tasks:
        task = reg.tasks[task_id]
        assert task.train_datasets == ("surgen_sr386",)
        assert task.test_datasets == ()
    # All five share exactly one dataset_id -> one representation cache.
    assert {reg.tasks[t].train_datasets for t in surgen_tasks} == {("surgen_sr386",)}


def test_mut_het_rcc_tasks_reuse_one_representation() -> None:
    reg = _load_real_registry()
    mut_het_rcc_tasks = [
        "pathobench_mut_het_rcc_pbrm1",  # core
        "pathobench_mut_het_rcc_bap1",  # extended
        "pathobench_mut_het_rcc_setd2",  # extended
    ]
    for task_id in mut_het_rcc_tasks:
        assert reg.tasks[task_id].train_datasets == ("mut_het_rcc",)


def test_valentino_tasks_reuse_one_representation() -> None:
    reg = _load_real_registry()
    valentino_tasks = [
        "pathobench_valentino_msi",  # core
        "pathobench_valentino_os",  # core, survival
        "pathobench_valentino_molecular_subtype",  # extended
        "pathobench_valentino_pfs",  # extended, survival
    ]
    for task_id in valentino_tasks:
        assert reg.tasks[task_id].train_datasets == ("valentino",)


def test_valentino_survival_tasks_never_use_classification_protocol() -> None:
    reg = _load_real_registry()
    for task_id in ("pathobench_valentino_os", "pathobench_valentino_pfs"):
        task = reg.tasks[task_id]
        assert task.task_type == "survival"
        assert task.evaluation_protocol == "survival_NOT_READY"
        assert task.survival_event_field is not None
        assert task.survival_time_field is not None


def test_surgen_os_is_survival_and_not_ready() -> None:
    reg = _load_real_registry()
    task = reg.tasks["pathobench_surgen_os"]
    assert task.task_type == "survival"
    assert task.evaluation_protocol == "survival_NOT_READY"


def test_partial_unverified_datasets_are_not_marked_ready() -> None:
    """PARTIAL/UNVERIFIED datasets referenced by extended tasks (surgen_sr386
    CZI, valentino_braf_missoni CZI) must still declare non-'available'
    dataset-level availability in datasets.toml -- a task being registered
    for bookkeeping must never flip its backing dataset to READY."""
    reg = _load_real_registry()
    for dataset_id in ("surgen_sr386", "valentino_braf_missoni"):
        dataset = reg.datasets[dataset_id]
        assert dataset.availability != "available", (
            f"{dataset_id} must remain non-'available' (CZI unsupported) "
            "even though tasks reference it for documentation purposes"
        )


CPTAC_EXT_DATASET_IDS = ("cptac_ccrcc", "cptac_gbm", "cptac_hnsc", "cptac_ov", "cptac_pda", "cptac_ucec")


def test_dhmc_and_panda_datasets_have_no_registered_tasks() -> None:
    """DHMC LUAD/CCRCC and PANDA have only PARTIAL/UNVERIFIED mapping evidence (docs/wsi_dataset_catalog.md); per the
    documentation-only registration policy, no task in tasks.toml may reference them yet. (The CPTAC extended DICOM
    cohorts left this list on 2026-10-20: mapping VERIFIED 2026-10-02, see the next test.)"""
    reg = _load_real_registry()
    unready_dataset_ids = {"dhmc_luad", "dhmc_ccrcc", "panda"}
    # These dataset_ids must exist (declared) ...
    for dataset_id in unready_dataset_ids:
        assert dataset_id in reg.datasets
    # ... but must not be referenced by any registered task.
    referenced = set()
    for task in reg.tasks.values():
        referenced |= set(task.train_datasets) | set(task.test_datasets)
    leaked = unready_dataset_ids & referenced
    assert not leaked, f"unverified datasets must not be referenced by any task yet: {leaked}"


def test_cptac_ext_tasks_are_registered_extended_and_outside_every_frozen_benchmark() -> None:
    """CPTAC_EXT (mapping VERIFIED 2026-10-02): 19 EXTENDED task rows, registered 2026-10-20 for the extension group `cptac_ext`."""
    reg = _load_real_registry()
    for dataset_id in CPTAC_EXT_DATASET_IDS:
        assert dataset_id in reg.datasets
    cptac_tasks = {tid: t for tid, t in reg.tasks.items() if set(t.train_datasets) & set(CPTAC_EXT_DATASET_IDS)}
    assert len(cptac_tasks) == 19 and all(tid.startswith("pathobench_cptac_") for tid in cptac_tasks)
    assert {ds for t in cptac_tasks.values() for ds in t.train_datasets} == set(CPTAC_EXT_DATASET_IDS)
    for bench_id, bench in reg.benchmarks.items():
        overlap = set(bench.tasks) & set(cptac_tasks)
        assert not overlap, f"CPTAC_EXT tasks leaked into {bench_id}: {overlap}"
    # the frozen memberships are unchanged
    assert tuple(reg.benchmarks["pathobench_core_v1"].tasks) == FROZEN_PATHOBENCH_CORE_V1
    assert tuple(reg.benchmarks["external_v1"].tasks) == FROZEN_EXTERNAL_V1


def test_non_pathobench_auxiliary_datasets_have_no_registered_tasks() -> None:
    """multiscanner and comet are NON_PATHOBENCH/AUXILIARY (docs/wsi_dataset_catalog.md)
    and must never enter a PathoBench benchmark without an explicit protocol
    override -- concretely, no task may reference them and neither may appear
    in any benchmark manifest."""
    reg = _load_real_registry()
    for dataset_id in ("multiscanner", "comet"):
        assert dataset_id in reg.datasets
    referenced = set()
    for task in reg.tasks.values():
        referenced |= set(task.train_datasets) | set(task.test_datasets)
    assert "multiscanner" not in referenced
    assert "comet" not in referenced
    for benchmark in reg.benchmarks.values():
        for task_id in benchmark.tasks:
            task = reg.tasks[task_id]
            assert "multiscanner" not in task.train_datasets
            assert "comet" not in task.train_datasets
