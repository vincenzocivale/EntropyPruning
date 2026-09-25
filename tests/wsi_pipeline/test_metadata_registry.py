"""Unit tests for src/wsi_pipeline/metadata_registry.py.

No GPU, no real WSIs, no mutation of production data: everything here uses
either tmp_path-scoped fixture registries or read-only loads of the
committed configs/registry/*.toml files.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.data.wsi.layout import StoreLayout
from src.wsi_pipeline import metadata_registry as mr

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_REGISTRY_DIR = REPO_ROOT / "configs" / "registry"


# --------------------------------------------------------------------------
# Fixture registry (isolated, disposable)
# --------------------------------------------------------------------------


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


@pytest.fixture
def fixture_registry_dir(tmp_path: Path) -> Path:
    reg = tmp_path / "registry"
    reg.mkdir()
    _write(
        reg / "datasets.toml",
        """
version = 1

[datasets.ds_train]
source_family = "fake"
role = "downstream"
raw_path = "datasets/ds_train"
raw_format = "svs"
cancer_type = "X"
availability = "available"
cache_key = "ck1"
cache_cohort = "DS-TRAIN"
labels_path = "datasets/ds_train/labels"

[datasets.ds_test]
source_family = "fake"
role = "downstream"
raw_path = "datasets/ds_test"
raw_format = "svs"
cancer_type = "X"
availability = "available"
cache_key = "ck1"
cache_cohort = "DS-TEST"
labels_path = "datasets/ds_test/labels"
""",
    )
    _write(
        reg / "tasks.toml",
        """
version = 1

[tasks.ext_ok]
benchmark_family = "external"
task_type = "binary_classification"
evaluation_protocol = "eagle_fig2_external"
train_datasets = ["ds_train"]
test_datasets = ["ds_test"]
canonical_target = "fake_mutation"
raw_target_columns = { ds_train = "fake_mutation", ds_test = "Fake_Mutation" }
case_grouping = "patient"
metrics = ["auroc"]

[tasks.surv_ok]
benchmark_family = "pathobench"
task_type = "survival"
evaluation_protocol = "survival_NOT_READY"
train_datasets = ["ds_train"]
test_datasets = []
canonical_target = "os_fake"
raw_target_columns = { ds_train = "OS_FAKE" }
case_grouping = "patient"
survival_event_field = "OS_FAKE_event"
survival_time_field = "OS_FAKE_days"
metrics = ["cindex"]

[tasks.surv_bad]
benchmark_family = "pathobench"
task_type = "survival"
evaluation_protocol = "linear_probe_kfold"
train_datasets = ["ds_train"]
test_datasets = []
canonical_target = "os_bad"
raw_target_columns = { ds_train = "OS_BAD" }
case_grouping = "patient"
metrics = ["cindex"]

[tasks.ext_same_cohort]
benchmark_family = "external"
task_type = "binary_classification"
evaluation_protocol = "eagle_fig2_external"
train_datasets = ["ds_train"]
test_datasets = ["ds_train"]
canonical_target = "bad"
raw_target_columns = { ds_train = "bad" }
case_grouping = "patient"
metrics = ["auroc"]
""",
    )
    _write(
        reg / "benchmarks.toml",
        """
version = 1

[benchmarks.bench_ok]
family = "external"
status = "frozen"
description = "test"
frozen_at = "2026-01-01"
tasks = ["ext_ok"]

[benchmarks.bench_bad_ref]
family = "external"
status = "frozen"
description = "test"
frozen_at = "2026-01-01"
tasks = ["ext_ok", "does_not_exist"]
""",
    )
    _write(
        reg / "representations.toml",
        """
version = 1

[representations.full_tile__full_wsi]
condition = "FF"

[representations.cand_a]
condition = "EE"
wsi_eaf_checkpoint = "checkpoints/cand_a/best.pt"
wsi_eaf_variant_id = "cand_a"
tile_eaf_checkpoint = "checkpoints/tile_cand/best.pt"
tile_eaf_variant_id = "tile_cand"
tile_backbone = "conch_v15"

[representations.bad_fe]
condition = "FE"

[representations.dangling_alias]
condition = "EE"
alias_of = "not_a_real_representation"
""",
    )
    return reg


# --------------------------------------------------------------------------
# Dataset / task registry loading
# --------------------------------------------------------------------------


def test_load_datasets(fixture_registry_dir: Path) -> None:
    datasets = mr.load_datasets(fixture_registry_dir)
    assert set(datasets) == {"ds_train", "ds_test"}
    assert datasets["ds_train"].cache_key == "ck1"


def test_load_tasks(fixture_registry_dir: Path) -> None:
    tasks = mr.load_tasks(fixture_registry_dir)
    assert "ext_ok" in tasks
    assert tasks["ext_ok"].train_datasets == ("ds_train",)
    assert tasks["surv_ok"].task_type == "survival"


def test_target_alias_normalization() -> None:
    assert mr.canonical_task_name("EGFR_mutation") == mr.canonical_task_name("egfr_mutation")
    assert mr.canonical_task_name("MSI_H") == mr.canonical_task_name("msi_status")
    assert mr.canonical_task_name("totally_unknown_key") == "totally_unknown_key"


def test_survival_task_validation_requires_event_time(fixture_registry_dir: Path) -> None:
    datasets = mr.load_datasets(fixture_registry_dir)
    tasks = mr.load_tasks(fixture_registry_dir)
    errors = mr.validate_tasks(tasks, datasets)
    assert any("surv_bad" in e for e in errors)


def test_rejects_survival_as_classification(fixture_registry_dir: Path) -> None:
    datasets = mr.load_datasets(fixture_registry_dir)
    tasks = mr.load_tasks(fixture_registry_dir)
    errors = mr.validate_tasks(tasks, datasets)
    assert any("must not use a classification evaluation_protocol" in e for e in errors)


def test_external_task_requires_disjoint_cohorts(fixture_registry_dir: Path) -> None:
    datasets = mr.load_datasets(fixture_registry_dir)
    tasks = mr.load_tasks(fixture_registry_dir)
    errors = mr.validate_tasks(tasks, datasets)
    assert any("ext_same_cohort" in e and "disjoint" in e for e in errors)


def test_rejects_unknown_task_id_reference(fixture_registry_dir: Path) -> None:
    tasks = mr.load_tasks(fixture_registry_dir)
    benchmarks = mr.load_benchmarks(fixture_registry_dir)
    errors = mr.validate_benchmarks(benchmarks, tasks)
    assert any("bench_bad_ref" in e and "does_not_exist" in e for e in errors)


def test_benchmark_manifest_validates_clean_manifest(fixture_registry_dir: Path) -> None:
    tasks = mr.load_tasks(fixture_registry_dir)
    benchmarks = mr.load_benchmarks(fixture_registry_dir)
    errors = mr.validate_benchmarks({"bench_ok": benchmarks["bench_ok"]}, tasks)
    assert errors == []


# --------------------------------------------------------------------------
# Representation registry / eaf_final / legacy cache resolution
# --------------------------------------------------------------------------


def test_load_representations(fixture_registry_dir: Path) -> None:
    reps = mr.load_representations(fixture_registry_dir)
    assert reps["full_tile__full_wsi"].condition == "FF"
    assert reps["cand_a"].wsi_eaf_variant_id == "cand_a"


def test_fe_representation_requires_validity_flag(fixture_registry_dir: Path) -> None:
    reps = mr.load_representations(fixture_registry_dir)
    errors = mr.validate_representations(reps)
    assert any("bad_fe" in e and "fe_validity" in e for e in errors)


def test_dangling_alias_rejected(fixture_registry_dir: Path) -> None:
    reps = mr.load_representations(fixture_registry_dir)
    errors = mr.validate_representations(reps)
    assert any("dangling_alias" in e for e in errors)


def test_eaf_final_unresolved_without_explicit_entry(fixture_registry_dir: Path) -> None:
    reps = mr.load_representations(fixture_registry_dir)
    assert mr.resolve_eaf_final(reps) is None


def test_eaf_final_raises_if_declared_without_provenance(fixture_registry_dir: Path) -> None:
    reps = dict(mr.load_representations(fixture_registry_dir))
    reps["eaf_final"] = mr.RepresentationSpec(representation_id="eaf_final", condition="EE", alias_of="cand_a")
    with pytest.raises(ValueError):
        mr.resolve_eaf_final(reps)


def test_eaf_final_resolves_with_full_provenance(fixture_registry_dir: Path) -> None:
    reps = dict(mr.load_representations(fixture_registry_dir))
    reps["eaf_final"] = mr.RepresentationSpec(
        representation_id="eaf_final", condition="EE", alias_of="cand_a",
        selection_criterion="fake HISTAI validation metric",
        selection_provenance="results/fake.json",
        downstream_results_used=False,
    )
    assert mr.resolve_eaf_final(reps) == "cand_a"


def test_eaf_final_raises_if_downstream_results_used_true(fixture_registry_dir: Path) -> None:
    reps = dict(mr.load_representations(fixture_registry_dir))
    reps["eaf_final"] = mr.RepresentationSpec(
        representation_id="eaf_final", condition="EE", alias_of="cand_a",
        selection_criterion="fake criterion", selection_provenance="results/fake.json",
        downstream_results_used=True,
    )
    with pytest.raises(ValueError):
        mr.resolve_eaf_final(reps)


def test_candidate_checkpoint_resolution(fixture_registry_dir: Path, tmp_path: Path) -> None:
    reps = mr.load_representations(fixture_registry_dir)
    layout = StoreLayout.from_root(tmp_path)
    resolved = reps["cand_a"].resolve_wsi_checkpoint(layout)
    assert resolved == tmp_path / "checkpoints/cand_a/best.pt"


def test_legacy_cache_path_resolution(fixture_registry_dir: Path, tmp_path: Path) -> None:
    datasets = mr.load_datasets(fixture_registry_dir)
    reps = mr.load_representations(fixture_registry_dir)
    layout = StoreLayout.from_root(tmp_path)

    baseline_dir = mr.resolve_legacy_teacher_cache_dir(layout, datasets["ds_train"], reps["full_tile__full_wsi"])
    assert baseline_dir == tmp_path / "caches/wsi_eaf/ck1/titan/DS-TRAIN"

    eaf_dir = mr.resolve_legacy_teacher_cache_dir(layout, datasets["ds_train"], reps["cand_a"])
    assert eaf_dir == tmp_path / "caches/wsi_eaf/ck1/cand_a/DS-TRAIN"

    tile_dir = mr.resolve_legacy_tile_cache_dir(layout, datasets["ds_train"], reps["cand_a"])
    assert tile_dir == tmp_path / "caches/tile_eaf/ck1/conch_v15__pruned_tile_cand/DS-TRAIN"


# --------------------------------------------------------------------------
# Real committed registry: structural sanity only (no filesystem/GPU deps)
# --------------------------------------------------------------------------


def test_real_registry_loads_and_validates() -> None:
    registry = mr.load_and_validate(REAL_REGISTRY_DIR)
    assert registry.errors == (), registry.errors
    assert "external_v1" in registry.benchmarks
    assert "pathobench_core_v1" in registry.benchmarks
    assert registry.benchmarks["external_v1"].tasks
    assert registry.benchmarks["pathobench_core_v1"].tasks


def test_real_registry_survival_task_is_not_classification() -> None:
    registry = mr.load_and_validate(REAL_REGISTRY_DIR)
    survival_tasks = [t for t in registry.tasks.values() if t.task_type == "survival"]
    assert survival_tasks
    for task in survival_tasks:
        assert task.evaluation_protocol == "survival_NOT_READY"
        assert task.survival_event_field and task.survival_time_field


def test_real_registry_eaf_final_resolved_from_pre_downstream_validation_only() -> None:
    registry = mr.load_and_validate(REAL_REGISTRY_DIR)
    assert "eaf_final" in registry.representations
    final = registry.representations["eaf_final"]
    assert final.downstream_results_used is False
    assert mr.resolve_eaf_final(registry.representations) == "src01_keep15"


def test_real_registry_candidates_are_ee_not_final() -> None:
    registry = mr.load_and_validate(REAL_REGISTRY_DIR)
    for rep_id in ("src00_keep15", "src01_keep15"):
        rep = registry.representations[rep_id]
        assert rep.condition == "EE"
        assert rep.wsi_eaf_checkpoint


# --------------------------------------------------------------------------
# Strict eaf_final checkpoint-hash readiness (Phase 2B, Section 7)
# --------------------------------------------------------------------------


def _write_checkpoint(path: Path, content: bytes) -> str:
    import hashlib

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _make_eaf_final_reps(tmp_path: Path, *, wsi_variant: str, tile_variant: str, corrupt_wsi: bool = False):
    layout = StoreLayout.from_root(tmp_path)
    tile_ckpt_rel = "checkpoints/tile_eaf/src02_keep15/best.pt"
    wsi_ckpt_rel = f"checkpoints/wsi_eaf/{wsi_variant}/best.pt"
    tile_hash = _write_checkpoint(layout.root / tile_ckpt_rel, b"tile-bytes-v1")
    wsi_hash = _write_checkpoint(layout.root / wsi_ckpt_rel, b"wsi-bytes-v1")
    if corrupt_wsi:
        # Registered hash intentionally stale relative to what's on disk now.
        wsi_hash = "0" * 64

    candidate = mr.RepresentationSpec(
        representation_id="cand_final",
        condition="EE",
        tile_eaf_variant_id=tile_variant,
        tile_eaf_checkpoint=tile_ckpt_rel,
        tile_eaf_checkpoint_sha256=tile_hash,
        wsi_eaf_variant_id=wsi_variant,
        wsi_eaf_checkpoint=wsi_ckpt_rel,
        wsi_eaf_checkpoint_sha256=wsi_hash,
    )
    final = mr.RepresentationSpec(
        representation_id="eaf_final", condition="EE", alias_of="cand_final",
        selection_criterion="fake criterion", selection_provenance="results/fake.json",
        downstream_results_used=False,
    )
    return layout, {"cand_final": candidate, "eaf_final": final}


def test_verify_eaf_final_accepts_src01_and_src02(tmp_path: Path) -> None:
    layout, reps = _make_eaf_final_reps(tmp_path, wsi_variant="src01_keep15", tile_variant="src02_keep15")
    assert mr.verify_eaf_final_checkpoint_hashes(layout, reps) == "cand_final"


def test_verify_eaf_final_rejects_src00_wsi_variant(tmp_path: Path) -> None:
    layout, reps = _make_eaf_final_reps(tmp_path, wsi_variant="src00_keep15", tile_variant="src02_keep15")
    with pytest.raises(ValueError, match="src00_keep15"):
        mr.verify_eaf_final_checkpoint_hashes(layout, reps)


def test_verify_eaf_final_rejects_wrong_tile_variant(tmp_path: Path) -> None:
    layout, reps = _make_eaf_final_reps(tmp_path, wsi_variant="src01_keep15", tile_variant="src03_keep15")
    with pytest.raises(ValueError, match="tile_eaf_variant_id"):
        mr.verify_eaf_final_checkpoint_hashes(layout, reps)


def test_verify_eaf_final_rejects_checkpoint_hash_mismatch(tmp_path: Path) -> None:
    layout, reps = _make_eaf_final_reps(
        tmp_path, wsi_variant="src01_keep15", tile_variant="src02_keep15", corrupt_wsi=True
    )
    with pytest.raises(ValueError, match="MISMATCH"):
        mr.verify_eaf_final_checkpoint_hashes(layout, reps)


def test_verify_eaf_final_rejects_missing_checkpoint_file(tmp_path: Path) -> None:
    layout, reps = _make_eaf_final_reps(tmp_path, wsi_variant="src01_keep15", tile_variant="src02_keep15")
    (layout.root / reps["cand_final"].wsi_eaf_checkpoint).unlink()
    with pytest.raises(ValueError, match="does not resolve on disk"):
        mr.verify_eaf_final_checkpoint_hashes(layout, reps)


def test_verify_eaf_final_raises_when_unresolved(tmp_path: Path) -> None:
    layout = StoreLayout.from_root(tmp_path)
    with pytest.raises(ValueError, match="unresolved"):
        mr.verify_eaf_final_checkpoint_hashes(layout, {})


def test_real_registry_eaf_final_wsi_variant_is_src01(tmp_path: Path) -> None:
    """Guards the frozen scientific contract directly against the live
    registry: whatever eaf_final resolves to today must declare
    wsi_eaf_variant_id == 'src01_keep15' and tile_eaf_variant_id ==
    'src02_keep15' (this test does not touch checkpoint bytes on disk)."""
    registry = mr.load_and_validate(REAL_REGISTRY_DIR)
    resolved_id = mr.resolve_eaf_final(registry.representations)
    rep = registry.representations[resolved_id]
    assert rep.wsi_eaf_variant_id == "src01_keep15"
    assert rep.tile_eaf_variant_id == "src02_keep15"


def test_real_registry_eaf_final_resolves_through_frozen_checkpoint_path() -> None:
    """Task 4 (artifact-layout stabilization pass): eaf_final's checkpoint
    fields must point at the canonical checkpoints/frozen/... location, not
    directly at the mutable training-run directory, while the original
    training-run path is preserved as *_original provenance metadata (not
    deleted). Skips if $EAF_WSI_ROOT isn't set up on this machine."""
    import os

    root = os.environ.get("EAF_WSI_ROOT")
    if not root:
        pytest.skip("EAF_WSI_ROOT not set")
    registry = mr.load_and_validate(REAL_REGISTRY_DIR)
    resolved_id = mr.resolve_eaf_final(registry.representations)
    rep = registry.representations[resolved_id]
    assert rep.tile_eaf_checkpoint.startswith("checkpoints/frozen/")
    assert rep.wsi_eaf_checkpoint.startswith("checkpoints/frozen/")
    assert rep.tile_eaf_checkpoint_original == (
        "checkpoints/tile_eaf/distillation/tile_joint_source_keep_conch15/src02_keep15/seed_42/best.pt"
    )
    assert rep.wsi_eaf_checkpoint_original == (
        "checkpoints/wsi_eaf/distillation/wsi_joint_source_keep_conch15_titan/src01_keep15/seed_42/best.pt"
    )
    layout = StoreLayout.from_root(Path(root))
    if not (layout.root / rep.tile_eaf_checkpoint).exists():
        pytest.skip("frozen checkpoints not materialized on this machine")
    assert mr.verify_eaf_final_checkpoint_hashes(layout, registry.representations) == resolved_id
