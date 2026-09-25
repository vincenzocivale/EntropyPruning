"""Unit tests for run_benchmark.py's multi-root external dispatch (Phase 2B).

Exercises _external_dispatch_command directly on synthetic plan dicts (no
real filesystem/cache dependency) to lock in: (1) TCGA/CPTAC cohorts under
distinct physical roots are dispatched via --cohort-root, not
BLOCKED_MULTI_ROOT; (2) WSI-cache and tile-cache overrides go to separate
flags (--cohort-root vs --tile-cohort-root) and never collide.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "run_benchmark.py"
spec = importlib.util.spec_from_file_location("run_benchmark", MODULE_PATH)
run_benchmark = importlib.util.module_from_spec(spec)
sys.modules["run_benchmark"] = run_benchmark
spec.loader.exec_module(run_benchmark)  # type: ignore[union-attr]


class _FakeLayout:
    caches = Path("/data/caches")


FAKE_LAYOUT = _FakeLayout()


def _synthetic_task(train_ds: str, test_ds: str, wsi_a: str, wsi_b: str, tile_a: str, tile_b: str) -> dict:
    return {
        "task_id": "t1",
        "canonical_target": "biomarker",
        "train_datasets": [train_ds],
        "test_datasets": [test_ds],
        "cache_paths": {
            train_ds: {"wsi_representation_dir": wsi_a, "tile_cache_dir": tile_a},
            test_ds: {"wsi_representation_dir": wsi_b, "tile_cache_dir": tile_b},
        },
    }


def test_distinct_physical_roots_dispatch_via_cohort_root_not_blocked() -> None:
    task = _synthetic_task(
        "tcga_x", "cptac_x",
        wsi_a="/data/caches/wsi_eaf/tcga_v1/src01_keep15/TCGA-X",
        wsi_b="/data/caches/wsi_eaf/cptac_v1/src01_keep15/CPTAC-X",
        tile_a="/data/caches/tile_eaf/tcga_v1/conch_v15__pruned_src02_keep15/TCGA-X",
        tile_b="/data/caches/tile_eaf/cptac_v1/conch_v15__pruned_src02_keep15/CPTAC-X",
    )
    result = run_benchmark._external_dispatch_command(layout=FAKE_LAYOUT, task=task, representation_id="src01_keep15")
    assert result["status"] == "READY_TO_DISPATCH"
    argv = result["argv"]
    assert "--cohort-root" in argv
    assert "TCGA-X=/data/caches/wsi_eaf/tcga_v1/src01_keep15/TCGA-X" in argv
    assert "CPTAC-X=/data/caches/wsi_eaf/cptac_v1/src01_keep15/CPTAC-X" in argv


def test_wsi_and_tile_overrides_go_to_separate_disjoint_flags() -> None:
    task = _synthetic_task(
        "tcga_x", "cptac_x",
        wsi_a="/data/caches/wsi_eaf/tcga_v1/src01_keep15/TCGA-X",
        wsi_b="/data/caches/wsi_eaf/cptac_v1/src01_keep15/CPTAC-X",
        tile_a="/data/caches/tile_eaf/tcga_v1/conch_v15__pruned_src02_keep15/TCGA-X",
        tile_b="/data/caches/tile_eaf/cptac_v1/conch_v15__pruned_src02_keep15/CPTAC-X",
    )
    result = run_benchmark._external_dispatch_command(layout=FAKE_LAYOUT, task=task, representation_id="src01_keep15")
    argv = result["argv"]
    cohort_root_values = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--cohort-root"]
    tile_cohort_root_values = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--tile-cohort-root"]
    assert set(cohort_root_values) == {
        "TCGA-X=/data/caches/wsi_eaf/tcga_v1/src01_keep15/TCGA-X",
        "CPTAC-X=/data/caches/wsi_eaf/cptac_v1/src01_keep15/CPTAC-X",
    }
    assert set(tile_cohort_root_values) == {
        "TCGA-X=/data/caches/tile_eaf/tcga_v1/conch_v15__pruned_src02_keep15/TCGA-X",
        "CPTAC-X=/data/caches/tile_eaf/cptac_v1/conch_v15__pruned_src02_keep15/CPTAC-X",
    }
    assert not (set(cohort_root_values) & set(tile_cohort_root_values))  # no collision


def test_full_tile_full_wsi_representation_has_no_tile_cohort_root() -> None:
    task = _synthetic_task(
        "tcga_x", "cptac_x",
        wsi_a="/data/caches/wsi_eaf/tcga_v1/titan/TCGA-X",
        wsi_b="/data/caches/wsi_eaf/cptac_v1/titan/CPTAC-X",
        tile_a="", tile_b="",
    )
    result = run_benchmark._external_dispatch_command(layout=FAKE_LAYOUT, task=task, representation_id="full_tile__full_wsi")
    assert "--tile-cohort-root" not in result["argv"]


def test_train_and_test_cohorts_correctly_split() -> None:
    task = _synthetic_task(
        "tcga_x", "cptac_x",
        wsi_a="/data/caches/wsi_eaf/tcga_v1/titan/TCGA-X",
        wsi_b="/data/caches/wsi_eaf/cptac_v1/titan/CPTAC-X",
        tile_a="", tile_b="",
    )
    result = run_benchmark._external_dispatch_command(layout=FAKE_LAYOUT, task=task, representation_id="full_tile__full_wsi")
    argv = result["argv"]
    train_idx = argv.index("--train-cohort")
    test_idx = argv.index("--test-cohort")
    assert argv[train_idx + 1] == "TCGA-X"
    assert argv[test_idx + 1] == "CPTAC-X"
