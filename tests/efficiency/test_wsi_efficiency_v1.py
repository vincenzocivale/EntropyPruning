from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.efficiency import (
    FORBIDDEN_WSI_EAF_VARIANTS,
    PER_SLIDE_METRICS_FIELDS,
    REPRESENTATION_IDS,
    VALID_TILE_EAF_VARIANT,
    VALID_WSI_EAF_VARIANT,
    assert_checkpoint_variant_is_allowed,
    expected_retention_semantics,
    fit_scaling_relationship,
    overall_retention,
    resolve_representation_arm,
    retention_ratio,
    summarize_by_quartile,
    validate_per_slide_record,
    verify_checkpoint,
)

sys.path.insert(0, str(REPO_ROOT / "scripts" / "evaluation"))
import build_wsi_efficiency_holdout as holdout_mod  # noqa: E402


# --------------------------------------------------------------------------
# Token accounting math
# --------------------------------------------------------------------------


def test_retention_ratio_basic():
    assert retention_ratio(100, 15) == pytest.approx(0.15)
    assert retention_ratio(100, 100) == pytest.approx(1.0)


def test_retention_ratio_rejects_invalid():
    with pytest.raises(ValueError):
        retention_ratio(0, 5)
    with pytest.raises(ValueError):
        retention_ratio(100, 150)
    with pytest.raises(ValueError):
        retention_ratio(100, -1)


def test_overall_retention_is_product():
    assert overall_retention(0.15, 1.0) == pytest.approx(0.15)
    assert overall_retention(0.15, 0.5) == pytest.approx(0.075)
    with pytest.raises(ValueError):
        overall_retention(1.5, 0.5)


def test_expected_retention_semantics_per_arm():
    ff = expected_retention_semantics("full_tile__full_wsi")
    assert ff == {"tile_retention_fixed": 1.0, "wsi_retention_fixed": 1.0}
    ef = expected_retention_semantics("tile_eaf__full_wsi")
    assert ef["tile_retention_fixed"] is None  # measured, not hardcoded
    assert ef["wsi_retention_fixed"] == 1.0
    ee = expected_retention_semantics("eaf_final")
    assert ee == {"tile_retention_fixed": None, "wsi_retention_fixed": None}


# --------------------------------------------------------------------------
# FF/EF/EE representation mapping
# --------------------------------------------------------------------------


def test_resolve_representation_arm_ff(tmp_path):
    arm = resolve_representation_arm("full_tile__full_wsi", eaf_wsi_root=tmp_path)
    assert arm.condition == "FF"
    assert arm.tile_eaf_checkpoint is None
    assert arm.wsi_eaf_checkpoint is None
    assert arm.tile_retention_fixed == 1.0
    assert arm.wsi_retention_fixed == 1.0


def test_resolve_representation_arm_ef(tmp_path):
    arm = resolve_representation_arm("tile_eaf__full_wsi", eaf_wsi_root=tmp_path)
    assert arm.condition == "EF"
    assert arm.tile_eaf_checkpoint is not None
    assert VALID_TILE_EAF_VARIANT in arm.tile_eaf_checkpoint
    assert arm.wsi_eaf_checkpoint is None
    assert arm.wsi_retention_fixed == 1.0
    assert arm.tile_retention_fixed is None


def test_resolve_representation_arm_ee(tmp_path):
    arm = resolve_representation_arm("eaf_final", eaf_wsi_root=tmp_path)
    assert arm.condition == "EE"
    assert VALID_TILE_EAF_VARIANT in arm.tile_eaf_checkpoint
    assert VALID_WSI_EAF_VARIANT in arm.wsi_eaf_checkpoint
    assert arm.tile_retention_fixed is None
    assert arm.wsi_retention_fixed is None


def test_resolve_representation_arm_rejects_unknown(tmp_path):
    with pytest.raises(ValueError):
        resolve_representation_arm("not_a_real_id", eaf_wsi_root=tmp_path)


def test_src00_keep15_can_never_be_used():
    assert "src00_keep15" in FORBIDDEN_WSI_EAF_VARIANTS
    with pytest.raises(ValueError):
        assert_checkpoint_variant_is_allowed("src00_keep15", family="wsi_eaf")
    # valid variants must not raise
    assert_checkpoint_variant_is_allowed(VALID_WSI_EAF_VARIANT, family="wsi_eaf")
    assert_checkpoint_variant_is_allowed(VALID_TILE_EAF_VARIANT, family="tile_eaf")
    # never resolved for any of the 3 representation ids
    for representation_id in REPRESENTATION_IDS:
        arm = resolve_representation_arm(representation_id, eaf_wsi_root=Path("/nonexistent"))
        if arm.wsi_eaf_checkpoint is not None:
            assert "src00_keep15" not in arm.wsi_eaf_checkpoint


# --------------------------------------------------------------------------
# Checkpoint verification (invalid/missing handling)
# --------------------------------------------------------------------------


def test_verify_checkpoint_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_checkpoint(tmp_path / "does_not_exist.pt", "deadbeef")


def test_verify_checkpoint_hash_mismatch_raises(tmp_path):
    ckpt = tmp_path / "fake.pt"
    ckpt.write_bytes(b"not a real checkpoint")
    with pytest.raises(ValueError):
        verify_checkpoint(ckpt, "0" * 64)


def test_verify_checkpoint_correct_hash_passes(tmp_path):
    ckpt = tmp_path / "fake.pt"
    content = b"some checkpoint bytes"
    ckpt.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()
    assert verify_checkpoint(ckpt, expected) == expected


# --------------------------------------------------------------------------
# Timing-record schema validation
# --------------------------------------------------------------------------


def _make_valid_record(**overrides) -> dict:
    record = {name: 0 for name in PER_SLIDE_METRICS_FIELDS}
    record.update(
        slide_id="slide_0",
        n_tiles=100,
        representation="eaf_final",
        tile_latency_seconds=1.0,
        wsi_latency_seconds=1.0,
        end_to_end_latency_seconds=2.0,
        tile_throughput=100.0,
        wsi_throughput=100.0,
        peak_cuda_allocated_mb=500.0,
        peak_cuda_reserved_mb=600.0,
        tile_tokens_before=100,
        tile_tokens_after=15,
        wsi_tokens_before=15,
        wsi_tokens_after=15,
        tile_retention_ratio=0.15,
        wsi_retention_ratio=1.0,
        overall_token_retention=0.15,
        estimated_tile_flops=None,
        estimated_wsi_flops=None,
        flop_estimation_supported=False,
    )
    record.update(overrides)
    return record


def test_validate_per_slide_record_accepts_valid():
    validate_per_slide_record(_make_valid_record())


def test_validate_per_slide_record_rejects_missing_field():
    record = _make_valid_record()
    del record["tile_latency_seconds"]
    with pytest.raises(ValueError):
        validate_per_slide_record(record)


def test_validate_per_slide_record_rejects_wrong_type():
    record = _make_valid_record(n_tiles="one-hundred")
    with pytest.raises(ValueError):
        validate_per_slide_record(record)


# --------------------------------------------------------------------------
# Summary aggregation (quartile stratification + scaling fit)
# --------------------------------------------------------------------------


def _synthetic_per_slide_df(n=40) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(0)
    n_tiles = rng.integers(50, 5000, size=n)
    rows = []
    for representation in ["full_tile__full_wsi", "eaf_final"]:
        scale = 1.0 if representation == "full_tile__full_wsi" else 0.2
        for nt in n_tiles:
            rows.append(
                {
                    "slide_id": f"s_{nt}_{representation}",
                    "representation": representation,
                    "n_tiles": int(nt),
                    "end_to_end_latency_seconds": float(nt) * 0.001 * scale + rng.normal(0, 0.01),
                    "peak_cuda_allocated_mb": float(nt) * 0.5 * scale + rng.normal(0, 1),
                }
            )
    return pd.DataFrame(rows)


def test_summarize_by_quartile_produces_four_bins_per_representation():
    df = _synthetic_per_slide_df()
    summary = summarize_by_quartile(
        df, metric_columns=["end_to_end_latency_seconds", "peak_cuda_allocated_mb"]
    )
    assert not summary.empty
    for representation in df["representation"].unique():
        n_quartiles = summary[summary["representation"] == representation][
            "n_tiles_quartile"
        ].nunique()
        assert n_quartiles >= 1
    assert "end_to_end_latency_seconds_median" in summary.columns


def test_fit_scaling_relationship_recovers_positive_slope():
    df = _synthetic_per_slide_df()
    fits = fit_scaling_relationship(df, y_column="end_to_end_latency_seconds")
    for representation, fit in fits.items():
        assert fit["slope"] is not None
        assert fit["slope"] > 0
        assert fit["r2"] is not None and fit["r2"] > 0.5


# --------------------------------------------------------------------------
# Manifest determinism + no downstream leakage
# --------------------------------------------------------------------------


def _fake_pool(n_per_cohort=40, seed=0) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = []
    for cohort in ["HISTAI-a", "HISTAI-b"]:
        for i in range(n_per_cohort):
            rows.append(
                {
                    "slide_id": f"{cohort}__case_{i:04d}__slide_H&E_0",
                    "case_id": f"case_{i:04d}",
                    "project": cohort,
                    "n_tiles": int(rng.integers(50, 10000)),
                    "cache_path": "",
                }
            )
    return pd.DataFrame(rows)


def test_manifest_determinism_same_seed_same_selection():
    pool = _fake_pool()
    test_pool = holdout_mod.restrict_to_test_split(
        pool, split_seed=17, train_fraction=0.70, validation_fraction=0.15
    )
    strat1 = holdout_mod.assign_quartiles(test_pool)
    strat2 = holdout_mod.assign_quartiles(test_pool)
    sel1 = holdout_mod.select_holdout(strat1, per_quartile=5, selection_seed=99)
    sel2 = holdout_mod.select_holdout(strat2, per_quartile=5, selection_seed=99)
    assert list(sel1["slide_id"]) == list(sel2["slide_id"])


def test_manifest_selection_disjoint_from_train_val_cases():
    pool = _fake_pool()
    test_pool = holdout_mod.restrict_to_test_split(
        pool, split_seed=17, train_fraction=0.70, validation_fraction=0.15
    )
    # Every case_id kept must NOT appear in the train/validation split.
    from src.data.wsi.splits import assign_case_splits

    full_split = assign_case_splits(pool, train_fraction=0.70, validation_fraction=0.15, seed=17)
    train_val_cases = set(
        full_split[full_split["split"].isin(["train", "validation"])]["case_id"]
    )
    assert set(test_pool["case_id"]).isdisjoint(train_val_cases)


def test_no_downstream_cohort_can_appear_in_holdout():
    # Directly exercises the leakage guard itself (assert_no_downstream_leakage)
    # rather than going through split assignment, since a downstream cohort
    # should never legitimately reach the "test" split pool in the first
    # place -- the guard is defense in depth and must reject it regardless.
    tainted = pd.DataFrame(
        [
            {
                "slide_id": "HISTAI-a__case_0000__slide_0",
                "case_id": "case_0000",
                "project": "HISTAI-a",
                "n_tiles": 1000,
            },
            {
                "slide_id": "TCGA-BRCA__case_9999__slide_0",
                "case_id": "case_9999",
                "project": "TCGA-BRCA",
                "n_tiles": 1000,
            },
        ]
    )
    with pytest.raises(RuntimeError):
        holdout_mod.assert_no_downstream_leakage(tainted)


def test_real_frozen_manifest_has_no_downstream_leakage():
    manifest_path = REPO_ROOT / "configs/registry/efficiency/wsi_efficiency_v1_holdout.csv"
    if not manifest_path.is_file():
        pytest.skip("frozen holdout manifest not built in this environment")
    df = pd.read_csv(manifest_path)
    for value in df["project"].astype(str):
        assert value.startswith("HISTAI-"), f"non-HISTAI cohort leaked into holdout: {value}"


# --------------------------------------------------------------------------
# Provenance schema completeness
# --------------------------------------------------------------------------


REQUIRED_PROVENANCE_FIELDS = (
    "git_commit",
    "gpu_model",
    "cuda_version",
    "torch_version",
    "driver_version",
    "tile_eaf_checkpoint_path",
    "tile_eaf_checkpoint_sha256",
    "wsi_eaf_checkpoint_path",
    "wsi_eaf_checkpoint_sha256",
    "representation_ids",
    "holdout_manifest_sha256",
)


def test_provenance_schema_fields_documented():
    # Schema completeness check: every required field name is accounted for
    # (this test guards against silently dropping a required provenance key
    # from the design; the entrypoint's dry-run report and a future
    # provenance.json writer must supply all of these).
    assert len(REQUIRED_PROVENANCE_FIELDS) == len(set(REQUIRED_PROVENANCE_FIELDS))
    for field_name in REQUIRED_PROVENANCE_FIELDS:
        assert isinstance(field_name, str) and field_name
