# WSI Artifact Layout (canonical, logical)

Filesystem/artifact-organization contract for `$EAF_WSI_ROOT`. This document is
**logical**, not a migration: it names the directories the existing
`StoreLayout` / `metadata_registry.py` conventions already use (or already
resolve to), and states which pieces are physically frozen vs. which remain
resolved dynamically through the registry. Nothing described here required a
physical migration of existing TCGA/CPTAC caches or training-run directories.

Frozen EAF stack (2026-09-25):
- Tile-EAF: `src02_keep15` (teacher CONCH v1.5, source_layer=2, keep_ratio=0.15)
- WSI-EAF: `src01_keep15` (teacher TITAN, source_layer=1, keep_ratio=0.15)

Both trained on HISTAI only. Selection used exclusively the pre-downstream
HISTAI validation loss recorded by the training scripts themselves
(`downstream_results_used = false` is enforced in
`metadata_registry.resolve_eaf_final`). `src00_keep15` is an inferior
historical candidate (val_loss=0.0271 vs. 0.0196) and is explicitly rejected by
`verify_eaf_final_checkpoint_hashes`.

**`checkpoints/frozen/` scope note (2026-09-25):** `checkpoints/frozen/conch15_titan/`
contains ONLY the two selected main checkpoints above (Tile-EAF `src02_keep15`,
WSI-EAF `src01_keep15`) as symlinks with `provenance.json` sidecars -- it is not,
and is not intended to be, the full experimental checkpoint inventory. Every
other trained variant (e.g. tile_eaf `src00_keep10`/`src01_keep20`/`src02_keep10`/
`src02_keep20`/`src03_keep10`/`src03_keep15`, wsi_eaf `src00_keep15`, plus assorted
`latest.pt`/incomplete runs) remains only at its original training-run path under
`checkpoints/{tile_eaf,wsi_eaf}/distillation/<experiment_id>/<variant_id>/seed_<n>/`.
The full inventory, with recovered provenance (source_layer, keep_ratio, seed,
validation metric/value, sha256, and a PRIMARY_FROZEN/ABLATION_CANDIDATE/
TRAINING_ONLY/UNKNOWN classification per checkpoint), is cataloged in
`configs/registry/checkpoints.toml`. That file is purely additive documentation:
it is not read by `metadata_registry.py` and does not affect `resolve_eaf_final`
or any evaluator.

## A. Raw datasets
`$EAF_WSI_ROOT/datasets/downstream/wsi_level/<cache_key>/...` (or the
dataset's declared `raw_path`). HISTAI's own raw root is separate
(`datasets/...histai...`, see `DatasetSpec.resolve_raw_path`). HISTAI is the
EAF pretraining corpus; TCGA/CPTAC/Patho-Bench/THUNDER are downstream
evaluation only and never update EAF weights.

## B. Manifests
`$EAF_WSI_ROOT/manifests/<dataset>/*.csv` -- machine-specific TRIDENT-format
slide lists (column `wsi`, relative to `--wsi_dir`). Not git-tracked (paths
are host-specific); `$EAF_WSI_ROOT` lives outside the git repository so this
never becomes git-visible. Canonicalized 2026-09-25 from
`scratch/manifests/` (see task 6 mapping in the PR/report); originals kept in
`scratch/` for reversibility, not deleted.

## C. Preprocessing / tessellation caches
`$EAF_WSI_ROOT/datasets/downstream/wsi_level/<cache_key>/artifacts/trident/`
(TRIDENT coords + patch artifacts). Existing convention, unchanged.

## D. Tile caches
`$EAF_WSI_ROOT/caches/tile_eaf/<cache_key>/`:
- `conch_v15/<cohort?>/` -- Full-CONCH v1.5 (FF baseline)
- `conch_v15__pruned_src02_keep15/<cohort?>/` -- Tile-EAF (EE/EF condition),
  resolved by `metadata_registry.resolve_legacy_tile_cache_dir`

`<cohort?>` is present only for datasets with a `cache_cohort` (multi-cohort
cache_key, e.g. HISTAI); the four Patho-Bench core_v1 datasets
(bracs_v1, mut_het_rcc_v1, ucla_lung_v1, valentino_v1) each have their own
dedicated `cache_key` with no cohort subdir.

## E. WSI caches
`$EAF_WSI_ROOT/caches/wsi_eaf/<cache_key>/`:
- `titan/<cohort?>/` -- Full-TITAN (materialized)
- WSI-EAF (`src01_keep15`) is **never materialized as its own cache
  directory** -- it is computed live at evaluation time from the Tile-EAF (D)
  cache plus the hash-verified `eaf_final` checkpoint
  (`evaluate_wsi_downstream.py`). A `titan_eaf_l1_k15` persistent cache is
  intentionally NOT created.

## F. Training runs (mutable, historical provenance)
`$EAF_WSI_ROOT/checkpoints/{tile_eaf,wsi_eaf}/distillation/<experiment_id>/<variant_id>/seed_<n>/{best.pt,latest.pt}`
and the matching `$EAF_WSI_ROOT/results/.../summary.json,run.json`. These
directories are **not** touched, renamed, or deleted by the freezing below --
they remain the mutable, append-only training-run history (including
`src00_keep15`'s checkpoint, which is a rejected candidate, not deleted).

## G. Frozen checkpoints (immutable production/paper artifacts)
`$EAF_WSI_ROOT/checkpoints/frozen/conch15_titan/{tile_eaf/src02_keep15,wsi_eaf/src01_keep15}/best.pt`
-- symlinks (same filesystem) into the training-run files in section F, plus
a `provenance.json` sidecar per checkpoint (role, variant_id, teacher,
training_dataset, source_layer, keep_ratio, checkpoint_sha256,
original_checkpoint_path, frozen_checkpoint_path, selection_dataset,
selection_metric, selection_value, frozen_at, git_commit_if_recoverable).
`configs/registry/representations.toml`'s `src01_keep15`/`eaf_final` entries
resolve `tile_eaf_checkpoint`/`wsi_eaf_checkpoint` through these frozen paths
first; the original training-run path is retained as
`*_checkpoint_original` metadata, not deleted.

## H. Downstream evaluation outputs
`results/wsi_evaluation/<evaluator>/<benchmark>/<representation_id>/<task_id>/`
where `<evaluator>` is `strict_linear_probe` (primary) or `eagle_fig2_mlp`
(secondary), and `<representation_id>` is the stable, originally-requested
representation id (e.g. `eaf_final` or `full_tile__full_wsi`), not an
internally-resolved concrete checkpoint variant. This representation-level
segment was added to fix a namespace collision where dispatching a second
representation for the same evaluator/benchmark/task silently overwrote the
first representation's `result.json`/`run_provenance.json`. New runs always
land in the namespaced layout. UPDATE 2026-10-10: the existing
`strict_linear_probe/`, `eagle_fig2_mlp/` and `releases/external_v1_eaf_final_v1`
trees (C=1 + scaler probe, legacy 512 geometry) were deleted and superseded by
`tcga_cptac_external/external_v1_paper/20261010T092920Z__full_vs_eaf_keep15`
(fixed Patho-Bench probe; geometry=mixed); their key numbers are archived in
`results/wsi_evaluation/_superseded_key_numbers/`. The current Full-vs-EAF
benchmark runs live under `results/wsi_evaluation/{pathobench_panel,pathobench_extension,tcga_classification,tcga_survival,tcga_cptac_external,hest_spatial}/`.

## Notes
- Legacy caches (TCGA/CPTAC) are resolved through the registry's existing
  `resolve_legacy_tile_cache_dir` / `resolve_legacy_teacher_cache_dir`
  aliases, not physically migrated to any new tree.
- Readiness is reported as `VALID_REUSABLE` (materialized) / `MISSING`, with
  WSI-EAF's live-computability signalled via detail text
  ("COMPUTABLE (not materialized)") on `F_eaf_wsi_live` in
  `scripts/evaluation/audit_compute_inventory.py` -- see that module's
  docstring for the full semantics.
