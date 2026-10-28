# WSI Evaluation (canonical)

> **FROZEN MODEL** -- tile = `src02_keep15` (source_layer=2, keep=0.15), WSI
> = `src01_keep15` (source_layer=1, keep=0.15). Selection used ONLY the
> pre-downstream HISTAI `val_loss` (0.019633 vs. src00_keep15's 0.027055) --
> see Section 9.
> **FROZEN PRIMARY COMPARISON** -- FF vs. EE (`eaf_final` = `src01_keep15`).
> **FROZEN BENCHMARKS** -- `external_v1`, `pathobench_core_v1` (task
> membership immutable; see Sections 3-4).

This is the canonical document for evaluating EAF at WSI level. It now
covers Phase 1 (metadata registry), Phase 1.5 (correctness pass:
`eaf_final` resolution, readiness-status semantics, slide identity audit,
representation-pairing validation), and Phase 2A (plumbing: raw-slide
manifests, RAW/LABEL/SPLIT/FF/EE join audit, real `run_benchmark.py
--execute` dispatch, PathoBench fold-semantics dispatch, survival evaluator
interface, result-artifact schema, paired FF-vs-EE comparison tooling,
`--strict` pre-flight). **No large-scale WSI inference, embedding
generation, or benchmark execution has been run as part of any of these
phases** -- they build and verify the plumbing only. See `docs/pipeline.md`
for the upstream training pipeline (Tile-EAF / WSI-EAF) that produces the
checkpoints referenced here.

## 1. Scientific questions

1. Does distilling TITAN's own tile bag (forecaster-guided pruning + LoRA,
   `distill_wsi_titan.py`) preserve downstream discriminative power relative
   to the frozen full model, on cohorts *outside* the HISTAI training corpus?
2. Which TITAN hidden layer should guide that pruning (`source_layer`,
   swept as `src00`/`src01`/...)? This is decided on a HISTAI/EAF
   validation-only criterion, never on TCGA/CPTAC/PathoBench/THUNDER/HEST
   results (see Section 9).

## 2. EAF training vs. downstream evaluation separation

Training (Tile-EAF distillation, WSI-EAF distillation/forecaster sweeps) runs
entirely on `histai_core_v1` (+GTEx+HEST for the tile stage) and is governed
by `configs/experiments/registry.toml` / `src/wsi_pipeline/experiment_registry.py`
(family/stage/experiment_id/variant_id, one run per declared variant).

Downstream evaluation is governed by a *separate* registry layer introduced
in Phase 1: `configs/registry/{datasets,tasks,benchmarks,representations}.toml`
/ `src/wsi_pipeline/metadata_registry.py`. It never trains anything; it only
describes what datasets/tasks/representations exist and how they resolve
onto the existing filesystem.

## 3. `external_v1`

EAGLE-style external generalization: train a downstream model on **TCGA
only**, score it once on an **independent CPTAC cohort**. Reuses
`evaluate_fig2_protocol()` in `scripts/evaluation/evaluate_wsi_downstream.py`
unchanged (5-fold train-pool MLP ensemble, averaged probabilities scored once
on the disjoint external test set -- not within-cohort CV).

| task_id | train | test | target |
|---|---|---|---|
| `external_tcga_cptac_brca_pik3ca` | TCGA-BRCA | CPTAC-BRCA | PIK3CA mutation |
| `external_tcga_cptac_crc_kras` | TCGA-COAD+READ | CPTAC-COAD | KRAS mutation |
| `external_tcga_cptac_crc_msi` | TCGA-COAD+READ | CPTAC-COAD | MSI |
| `external_tcga_cptac_luad_egfr` | TCGA-LUAD | CPTAC-LUAD | EGFR mutation |
| `external_tcga_cptac_luad_stk11` | TCGA-LUAD | CPTAC-LUAD | STK11 mutation |
| `external_tcga_cptac_luad_tp53` | TCGA-LUAD | CPTAC-LUAD | TP53 mutation |

**Exact label/class audit (Phase 1.5, from the actual CSVs on disk, 2026-09-25;
`N` = raw label-row count, not yet patient-deduplicated -- see Section 16b for
the known CPTAC duplicate-row bug inflating these `N`s by the counts listed there):**

| task_id | TCGA cohort(s) | CPTAC cohort | TCGA col | CPTAC col | TCGA N (pos/neg) | CPTAC N (pos/neg) | grouping |
|---|---|---|---|---|---|---|---|
| `external_tcga_cptac_brca_pik3ca` | TCGA-BRCA | CPTAC-BRCA | `pik3ca_mutation` | `PIK3CA_mutation` | 1126 (364/762) | 350 (108/242) | patient |
| `external_tcga_cptac_crc_kras` | TCGA-COAD+READ | CPTAC-COAD | `kras_mutation` | `KRAS_mutation` | 600 (209/391) | 210 (75/135) | patient |
| `external_tcga_cptac_crc_msi` | TCGA-COAD+READ | CPTAC-COAD | `msi_status` | `MSI_H` | 560 (73/487) | 207 (50/157) | patient |
| `external_tcga_cptac_luad_egfr` | TCGA-LUAD | CPTAC-LUAD | `egfr_mutation` | `EGFR_mutation` | 531 (73/458) | 1697 (579/1118) | patient |
| `external_tcga_cptac_luad_stk11` | TCGA-LUAD | CPTAC-LUAD | `stk11_mutation` | `STK11_mutation` | 531 (72/459) | 1697 (304/1393) | patient |
| `external_tcga_cptac_luad_tp53` | TCGA-LUAD | CPTAC-LUAD | `tp53_mutation` | `TP53_mutation` | 531 (265/266) | 1697 (982/715) | patient |

CRC pooling semantics verified: `TCGA-COAD` + `TCGA-READ` labels are read and
pooled (concatenated) as one train set before scoring the single
`CPTAC-COAD` test cohort -- both `external_tcga_cptac_crc_kras` and
`external_tcga_cptac_crc_msi` declare `train_datasets = ["tcga_coad",
"tcga_read"]`, `test_datasets = ["cptac_coad"]`, matching `evaluate_fig2_protocol`'s
existing `task.members` pooling mechanism in `evaluate_wsi_downstream.py`.

Valentino MSI is **not** part of `external_v1` (it has no TCGA-train
counterpart pipeline yet); it lives under `pathobench_core_v1` as an
internal PathoBench task today and may become part of a future
`external_v2` once ready.

## 4. `pathobench_core_v1`

Frozen **before** any downstream EAF result was inspected. Each task uses its
**official PathoBench local split** (`k=all.tsv` under
`datasets/downstream/wsi_level/pathobench_v1/splits/<dataset>/<task>/`),
never a regenerated random split.

| task_id | dataset | target | type |
|---|---|---|---|
| `pathobench_bracs_coarse` | BRACS | slidelevel_coarse | multiclass |
| `pathobench_mut_het_rcc_pbrm1` | MUT-HET-RCC | PBRM1 mutation | binary |
| `pathobench_ucla_lung_progression` | UCLA Lung | progression_regression | binary |
| `pathobench_valentino_msi` | Valentino | valentino_msi | binary |
| `pathobench_valentino_os` | Valentino | OS_VALENTINO | **survival** |

**Exact split audit (Phase 1.5, from the official `k=all.tsv` files, 2026-09-25):**

| task_id | n_cases | n_slides | type | classes / event-censor | folds | fold semantics | grouping |
|---|---|---|---|---|---|---|---|
| `pathobench_bracs_coarse` | 189 | 547 | multiclass (3) | Atypical=89, Benign=265, Malignant=193 | 5 (`fold_0..4`) | k-fold: each `fold_i` column is `train`/`test` for that fold | slide |
| `pathobench_mut_het_rcc_pbrm1` | 1291 | 1291 | binary | wildtype=622, mutant=669 | 5 (`fold_0..4`) | k-fold `train`/`test` | patient (1:1 case:slide) |
| `pathobench_ucla_lung_progression` | 112 | 112 | binary | regression=44, progression=68 | **50** (`fold_0..49`) | **50 independent Monte-Carlo train/test splits**, not a 50-way partition -- each `fold_i` column is its own `train`/`test` assignment over the full 112 cases (fold_0: 90 train / 22 test); consumers must treat each column as one full resampled split and typically average a metric over all 50, never index into them as CV folds of one partition | patient (1:1) |
| `pathobench_valentino_msi` | 136 | 136 | binary | No MSI=131, MSI=5 | **50** (`fold_0..49`) | same Monte-Carlo semantics as UCLA Lung (fold_0: 109 train / 27 test) | patient (1:1) |
| `pathobench_valentino_os` | 170 | 170 | **survival** | event=110, censored=60 | 5 (`fold_0..4`) | k-fold `train`/`test` | patient (1:1) |

For UCLA Lung specifically: the split file has 50 `fold_N` columns
(`fold_0`...`fold_49`), each independently assigning every one of the 112
cases to `train` or `test` for that Monte-Carlo repeat -- confirmed by
reading `available_splits.yaml`/`k=all.tsv` directly (`config.yaml` declares
no `k` beyond the file name `k=all.tsv`, which is PathoBench's convention for
"all folds in one file"). Consumers of `pathobench_ucla_lung_progression`
must run all 50 splits and aggregate (e.g. mean AUROC across repeats), not
pick a single `fold_0` as if it were one k of a 5-fold CV.

For Valentino OS (`pathobench_valentino_os`): event column
`OS_VALENTINO_event` (`1.0`=event/death, `0.0`=censored; 110/60 in the
170-case file), time column `OS_VALENTINO_days` (unit: days, range
43-1593, mean 778.2), 5 k-fold `train`/`test` columns. The `OS_VALENTINO`
integer column (values 1-7) is PathoBench's own display bucketing
(quartile x event, per its `config.yaml` `label_dict`) and is **not** the
survival target -- `configs/registry/tasks.toml`'s
`pathobench_valentino_os` task correctly points `survival_event_field`/
`survival_time_field` at the two real columns, never at the bucketed
integer.

Task membership is immutable for `_v1`; adding SURGEN/SR386, CPTAC extended
DICOM cohorts, DHMC LUAD/CCRCC, PANDA, multiscanner, COMET, or Valentino
BRAF/MISSONI requires a new `pathobench_core_v2`, not an edit to `_v1` (see
`configs/registry/benchmarks.toml`).

For the full per-dataset inventory of every extended/auxiliary dataset named
above (raw source, format, mapping coverage, blocker, next action), see
[`docs/wsi_dataset_catalog.md`](wsi_dataset_catalog.md) -- that document is
the source of truth for dataset availability/expansion status and is not
duplicated here. A number of extended tasks with sufficiently verified
raw<->PathoBench mapping evidence (BRACS fine, MUT-HET-RCC BAP1/SETD2,
Valentino molecular_subtype/PFS, SURGEN OS/died_within_5_years/braf/mmr/ras,
Valentino BRAF grading/mmr/tils/synapto/lymphovas_invasion) are already
registered in `configs/registry/tasks.toml` for bookkeeping purposes -- none
of them is a member of `pathobench_core_v1`, and registration does not imply
readiness (see the catalog for per-task mapping/blocker status).

## 5. Representation definitions

A *representation* describes **how** a slide embedding was produced,
independent of the downstream task (`configs/registry/representations.toml`):

- **FF** -- full CONCH v1.5 tile encoder -> full TITAN (`full_tile__full_wsi`,
  the frozen baseline; embeddings read straight from the existing
  `eaf.wsi.fm_output.v1` cache, no forward pass).
- **EE** -- EAF tile encoder -> EAF TITAN (`src00_keep15`, `src01_keep15`;
  `PrunedLoRATitanEncoder` run live at eval time over the paired EAF tile
  cache -- this is what `evaluate_wsi_downstream.py --pruned-checkpoint`
  already produces today).
- **EF** -- EAF tile encoder -> full TITAN. A tile-pruning isolation
  diagnostic (how much of any degradation is attributable to the tile stage
  alone, vs. the WSI stage). Not yet materialized as a cache; described in
  the registry so it can be wired in Phase 2.
- **FE** -- full tile encoder -> EAF TITAN. **Not automatically valid.**

## 6. FF vs. EE (primary comparison)

The primary end-to-end comparison for a candidate is **FF vs. EE**: does the
fully-distilled pipeline (both tile and WSI stages pruned) preserve
downstream performance against the fully frozen model? This is exactly the
comparison `evaluate_wsi_downstream.py` already runs for
`wsi_eval_downstream_conch15_titan_pilot`.

## 7. EF (diagnostic)

EF isolates the tile-pruning contribution: EAF-pruned tile embeddings fed
into an *unmodified* TITAN forward pass (no WSI-level forecaster/LoRA). Useful
for attributing degradation between stages, not a primary claim by itself.

## 8. FE (caveat)

Both `src00_keep15` and `src01_keep15`'s `distill_wsi_titan.py` training runs
were configured with `tile_input_root` pointed at their **one shared** paired
EAF tile cache (`conch_v15__pruned_src02_keep15`; source `run.json` for both
candidates records `config.tile_input_root` = that path, never a full-tile
root). The WSI-level LoRA+forecaster were therefore trained specifically
against that pruned-tile input distribution. Feeding them full-tile
embeddings (FE) is a **distribution shift relative to training**, not a
free-standing fair condition. Every representation with `condition = "FE"`
in the registry must carry an explicit `fe_validity`
(`configs/registry/representations.toml`); today none is declared, and the
validator (`validate_representations`) refuses an FE entry with no
`fe_validity` at all. Do not report FE as a primary comparison without code
evidence changing the above.

## 9. Candidate src00/src01 WSI models and `eaf_final`

`src00_keep15` and `src01_keep15` are the two `wsi_joint_source_keep_conch15_titan`
WSI-EAF distillation checkpoints that exist today (both `keep_ratio=0.15`,
differing only in `titan_hidden_layer` = 0 vs. 1). See Section 12 for full
provenance.

`eaf_final` must be selected **only** from a predefined HISTAI/EAF
validation criterion -- never from TCGA/CPTAC/PathoBench/THUNDER/HEST
results. `src/wsi_pipeline/metadata_registry.py::resolve_eaf_final` enforces
this mechanically: it returns `None` unless `configs/registry/representations.toml`
carries an explicit `[representations.eaf_final]` entry with
`selection_criterion`, `selection_provenance`, and `downstream_results_used = false`
all set, and it raises rather than guessing if any of those is missing or if
`downstream_results_used` is anything other than `false`.

**As of Phase 1.5, `eaf_final` is resolved to `src01_keep15`.** Both
candidates' own `distill_wsi_titan.py` training runs already compute and use
a pre-downstream HISTAI validation metric for their own `best.pt` checkpoint
selection (`val_loss` = `cosine_weight*cosine + mse_weight*mse +
pairwise_weight*pairwise` between the pruned student's slide embedding and
the frozen full-TITAN teacher embedding, evaluated on a held-out HISTAI split
-- `split_seed=17`, 823 val slides, identical protocol and split for both
candidates, both trained 10/10 epochs with no early stopping). Comparing that
same metric across candidates:

| | src00_keep15 | src01_keep15 (**selected**) |
|---|---|---|
| best epoch | 9 (last) | 9 (last) |
| val_loss | 0.027055 | **0.019633** |
| val_cosine | 0.026985 | **0.019567** |
| val_mse | 7.027e-5 | **5.096e-5** |
| val_pairwise | 5.562e-8 | 1.112e-7 |

`src01_keep15` is strictly better on the primary metric (`val_loss`) and on
2 of 3 sub-metrics; `val_pairwise` is a secondary regularization term (weight
0.25 vs. 1.0 for cosine/mse) and does not change the ranking. No
TCGA/CPTAC/PathoBench/THUNDER/HEST result was inspected to make this
selection -- see `configs/registry/representations.toml`'s
`[representations.eaf_final]` entry (`downstream_results_used = false`) and
`results/wsi_eaf/distillation/wsi_joint_source_keep_conch15_titan/{src00_keep15,src01_keep15}/seed_42/summary.json`.

## 10. Dataset registry

`configs/registry/datasets.toml` + `src/wsi_pipeline/metadata_registry.py::DatasetSpec`.
Canonical `dataset_id` -> `raw_path` (relative to `$EAF_WSI_ROOT`), plus
`cache_key`/`cache_cohort` documenting the *existing* cache tree layout
(`caches/{tile_eaf,wsi_eaf}/<cache_key>/<pair>/<cache_cohort>/`) and
`pathobench_dataset_key` for PathoBench-split-backed datasets. No dataset is
physically moved or renamed; the registry maps canonical IDs onto whatever is
already on disk.

## 11. Task registry

`configs/registry/tasks.toml` + `TaskSpec`. Each task resolves: benchmark
family, task type (`binary_classification` / `multiclass_classification` /
`survival` -- survival is a distinct type, never coerced into classification),
train/test datasets, canonical target + per-dataset raw column name (target
alias normalization: `canonical_task_name()`, extending the same
`_TASK_ALIASES` idea already in `evaluate_wsi_downstream.py`), case grouping,
official split source (when applicable), metrics, and (for survival)
`survival_event_field`/`survival_time_field`.

## 12. src00_keep15 / src01_keep15 provenance

Both trained via `scripts/training/distill_wsi_titan.py`,
`--experiment-id wsi_joint_source_keep_conch15_titan` (registry:
`configs/experiments/registry.toml`), on `histai_core_v1`, seed 42, both fed
tile embeddings exclusively from the shared paired tile checkpoint below.

| field | src00_keep15 | src01_keep15 |
|---|---|---|
| tile checkpoint | `checkpoints/tile_eaf/distillation/tile_joint_source_keep_conch15/src02_keep15/seed_42/best.pt` | (same) |
| tile checkpoint sha256 | `f5144983...534065b13b` | (same) |
| tile source_layer / keep_ratio | 2 / 0.15 | 2 / 0.15 |
| WSI checkpoint | `checkpoints/wsi_eaf/distillation/wsi_joint_source_keep_conch15_titan/src00_keep15/seed_42/best.pt` | `.../src01_keep15/seed_42/best.pt` |
| WSI checkpoint sha256 | `051e5008...217dfbe20` | `507d480e...414be04` |
| WSI source_layer (titan_hidden_layer) | 0 | 1 |
| WSI keep_ratio | 0.15 | 0.15 |
| training experiment/variant | `wsi_joint_source_keep_conch15_titan` / `src00_keep15` | `.../src01_keep15` |
| training code revision | `8f68ef51...` (dirty) | `124bbc5b...` (clean) |
| downstream eval so far | TCGA+CPTAC pilot run (`wsi_eval_downstream_conch15_titan_pilot`), see `results/wsi_eaf/evaluation/wsi_eval_downstream_conch15_titan_pilot/src00_keep15/seed_42/` | launched 2026-09-25 (`external_v1`), in progress |

Full machine-readable record: `configs/registry/representations.toml`.

## 13. Rule for selecting `eaf_final`

Never infer `eaf_final` from `external_v1`/`pathobench_core_v1`/THUNDER/HEST.
Define and run the HISTAI/EAF validation-only selection criterion first
(outside the scope of this document), record its result path under
`selection_provenance`, and only then add:

```toml
[representations.eaf_final]
condition = "EE"
alias_of = "<winning representation_id>"
selection_criterion = "<criterion + threshold>"
selection_provenance = "<path to the validation-only result>"
```

## 14. Cache layout / addressing

Caches remain physically where they are; Phase 1 only formalizes how to
*find* them from (dataset, representation). See
`src/wsi_pipeline/metadata_registry.py::resolve_legacy_teacher_cache_dir` /
`resolve_legacy_tile_cache_dir`. A representation's tile/WSI cache is looked
up once per (dataset, representation) pair and is intentionally reusable
across every task that shares that pair -- e.g. one `CPTAC-LUAD` +
`src00_keep15` tile cache serves `EGFR_mutation`, `STK11_mutation`, and
`TP53_mutation` without regenerating anything per-task. Note that today's
`EE` representations (`src00_keep15`/`src01_keep15`) have **no materialized
WSI-level cache** by design (`evaluate_wsi_downstream.py` runs
`PrunedLoRATitanEncoder` live from the tile cache at eval time) -- the
readiness auditor reports this correctly as `READY_AFTER_INFERENCE`, not as
blocked.

**TITAN geometry (corrected 2026-10-09).** Every TITAN / pruned-TITAN / token-baseline call
uses `patch_size_lv0` = the slide's level-0 lattice step
(`src/wsi_pipeline/patch_geometry.py::titan_patch_size_lv0`: minimum positive difference of the
unique coords; = TRIDENT `patch_size_level0 = patch_size * src_mag // target_mag` = 512 at 20x,
1024 at 40x, 2048 on Valentino/SURGEN), so TITAN's grid indices are contiguous. It used to be
hard-coded to 512 (2x / 4x sparse grid on 40x / 80x cohorts). WSI-EAF was trained on HISTAI with
512, which is the lattice step of those 20x slides; at inference the student and its
forecaster ALiBi geometry (`alibi._infer_tile_pitch`, same rule) use the per-slide step. TITAN
caches record the value per slide (`metadata.json: patch_size_level0`, EAF exports
`patch_size_level0_used`). Affected caches are rebuilt in place (rebuild pending as of 2026-10-09); `tcga_v1/titan` cannot be
(no full CONCH tile cache) and still uses 512.

## 15. Readiness audit

```bash
python scripts/evaluation/audit_wsi_readiness.py --benchmark external_v1
python scripts/evaluation/audit_wsi_readiness.py --benchmark pathobench_core_v1
```

Read-only. Reports RAW / LABELS / SPLITS / TILE CACHE / WSI REPRESENTATION /
ID JOIN per task x representation, and one of: `READY`,
`READY_AFTER_INFERENCE`, `READY_AFTER_PREPROCESSING`,
`READY_AFTER_LABEL_PREPARATION`, `BLOCKED_RAW`, `BLOCKED_LABELS`,
`BLOCKED_SPLITS`, `BLOCKED_ID_JOIN`, `BLOCKED_EVALUATOR`,
`UNSUPPORTED_FORMAT`, `UNRESOLVED_MODEL`. Cache absence is never a blocker by
itself.

**Corrected semantics (Phase 1.5)**: `BLOCKED_SPLITS` means the official
split *file itself* is missing/unresolvable. When raw + labels + the
official split all exist but no evaluator implementation exists for the
task's `evaluation_protocol` (today: `survival_NOT_READY`), the status is
`BLOCKED_EVALUATOR`, not `BLOCKED_SPLITS` -- `pathobench_valentino_os` has a
complete official split (event/time/folds all present) and reports
`BLOCKED_EVALUATOR` accordingly.

**Known Phase 1 simplification**: the auditor checks label/cache overlap by
slide_id set intersection (ID JOIN column) but does not yet materialize a
global `slide_uid` parquet/CSV or check cross-dataset `slide_uid` duplication
/ patient leakage between train and external test at the *raw manifest*
level -- see Section 17.

## 16. Downstream split fairness / result artifact schema

Full and EAF representations for the same task must consume identical
splits:

- **External**: deterministic by construction (train = all of TCGA cohort,
  test = all of CPTAC cohort; no fold file, no randomness -- both
  representations see the same two cohorts).
- **PathoBench**: `k=all.tsv`'s `fold_0..fold_4` columns are the single
  source of truth; both representations must be scored against the same
  columns, never a regenerated split.

Prediction artifact schema (for Phase 2, not produced in Phase 1):
`task_id, benchmark_id, representation_id, slide_uid, case_id, fold, split,
y_true, y_score, seed`. Survival tasks additionally carry `event, time,
risk_score` instead of `y_true, y_score`.

## 16b. Global slide_uid policy and identity audit (Phase 1.5)

`src/wsi_pipeline/slide_identity.py` builds a lightweight, metadata-only
manifest (`slide_uid = "<dataset_id>:<slide_id>"`, `case_id`, `patient_id`)
from the labels/split files a benchmark's tasks already declare -- it never
opens a WSI or crawls raw directories pixel-by-pixel (a full raw-manifest
crawl, e.g. hashing every CPTAC DICOM file, is out of scope here and
flagged as a Phase 2 item, not silently assumed clean).

`patient_id_of()` normalizes: TCGA barcodes are truncated to their first two
groups (`TCGA-XX-XXXX`, matching `evaluate_wsi_downstream.py`'s own grouping
truncation); every other source family's split/label `case_id` is used
as-is (already one row per case in the audited files).

```bash
python scripts/evaluation/audit_slide_identity.py --benchmark external_v1
python scripts/evaluation/audit_slide_identity.py --benchmark pathobench_core_v1
```

Checks performed: per-task slide_uid duplication (a real duplicate-row bug),
duplicate label rows for the same slide, TCGA-train/CPTAC-test patient
disjointness, PathoBench per-fold patient disjointness. A slide_uid that
recurs *across different tasks* of the same benchmark is reported separately
(`slide_uid_reused_across_tasks`) and is **not** an error -- it is exactly
the intended cache reuse described in Section 14 (one CPTAC-LUAD
representation cache serving EGFR/STK11/TP53). Output is written to
`$EAF_WSI_ROOT/results/wsi_eaf/metadata_audit/<benchmark_id>/identity_audit.json`
(generated, machine-specific, not committed to git).

**Findings as of 2026-09-25** (see Section F below for the full table):
- `pathobench_core_v1`: **clean**. 2,256 label/split rows audited, 0
  duplicate rows, 0 fold patient leakage.
- `external_v1`: **1,477 duplicate label rows** (same `slide_id` appearing
  twice with an identical label in one CSV) found in
  `CPTAC-LUAD/labels/{EGFR,STK11,TP53}_mutation.csv` (476 each),
  `CPTAC-BRCA/labels/PIK3CA_mutation.csv` (29), and
  `CPTAC-COAD/labels/{KRAS_mutation,MSI_H}.csv` (10 each) -- a real bug in
  the CPTAC label CSVs (built by `scripts/data/build_cptac_pathobench_labels.py`
  in an earlier session), not a registry/alias issue, so it is **not**
  fixed in this pass per the Phase 1.5 scope ("do not modify labels unless a
  deterministic capitalization/alias bug already covered by the registry").
  0 TCGA-train/CPTAC-test patient overlap.

## 16c. Representation fairness / paired-tile validation (Phase 1.5)

Both `src00_keep15` and `src01_keep15`'s own `run.json`/`summary.json`
record `config.tile_input_root` = the *same one* paired tile cache
(`conch_v15__pruned_src02_keep15`, i.e. `tile_eaf_variant_id="src02_keep15"`)
-- confirmed by re-reading both training runs' provenance in this pass, not
assumed. `configs/registry/representations.toml` records this as
`wsi_trained_with_tile_variant_id = "src02_keep15"` on both candidates, and
`validate_representations()` now rejects a registry entry whose declared
`tile_eaf_variant_id` doesn't match `wsi_trained_with_tile_variant_id`.
`validate_representation_pairing()` is the same check exposed for use at
future dispatch time (Phase 2), so a caller cannot silently pair an EE WSI
checkpoint with a different tile checkpoint than it was distilled against.

EF (diagnostic, supported) and FE (diagnostic_only/distribution_shift, per
Section 8) remain describable via `condition`/`fe_validity` but are not
materialized as registry entries in Phase 1.5 -- neither has a cache or a
concrete checkpoint pairing to validate yet.

## 17. Currently known dataset blockers

See `configs/registry/datasets.toml` `notes` fields (source of truth). Summary:

- **BRACS, MUT-HET-RCC, UCLA Lung, Valentino (.tif VALENTINO subset)**: no
  known format blocker (547/547, 1291/1291, 112/112, and 136-170/each
  matched respectively).
- **SURGEN/SR386, Valentino BRAF**: raw `.czi`, read through the CZI path (pylibCZIrw / TRIDENT `CZIWSI`); extracted and evaluated (SURGEN 2026-10-10, BRAF 2026-10-21), state `ready`. MISSONI (auxiliary) has no task and is not extracted.
- **CPTAC extended DICOM cohorts** (CCRCC/GBM/HNSC/OV/PDA/UCEC): slide mapping VERIFIED
  (2026-10-02); DICOM SM reading solved 2026-10-20 (`src/wsi_pipeline/dicom_sm.py`, OpenSlide 4.0.1; see the CPTAC_EXT
  section of `wsi_dataset_catalog.md`); 19 EXTENDED task rows in `pathobench_extension_v1` group `cptac_ext`
  (not part of `pathobench_core_v1` / `external_v1` / the panel); cache key `cptac_v1_ext`;
  extracted and evaluated 2026-10-22 (1243 slides, Full/EAF/EAGLE arms), readiness `ready` (see `pathobench_panel_v1.md`, Extension: CPTAC extended).
- **DHMC LUAD/CCRCC**: archives still zipped, mapping incomplete -- not READY.
- **PANDA**: only a fraction of the 9,555 PathoBench-labeled slides are
  local as of the last audit (download in progress) -- not part of
  `pathobench_core_v1`.
- **multiscanner, COMET**: non-PathoBench, not part of `pathobench_core_v1`.

## 18. Commands for Phase 2 preparation (inspect only, safe to run today)

```bash
python scripts/evaluation/audit_wsi_readiness.py --benchmark external_v1
python scripts/evaluation/audit_wsi_readiness.py --benchmark pathobench_core_v1
python scripts/evaluation/run_benchmark.py --benchmark external_v1 --representation full_tile__full_wsi
python scripts/evaluation/run_benchmark.py --benchmark external_v1 --representation src00_keep15
python scripts/evaluation/run_benchmark.py --benchmark external_v1 --representation src01_keep15
python -m pytest tests/wsi_pipeline/test_metadata_registry.py -q
```

## 19. Commands that will eventually reproduce evaluation (Phase 2, do not run yet)

```bash
python scripts/evaluation/run_benchmark.py --benchmark external_v1 --representation full_tile__full_wsi --execute
python scripts/evaluation/run_benchmark.py --benchmark external_v1 --representation eaf_final --execute
python scripts/evaluation/run_benchmark.py --benchmark pathobench_core_v1 --representation full_tile__full_wsi --execute
```

`--execute` is deliberately unimplemented in Phase 1 (`run_benchmark.py`
refuses with a pointer back to this section). Wiring it requires dispatching
`evaluate_fig2_protocol`/`evaluate_linear_probe` per classification task and
building the dedicated survival evaluator (`pathobench_valentino_os`
currently reports `evaluation_protocol = "survival_NOT_READY"` and must keep
doing so until that evaluator exists and is verified).

## 20. Phase 2A additions

**CPTAC label duplication, fixed at the source**: `scripts/data/build_cptac_pathobench_labels.py`
joined PathoBench's `cptac_*` split TSVs (one row per PathoBench "slide" unit,
e.g. `C3L-00095-21/-22/-23` for one case) against the CPTAC manifest by
`case_id`, re-emitting the *entire* manifest slide list once per repeated
split row for that case (N manifest slides x M repeated rows, instead of N).
Fixed via `load_case_labels()`: dedupe by `case_id` first (label verified
identical across a case's repeated rows for all six affected tasks), then
join once per real manifest slide -- multi-slide-per-patient cases are still
preserved correctly. `python scripts/data/build_cptac_pathobench_labels.py`
regenerates the affected label CSVs; `python scripts/evaluation/audit_slide_identity.py
--benchmark external_v1` now reports `duplicate_labels: 0`, `clean: True`.

**Raw dataset registry paths corrected**: Phase 1's `raw_path` for the six
TCGA and four CPTAC datasets pointed at `datasets/downstream/wsi_level/<cohort>`,
which holds only `labels/` -- discovered while building raw manifests
(Section 2 below). Fixed to the real raw locations: TCGA ->
`sources/gdc/tcga/TCGA-<COHORT>`, CPTAC -> `sources/idc/cptac/<cohort>/<cohort>`
(the latter double-nested, matching the historical DICOM download layout).
CPTAC datasets also declare `raw_manifest_path` (the existing
`cptac_v1/manifests/<cohort>_custom_list_of_wsis.csv`) so the raw-manifest
builder reads that authoritative per-slide list instead of crawling the
deeply nested DICOM tree.

**Raw-slide manifests** (`src/wsi_pipeline/raw_manifest.py`,
`scripts/data/build_raw_slide_manifest.py`): filesystem metadata only (no
pixel reads, no hashing of multi-GB files). Written to
`$EAF_WSI_ROOT/results/wsi_eaf/metadata_audit/raw_manifests/<dataset_id>.csv`.
**Known limitation**: `patient_id` for non-TCGA/non-CPTAC datasets (BRACS,
MUT-HET-RCC, UCLA Lung, Valentino) is derived from the raw filename alone
(`case_id = raw_slide_id`) when no external mapping exists -- this is *not*
reliable for datasets where one patient has multiple slides with unrelated
filenames (confirmed wrong for BRACS: 547 raw files, but only 189 real
patients per the official split's `case_id` column). The **authoritative**
patient identity for any task is always the official split/label file's
`case_id` (used throughout Sections 16b/3 and by `slide_identity.py`), never
the raw-manifest's best-effort `patient_id`.

```bash
python scripts/data/build_raw_slide_manifest.py --benchmark external_v1
python scripts/data/build_raw_slide_manifest.py --benchmark pathobench_core_v1
```

**RAW <-> LABEL <-> SPLIT <-> FF/EE join audit** (`src/wsi_pipeline/join_audit.py`):
per task, `n_raw`/`n_labeled`/`n_split`/`n_raw_label`/`n_raw_label_split`/`n_ff`/`n_ee`/
`n_complete_ff`/`n_complete_ee`, plus small unmatched-id samples. Missing FF/EE
cache is a count, never a failure -- `audit_wsi_readiness.py` already
classifies that as `READY_AFTER_INFERENCE`.

**`--strict` pre-flight** (`audit_wsi_readiness.py --strict`): exits non-zero
on any `BLOCKED_*`/`UNRESOLVED_MODEL`/`UNSUPPORTED_FORMAT` status, duplicate
label rows, train/test patient leakage, PathoBench fold leakage, or a
registry validation error (which includes the EE tile-pairing check from
Section 16c). `--representation eaf_final` is resolved before checking (not
treated as a bare, checkpoint-less alias). Missing caches never fail strict
mode.

```bash
python scripts/evaluation/audit_wsi_readiness.py --benchmark external_v1 --representation eaf_final --strict
python scripts/evaluation/audit_wsi_readiness.py --benchmark pathobench_core_v1 --representation full_tile__full_wsi --strict
```

**`run_benchmark.py --execute`**: resolves the representation (including
`eaf_final`) through the registry, then per task either (a) for
`external_v1`/`eagle_fig2_external` tasks, builds the exact
`evaluate_wsi_downstream.py` invocation that would reuse its existing
`evaluate_fig2_protocol()` -- and reports `BLOCKED_MULTI_ROOT` today, because
external tasks pool a TCGA cache root with a CPTAC cache root that are
distinct directory trees (`caches/wsi_eaf/tcga_v1/...` vs.
`caches/wsi_eaf/cptac_v1/...`); `evaluate_wsi_downstream.py` needs one shared
root per invocation. Consolidating/symlinking these trees so a single root
covers both sides is a named Phase 2B blocker (Section "remaining
blockers"), not silently worked around here. (b) for `pathobench_core_v1`
classification tasks, checks whether a representation cache already exists;
none does yet, so every task reports `READY_AFTER_INFERENCE` -- nothing
heavy runs. (c) for `pathobench_valentino_os`, reports `NOT_READY` with the
reason from Section 6. Nothing in `--execute` triggers real WSI processing
while this data state holds, which is intentional for Phase 2A.

**PathoBench fold-semantics dispatch** (`src/wsi_pipeline/pathobench_eval.py`):
`classify_fold_semantics()` distinguishes k-fold (5 `fold_N` columns: BRACS,
MUT-HET-RCC, OS_VALENTINO) from Monte Carlo (50 columns: UCLA Lung,
Valentino MSI) from the split file's own column count, and raises rather
than guessing for any other count. `evaluate_pathobench_classification()`
scores every `fold_N` column independently and averages -- correct for both
conventions, since a Monte Carlo split's 50 resamples must all be scored and
averaged, and a k-fold split's 5 folds conventionally are too.

**Survival evaluator: stopped at NOT_READY, not guessed.** The local
PathoBench resources in this repo (`pathobench_v1/splits/Patho-Bench.py`,
`README.md`, `available_splits.yaml`) name "Survival Prediction" as a task
category but do not specify the exact CoxNet formulation, hyperparameters,
or model-selection procedure behind PathoBench's own published c-index
numbers, and neither `sksurv` nor `lifelines` is installed in `eaf_env`.
Per instruction, this stops here rather than inventing a substitute protocol:
`evaluate_pathobench_survival()` always returns `status="NOT_READY"` with
that exact reason. `paired_comparison.py::paired_delta_cindex()` exists as
an interface (uses `lifelines.utils.concordance_index`, not installed) for
when a survival evaluator lands; it must not be called until then.

**Result artifact schema** (`src/wsi_pipeline/result_schema.py`):
`ClassificationPredictionRow`/`SurvivalPredictionRow` field sets exactly as
specified; `RunProvenance.build()` records git commit, benchmark-manifest
hash, task-definition hash, representation checkpoint sha256(s), split-file
hash, timestamp, and the exact command/config. Metrics are written
separately from raw prediction rows by convention (not yet enforced by a
concrete run, since no run has executed).

**Paired FF-vs-EE comparison tooling** (`src/wsi_pipeline/paired_comparison.py`):
`build_paired_predictions()` refuses (raises `PairedComparisonError`) on
mismatched slide/patient sets, fold assignments, or labels between the two
representations being compared. `paired_delta_metric()` computes
delta-AUROC/AUPRC = metric(EE) - metric(FF) with a patient-level bootstrap CI
(one resampling unit per `PairedPrediction`, which is constructed one row
per patient by construction, never per duplicated slide). No non-inferiority
margin is defined (none exists in repository documentation yet, per
instruction not to invent one).

## 21. Remaining Phase 2B blockers

1. **Multi-root cache consolidation for external_v1**: TCGA and CPTAC live
   under separate `cache_key` trees (`tcga_v1`, `cptac_v1`); `run_benchmark.py
   --execute` cannot dispatch until these are consolidated (or symlinked) so
   `evaluate_wsi_downstream.py` sees one root per invocation containing both
   sides' cohorts.
2. **No representation cache exists yet** for any `pathobench_core_v1`
   dataset (BRACS/MUT-HET-RCC/UCLA Lung/Valentino), nor for `eaf_final`
   (`src01_keep15`) on any `external_v1` cohort -- tessellation + tile-EAF +
   WSI-EAF inference is required before any real score can be produced (see
   Phase 2B compute plan in the final report; not run here).
3. **Survival evaluator** genuinely blocked on protocol/dependency
   availability (Section 6/20) -- needs either a located authoritative
   PathoBench CoxNet spec or an explicit, documented decision to use a
   different (clearly labeled non-PathoBench-identical) survival model.
4. **`patient_id` for non-CPTAC/non-TCGA raw manifests** is best-effort only
   (Section 20); a real per-dataset case/patient mapping (e.g. from
   `BRACS.xlsx`) would make the raw manifest's own `patient_id` column
   trustworthy independent of the split file.

## 22. Phase 2B additions

**Multi-root fix (Section 1)**: `evaluate_wsi_downstream.py::collect_embeddings`
now accepts `cache_root: Path | Mapping[str, Path]` (backward compatible: a
plain `Path` behaves exactly as before). New CLI flags `--cohort-root`
COHORT=PATH (overrides `--teacher-wsi-root` per cohort) and
`--tile-cohort-root` (same, for `--tile-input-root`) are independent -- never
merged into one mapping (a real bug caught and fixed during this phase: an
earlier draft reused one dict for both, silently pointing the WSI-cache
resolution at tile-cache paths). `run_benchmark.py`'s `_external_dispatch_command`
now builds one `--cohort-root`/`--tile-cohort-root` pair per pooled cohort
instead of requiring one shared physical root; no datasets were copied, no
symlink mirror was created for this fix (a pre-existing, differently-motivated
symlink convention already existed in `docs/pipeline.md`/
`caches/wsi_eaf/merged_teacher_tcga_cptac`, predating this session -- the new
fix does not depend on or use it).

**Existing-cache inventory / missing-compute matrix** (`scripts/evaluation/audit_compute_inventory.py`):
major finding -- for `external_v1`, stages B (coords)/D (EAF tile)/E (full
WSI) and F (EE, computed live) are **already fully materialized** for every
TCGA/CPTAC dataset in the frozen benchmark; only C (full/non-pruned tile
cache) is missing, and C is **not a blocking dependency** for evaluating
either FF or EE (FF reads E directly, EE reads D live; neither touches C).
As of that audit (Phase 2B, before 2026-09-30), `pathobench_core_v1` datasets
(BRACS, MUT-HET-RCC, UCLA Lung, Valentino) had **no cache at any stage**.
**Superseded 2026-09-30**: caches now exist for BRACS (547/547), MUT-HET-RCC
(1307 slides: 1291 in the split + 16 not in the split), UCLA Lung (112/112) --
Full and EAF 1:1, 0 skipped -- and partially for Valentino (tile caches 177/178,
Full TITAN 176, no WSI-EAF embeddings). Built with the frozen exporter
(`scripts/features/export_wsi_eaf_embeddings.py --dataset-key <key> --variant
eaf_final --cohorts ''`), checkpoints verified by sha256 (tile `f5144983...`, WSI
`507d480e...`). SURGEN has no cache. See `docs/wsi_dataset_catalog.md`.

**BRACS patient mapping** (Section 5, `src/wsi_pipeline/bracs_metadata.py`):
resolved from the dataset's own official `BRACS.xlsx` (`WSI_Information`
sheet, `WSI Filename`/`Patient Id` columns), read via stdlib `zipfile`+`xml`
(no new dependency). Verified 547/547 slides mapped, 189 unique patients,
exact match against the official split's `case_id` (`f"c{patient_id}"`) for
every row. `raw_manifest.py` now uses this authoritative mapping for BRACS
instead of the filename-derived heuristic.

**PathoBench survival protocol** (Section 6): investigated upstream
`github.com/mahmoodlab/Patho-Bench` (`ExperimentFactory.coxnet()`/
`CoxNetExperiment`). Confirmed: `sksurv.linear_model.CoxnetSurvivalAnalysis`
(l1_ratio>0) or `CoxPHSurvivalAnalysis` (l1_ratio=0), no feature scaling, one
model per official fold, concordance index via `.score()`, bootstrap CI
(100 resamples) within a fold and mean+-SD across folds, fixed seed=0,
patient/slide pooling via a separate `combine_slides_per_patient` flag. **Not
resolvable**: `alpha`/`l1_ratio` have no default in the upstream factory and
PathoBench's own `sweep()` does not select or report a winning combination --
no task-specific config for `crc_outcomes`/`OS_VALENTINO`'s published number
was found. Stays `NOT_READY` (not guessed); the updated reason in
`pathobench_eval.SURVIVAL_NOT_READY_REASON` records exactly this. Valentino
representation generation remains in the Phase 2B compute plan regardless
(shared with `pathobench_valentino_msi`, which IS dispatchable).

**Precompute/postcompute validation** (`scripts/evaluation/precompute_check.py`,
`postcompute_check.py`): gate a generation job's launch (raw manifest freshness,
checkpoint sha256 match against the registry, upstream cache dependency) and
verify its result afterward (expected vs. complete vs. missing vs. duplicate
vs. unexpected slide IDs) -- a cache directory existing is never sufficient
for READY by itself.

## 23. Two-track evaluation architecture and canonical evaluator identities

There are exactly two named evaluator identities in this codebase. Neither is
called "default downstream" anywhere -- both are explicit strings threaded
through the registry, `run_benchmark.py --evaluator`, and every result's
provenance:

- **`strict_linear_probe` -- PRIMARY.** Frozen raw embedding ->
  `LogisticRegression(C=0.5, class_weight="balanced", max_iter=10000)` -> predictions,
  no scaler: the official Patho-Bench linear-probe default
  (mahmoodlab/Patho-Bench@660e770, `advanced_usage/configs/linprobe/linprobe.yaml`,
  `patho_bench/ExperimentFactory.py:82`, `patho_bench/experiments/LinearProbeExperiment.py:71-78`).
  **Probe corrected 2026-10-09 to the Patho-Bench default; previous C=1+scaler
  results invalid.** No hidden
  layers, no upstream fine-tuning, no EAF adaptation of any kind. This is the
  representation-quality protocol: it answers "how good is this frozen
  embedding," not "how good is the biggest classifier we can fit on top of
  it." Implemented three times, once per data shape, all sharing one
  `LogisticRegression` hyperparameter set
  (ONE definition, `STRICT_LINEAR_PROBE_LOGREG_KWARGS` /
  `strict_linear_probe_classifier` in `src/wsi_pipeline/pathobench_eval.py`,
  imported by `evaluate_wsi_downstream.py`, `pathobench_panel`,
  `pathobench_extension`, `tcga_benchmark` and `external_benchmark`):
  - within-cohort, no official split -> `evaluate_linear_probe`
    (patient-grouped `StratifiedGroupKFold`, `aggregation_method =
    "mean_per_fold_metric"`).
  - external TCGA -> CPTAC -> `evaluate_train_test` (single train-only fit,
    scored once on CPTAC; `aggregation_method = "single_fit_no_aggregation"`).
    CPTAC never influences classifier fit, or hyperparameter
    choice.
  - PathoBench official `k=all.tsv` folds ->
    `evaluate_pathobench_classification` (`aggregation_method =
    "mean_per_fold_metric"`, over whichever fold semantics -- 5-fold or
    50-way Monte Carlo -- `classify_fold_semantics` detects).
- **`eagle_fig2_mlp` -- SECONDARY, EAGLE-comparability only.** The exact
  2-layer MLP (`Linear(in,256) -> SiLU -> Dropout(0.1) -> Linear(256,
  n_classes)`, AdamW lr=1e-4 wd=1e-2, OneCycleLR, 32 epochs, class-balanced
  cross-entropy, 5 fold-models trained on the TCGA pool, per-slide CPTAC
  probabilities averaged across the 5 fold-models before one AUROC is
  computed -- `aggregation_method = "probability_ensemble_then_metric"`).
  Never called a linear probe. Never the default evaluator. Only implemented
  for `external_v1`'s `eagle_fig2_external` tasks -- requesting it for a
  PathoBench task raises `InvalidEvaluatorError`.

**The two-track pipeline, end to end:**

```
HISTAI (+ GTEx + HEST)  -->  train Tile-EAF (src02_keep15) + WSI-EAF (src01_keep15) once  -->  FREEZE
                                                                                                  |
                                                          unseen downstream WSI (TCGA/CPTAC/PathoBench)
                                                                                                  |
                                                       forward pass only (torch.no_grad()) -- FF or EE
                                                                                                  |
                                                                          frozen WSI-level embeddings
                                                                                                  |
                              +-----------------------------------------+-----------------------------------------+
                              |                                                                                     |
                    STRICT LINEAR PROBE [PRIMARY]                                          EAGLE 2-layer MLP [SECONDARY]
              (strict_linear_probe, external_v1 + pathobench_core_v1)                (eagle_fig2_mlp, external_v1 only)
```

Downstream task labels **never** update CONCH, TITAN, Tile-EAF, or WSI-EAF --
every evaluator here only fits a classifier (linear or the small MLP head) on
top of embeddings produced by a `torch.no_grad()` forward pass through
already-frozen checkpoints; see Section 16c and `resolve_eaf_final` for the
`eaf_final` = `src02_keep15`/`src01_keep15` enforcement this depends on.

**Canonical patient identity (fixes the TCGA-only heuristic).**
`evaluate_wsi_downstream.py` previously grouped every slide by
`slide_id[:12] if slide_id.startswith("TCGA-") else slide_id` -- silently
one-slide-per-patient for every non-TCGA cohort. Now: TCGA barcode truncation
remains, but only as an explicit, TCGA-specific fallback
(`_resolve_patient_id`); every other cohort must supply a `patient_id` column
in its labels CSV (`_read_patient_ids`), and any patient-grouped-CV call site
(`evaluate_linear_probe`'s within-cohort k-fold, and `run_fig2_protocol`'s
train-pool CV) passes `require_patient_id=True` -- an unresolvable
non-TCGA `patient_id` raises loudly there instead of silently degrading to
one slide per patient. `evaluate_train_test`'s single fit never groups by
patient, so it does not require one.

**`run_benchmark.py` dispatch (no longer planning-only).** Without
`--execute`, every task's `dispatch_status` is `PLANNED` (evaluator + cache
paths resolved, nothing executed) or `NOT_READY` (survival). With
`--execute`: a PathoBench task whose representation cache is present on disk
is scored for real, in-process, via `evaluate_pathobench_classification()`;
an external task whose per-cohort cache directories are present on disk is
dispatched for real via `subprocess.run()` on the exact
`evaluate_wsi_downstream.py` invocation `_external_dispatch_command` builds
(`--classifier mlp` for `eagle_fig2_mlp`, `--classifier logreg` for
`strict_linear_probe`). A task whose cache is not yet on disk reports
`READY_FOR_EXECUTION` (not `READY_TO_DISPATCH`/`READY_AFTER_INFERENCE` --
those names are retired because they read as "about to happen" when nothing
ran); a real dispatch reports `EXECUTED` or `EXECUTION_FAILED`. Survival
stays `NOT_READY` (`SurvivalDispatchResult`) -- no protocol is invented for
it; its frozen FF/EE representations may still be generated independently of
this blocker.

**Result namespaces.** `run_benchmark.py --execute` writes under a path that
includes the evaluator identity, making the two protocols structurally
impossible to mix on disk: `results/wsi_evaluation/<evaluator>/<benchmark>/`
(PathoBench never gets an `eagle_fig2_mlp` directory -- that combination is
rejected before any result would be written). UPDATE 2026-10-10: the
previously populated `strict_linear_probe/`, `eagle_fig2_mlp/` and
`releases/external_v1_eaf_final_v1` trees (C=1 + scaler probe, legacy 512
geometry) were deleted; they are superseded by the external run
`results/wsi_evaluation/tcga_cptac_external/external_v1_paper/20261010T092920Z__full_vs_eaf_keep15`
(both logreg and EAGLE MLP arms, fixed probe; geometry=mixed: TCGA train
legacy_512, CPTAC test per-slide) and by the PathoBench panel run in
Section 24. Old key numbers: `results/wsi_evaluation/_superseded_key_numbers/`.

**Artifact layout.** For where raw datasets, manifests, tile/WSI caches,
training-run directories and the frozen `eaf_final` checkpoints physically
live under `$EAF_WSI_ROOT`, see `docs/wsi_artifact_layout.md`.

## 24. pathobench_panel_v1 (frozen panel, results, hardening, readiness)

Added 2026-09-30. Full detail, exact reproduce commands and limitations are in
`docs/pathobench_panel_v1.md`; the frozen definitions are in
`configs/registry/pathobench_panel.toml` and `configs/registry/pathobench_hardening.toml`.
`pathobench_core_v1` (Section 4) is unchanged; the panel is a separate, later
first-tranche definition (13 tasks) and does not edit core membership.

- UPDATE 2026-10-10: re-run with the fixed Patho-Bench probe (C=0.5, balanced,
  no scaler) on caches rebuilt with per-slide TITAN `patch_size_lv0`; the
  2026-09-30 run (`20260930T082408Z`, C=1 + scaler, legacy 512 geometry) was
  deleted (key numbers in `results/wsi_evaluation/_superseded_key_numbers/`).
- Run `20261010T075207Z__full_vs_eaf_keep15` under
  `results/wsi_evaluation/pathobench_panel/pathobench_panel_v1/`: 6 of 13 tasks
  run (BRACS coarse and fine, Mut-Het-RCC BAP1/PBRM1/SETD2, UCLA
  progression_regression); 7 excluded (SURGEN x5: no cache, CZI; Valentino x2:
  minority-class rule).
- Delta AUROC (EAF - Full; macro-AUROC OvR for BRACS), paired case-clustered 95%
  CI: BRACS coarse -0.0057 [-0.0211, +0.0098]; BRACS fine -0.0125 [-0.0242,
  -0.0000]; BAP1 -0.0176 [-0.0332, -0.0011]; PBRM1 +0.0002 [-0.0139, +0.0139];
  SETD2 +0.0303 [+0.0128, +0.0485]; UCLA -0.0371 [-0.1009, +0.0355].
  Other 2026-10-10 Full-vs-EAF runs (same fixed probe): Valentino survival
  `pathobench_extension_v1/valentino_surv/20261010T075206Z`, SURGEN
  `pathobench_extension_v1/surgen/20261010T092957Z`, TCGA classification
  `tcga_wsi_v1/20261010T092917Z` (caches NOT rebuilt: geometry=legacy_512 for
  both arms, consistent), TCGA->CPTAC `external_v1_paper/20261010T092920Z`
  (geometry=mixed). TCGA survival `tcga_survival_v1/20260929T194844Z` (Cox
  ridge, unaffected by the probe, legacy_512) and HEST spatial
  `hest_spatial_v1/20260929T213311Z` remain valid. Summary:
  `results/wsi_baselines_v1/frontier/prelim_20261010/prelim_all_tasks.md`.
- Secondary exploratory hardening (`..._hardening_v1/`): BH/Holm, retention and
  mechanical heterogeneity classes. Neutral conclusion: PathoBench shows
  heterogeneous task-specific retention rather than a systematic performance
  collapse. Positive deltas are differences on this benchmark, not a causal
  improvement claim.
- BRACS case-vs-slide audit: `docs/methods/bracs_case_vs_slide.md`.
- Readiness audits (CPU-only): SURGEN (`results/audits/surgen_readiness/`,
  blocked by CZI reader/env and 4 truncated files) and PANDA
  (`results/audits/panda_readiness/`, 19.1% local subset, not eligible).
- Valentino decision (FINAL, thresholds unchanged): `valentino_msi` (131 vs 5)
  and `valentino_molecular_subtype` (87 vs 9) remain excluded (minority unique
  test cases < 10); `valentino_msi` and OS/PFS are additionally data-blocked by
  two slides (`0004-029`, `0004-020`). Known registry discrepancy, not edited
  here: `configs/registry/tasks.toml` declares
  `pathobench_valentino_molecular_subtype` as multiclass while the on-disk split
  is binary; the panel evaluator uses the observed type. Correct in the next
  registry revision.
