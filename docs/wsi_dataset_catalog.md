# WSI dataset catalog (canonical)

> Source of truth for *dataset availability / expansion status*. Big tables
> live only here; `docs/wsi_evaluation.md` and `README.md` cross-link to this
> file rather than duplicating it. This is a documentation + registry
> bookkeeping pass -- it does not run inference, generate embeddings, process
> WSIs, download/extract data, implement any new reader, or touch checkpoints.

**Frozen benchmarks are unaffected.** `external_v1` and `pathobench_core_v1`
task membership (`configs/registry/benchmarks.toml`) is immutable and was
**not** modified by this document or by the registry additions below (see
Section "Registry verification" for the before/after check). Everything
described here as "extended"/"auxiliary" is explicitly **not** part of
`_v1` and must never be folded into it after the fact -- a new
`pathobench_core_v2`/`external_v2` is the only legitimate path (see
`configs/registry/benchmarks.toml` comments and `docs/wsi_evaluation.md`
Section 4).

**Provenance note**: this session has no mounted `$EAF_WSI_ROOT` (the
environment variable is unset here), so no read-only audit script
(`audit_wsi_readiness.py`, `audit_slide_identity.py`,
`audit_compute_inventory.py`, `precompute_check.py`) could be re-run against
live data in this pass. All numbers below are taken from the existing,
already-audited registry (`configs/registry/*.toml`) and `docs/wsi_evaluation.md`
(dated 2026-09-25, i.e. a prior audit in this same repository state), not
freshly re-verified pixel/file counts. Anything not corroborated by a
committed registry field or doc section is marked `UNVERIFIED` rather than
asserted. Numbers described elsewhere as "prior audit reported" are kept as
such and not silently upgraded to "verified" here.

## Status vocabulary

- **Mapping**: `VERIFIED` / `PARTIAL` / `UNVERIFIED` / `NON_PATHOBENCH`
- **Preprocessing**: `SUPPORTED` / `NEEDS_CZI_READER` / `NEEDS_DICOM_MAPPING`
  / `NEEDS_EXTRACTION` / `INCOMPLETE_DOWNLOAD`
- **Evaluation tier**: `CORE` / `EXTENDED` / `AUXILIARY`

## 1. Core datasets (pathobench_core_v1 members)

### BRACS

- **dataset_id**: `bracs` (`configs/registry/datasets.toml`)
- **local source**: `datasets/downstream/wsi_level/bracs_v1/histoimage.na.icar.cnr.it/BRACS_WSI`
- **raw format**: SVS
- **raw slide count**: 547 (registry-verified)
- **case count**: 189 patients, per the official `BRACS.xlsx` `WSI_Information`
  sheet (`src/wsi_pipeline/bracs_metadata.py`) -- **not** derived from raw
  filenames; the filename-derived heuristic is known-wrong for BRACS (547
  files vs. 189 real patients, see `docs/wsi_evaluation.md` Section 20/22)
- **PathoBench split family**: `bracs`
- **available PathoBench tasks**: `slidelevel_coarse` (CORE,
  `pathobench_bracs_coarse`), `slidelevel_fine` (EXTENDED,
  `pathobench_bracs_fine`, newly registered)
- **task type**: multiclass classification
- **mapping**: VERIFIED -- 547/547 = 100%, cross-checked against
  `BRACS.xlsx` patient IDs (Section 22, `docs/wsi_evaluation.md`)
- **preprocessing**: SUPPORTED (SVS, no reader blocker)
- **representation-cache status**: none materialized yet (`audit_compute_inventory.py`
  finding: `pathobench_core_v1` datasets have no cache at any stage)
- **blocker**: none format-wise; full tessellation + tile-EAF + WSI-EAF
  inference required before any score exists
- **tier**: CORE (coarse) / EXTENDED (fine)
- **next action**: run the standard preprocess -> FF cache -> EE cache
  pipeline once compute is scheduled; `slidelevel_fine` needs no new
  inference beyond that (same 547 slides, same representation)

### MUT-HET-RCC

- **dataset_id**: `mut_het_rcc`
- **local source**: `datasets/downstream/wsi_level/mut_het_rcc_v1/wsi`
- **raw format**: SVS
- **raw slide count**: 1307 raw local slides reported by the prior audit
  (`UNVERIFIED` in this pass -- not re-counted on disk); 1291 PathoBench-matched
  (registry-verified against the split)
- **case count**: 1291 (1:1 case:slide grouping, per `pathobench_mut_het_rcc_pbrm1`'s
  `case_grouping = "patient"`)
- **PathoBench split family**: `mut-het-rcc`
- **available PathoBench tasks**: `PBRM1_mutation` (CORE,
  `pathobench_mut_het_rcc_pbrm1`), `BAP1_mutation` (EXTENDED,
  `pathobench_mut_het_rcc_bap1`, newly registered), `SETD2_mutation`
  (EXTENDED, `pathobench_mut_het_rcc_setd2`, newly registered)
- **task type**: binary classification (all three)
- **mapping**: VERIFIED for PBRM1 (1291/1291, registry `notes`); BAP1/SETD2
  share the identical raw WSI set and split family and are treated as
  VERIFIED by the same 1291/1291 match, since all three columns come from
  the same official `mut-het-rcc` split resource -- not independently
  re-counted row-by-row in this pass
- **preprocessing**: SUPPORTED (SVS)
- **representation-cache status**: none materialized yet
- **blocker**: none format-wise
- **tier**: CORE (PBRM1) / EXTENDED (BAP1, SETD2)
- **next action**: all three tasks reuse **one** WSI representation once
  built for `pathobench_mut_het_rcc_pbrm1` -- adding BAP1/SETD2 requires a
  downstream head only, never new inference (see Section "Representation
  reuse" below)

### UCLA Lung

- **dataset_id**: `ucla_lung`
- **local source**: `datasets/downstream/wsi_level/ucla_lung_v1/wsi`
- **raw format**: **NDPI** (verified from `configs/registry/datasets.toml`
  `raw_format = "ndpi"` -- corrects the illustrative "SVS" figure sometimes
  assumed for this cohort; NDPI is the actual on-disk format)
- **raw slide count / mapping**: 112/112 (registry-verified)
- **PathoBench split family**: `ucla_lung`
- **available PathoBench tasks**: `progression_regression` (CORE,
  `pathobench_ucla_lung_progression`)
- **task type**: binary classification
- **protocol**: 50 independent Monte-Carlo train/test splits (`fold_0..fold_49`,
  each reassigning all 112 cases), not a 50-way CV partition -- see
  `docs/wsi_evaluation.md` Section 4 and `pathobench_eval.classify_fold_semantics()`
- **mapping**: VERIFIED
- **preprocessing**: SUPPORTED (NDPI has an existing reader in this pipeline)
- **representation-cache status**: none materialized yet
- **blocker**: none
- **tier**: CORE
- **next action**: standard preprocess -> FF/EE pipeline

### Valentino (VALENTINO .tif subcohort)

- **dataset_id**: `valentino`
- **local source**: `datasets/downstream/wsi_level/valentino_v1/wsi/VALENTINO`
- **raw format**: TIF
- **raw slide count**: 178 local slides
- **PathoBench split family**: `crc_outcomes`
- **available PathoBench tasks**:
  - `valentino_msi` -- 136/136 matched, CORE (`pathobench_valentino_msi`),
    binary, 50 Monte-Carlo splits (same semantics as UCLA Lung)
  - `valentino_molecular_subtype` -- 96/96 matched, EXTENDED
    (`pathobench_valentino_molecular_subtype`, newly registered), multiclass
  - `OS_VALENTINO` -- 170/170 matched, CORE (`pathobench_valentino_os`),
    **true survival** (event=110/censored=60, time in days,
    `OS_VALENTINO_event`/`OS_VALENTINO_days`) -- never the bucketed
    1-7 integer display column as target
  - `PFS_VALENTINO` -- 170/170 matched, EXTENDED
    (`pathobench_valentino_pfs`, newly registered), **true survival**
    (`PFS_VALENTINO_event`/`PFS_VALENTINO_days`) -- same event/time-not-bucket
    rule applies
- **mapping**: VERIFIED for all four tasks (registry `notes` on `datasets.valentino`)
- **preprocessing**: SUPPORTED (TIF)
- **representation-cache status**: none materialized yet
- **blocker**: survival evaluator is `NOT_READY` (no resolvable PathoBench
  CoxNet hyperparameter spec, `sksurv`/`lifelines` not installed -- see
  `docs/wsi_evaluation.md` Section 20/22) for OS and PFS specifically;
  MSI and molecular_subtype are classification and not blocked by this
- **tier**: CORE (MSI, OS) / EXTENDED (molecular_subtype, PFS)
- **next action**: once FF/EE representations exist for the 178 VALENTINO
  slides (shared across all four tasks), `valentino_molecular_subtype` needs
  a downstream head only; OS/PFS additionally need the survival evaluator
  built (tracked, not implemented here)

## 2. Extended datasets

### SURGEN (SR386) -- first-priority extension

- **dataset_id**: `surgen_sr386`
- **local source (canonical)**: `datasets/downstream/wsi_level/surgen_v1/wsi/SR386_WSIs`
  -- 427 CZI slides. A near-duplicate `Files/SR386_WSIs` directory exists;
  it must **not** be double-counted as a second slide set (same physical
  cohort under an alternate path)
- **raw format**: CZI
- **PathoBench split family**: `sr386_` (per `datasets.surgen_sr386.pathobench_dataset_key`)
- **available tasks**:
  - `OS` (survival) -- CORE mapping evidence: **verified 144/144**
    (`pathobench_surgen_os`, newly registered)
  - `died_within_5_years` (binary) -- shares the SR386 namespace with OS but
    was **not individually re-verified** in this pass; mapping = `UNVERIFIED`
  - `braf_mutant_binary`, `mmr_loss_binary`, `ras_mutant_binary` (molecular
    classification, binary) -- same namespace-only inference, mapping =
    `UNVERIFIED`
- **mapping**: PARTIAL overall (VERIFIED for OS only; UNVERIFIED for the
  other four -- do not conflate "same namespace" with "individually confirmed")
- **preprocessing**: `NEEDS_CZI_READER` -- CZI is unsupported by the current
  EAF preprocessing stack
- **representation-cache status**: none; blocked upstream of caching by the
  CZI reader gap
- **blocker**: CZI ingestion unimplemented
- **tier**: **EXTENDED_HIGH_PRIORITY**
- **reason for priority**: one preprocessing integration (a CZI reader)
  unlocks five endpoints on the same 427-slide WSI corpus -- OS,
  died_within_5_years, braf_mutant_binary, mmr_loss_binary, ras_mutant_binary
  all reuse one dataset representation once it exists
- **next action** (documentation only -- do not implement here): implement
  and validate CZI ingestion (tile/coordinate extraction) while explicitly
  preserving the canonical MPP and tile-coordinate semantics the rest of the
  pipeline assumes (i.e. the CZI reader must produce coordinates/MPP in the
  same convention `StoreLayout`/tile caches already use for SVS/NDPI/TIF, not
  a CZI-native convention); then re-verify raw<->PathoBench mapping for the
  four UNVERIFIED tasks the same way OS was verified

### Valentino BRAF subcohort

- **dataset_id**: `valentino_braf_missoni` (raw_path covers both `BRAF/` and
  `MISSONI/` subfolders under `valentino_v1/wsi`; this entry covers `BRAF/` only)
- **raw format**: CZI
- **raw slide count**: 234 (prior-audit figure; `UNVERIFIED` in this pass)
- **available tasks**: `braf_grading`, `braf_mmr`, `braf_tils`,
  `braf_synapto`, `braf_lymphovas_invasion` -- all newly registered
  (`pathobench_valentino_braf_*`)
- **mapping**: `UNVERIFIED` per task -- no local audit artifact confirming
  per-task coverage was found in this pass; registered with that status
  recorded explicitly in each task's `notes`, not silently assumed complete
- **preprocessing**: `NEEDS_CZI_READER` -- the CZI reader work item is shared
  with SURGEN (same format); a reader built for SURGEN should be directly
  reusable here, but neither exists yet
- **blocker**: CZI reader (same as SURGEN)
- **tier**: EXTENDED

### Valentino MISSONI subcohort

- **dataset_id**: not separately registered (falls under
  `valentino_braf_missoni`'s `MISSONI/` path)
- **raw format**: CZI
- **raw slide count**: 115 (prior-audit figure; `UNVERIFIED`)
- **PathoBench mapping**: **none found locally** -- do not conflate with the
  PathoBench Valentino tasks (`valentino_msi`/`OS_VALENTINO`/etc., which
  belong to the separate `valentino` dataset/`crc_outcomes` split family)
- **mapping**: `NON_PATHOBENCH`
- **tier**: `AUXILIARY` (not registered as a PathoBench task in this pass)

### CPTAC extended DICOM cohorts (CPTAC_EXT)

- **dataset_ids**: `cptac_ccrcc`, `cptac_gbm`, `cptac_hnsc`, `cptac_ov`,
  `cptac_pda`, `cptac_ucec` (all already declared in `datasets.toml`,
  `availability = "partial"`)
- **local source**: `datasets/downstream/wsi_level/cptac_v1_ext/raw/cptac_*`
- **raw format**: DICOM
- **raw scale**: 20,587 DICOM instances total (prior-audit figure,
  `UNVERIFIED` in this pass -- not re-counted)
- **known patient/series-directory counts**: not independently re-derived in
  this pass; any such counts from a prior local audit are **series-directory
  PROXIES**, not verified physical-slide counts -- a DICOM series directory
  does not necessarily equal one physical WSI 1:1 until the
  instance -> physical-slide -> `ContainerIdentifier` chain is resolved
- **potential families/tasks**: `cptac_ccrcc_dhmc`/`OncoTreeCode`,
  `cptac_hnsc`, `cptac_pda`, `cptac_gbm`, `cptac_ov`, `cptac_ucec`, plus
  whatever OS/mutation/grade/immune endpoints exist in local PathoBench
  splits for these families -- **not enumerated exhaustively here** and
  **not registered as tasks** (see "Registration policy" below)
- **mapping**: `PARTIAL`/`UNVERIFIED_SLIDE_ID` -- no slide-level verification
  claimed
- **preprocessing**: `NEEDS_DICOM_MAPPING`
- **blocker**: DICOM header/manifest reconciliation
- **tier**: EXTENDED
- **next action**: parse DICOM metadata only first (no pixel reads) to
  establish the chain DICOM instance -> physical WSI -> `ContainerIdentifier`/
  slide identifier -> PathoBench `slide_id` -> `case_id`; do not attempt
  slide-level scoring before this chain is verified

### DHMC LUAD

- **dataset_id**: `dhmc_luad`
- **local source**: `datasets/downstream/wsi_level/dhmc_luad_v1`
- **raw format**: `archive_zip`, 4 archive parts, **not extracted**
- **PathoBench mapping**: `dhmc_luad/label` -- **5-class histological
  growth-pattern subtype** (Acinar / Lepidic / Micropapillary / Papillary /
  Solid). This is a nominal subtype label, **not an ordinal grading task** --
  do not describe it as grading anywhere downstream
- **mapping**: `PARTIAL`/`UNVERIFIED_RAW_ID`
- **preprocessing**: `NEEDS_EXTRACTION`
- **blocker**: archives unextracted; member slide IDs not yet mapped to
  PathoBench IDs
- **tier**: EXTENDED
- **next action**: archive inventory first (`unzip -l`/equivalent read-only
  listing against each of the 4 parts, if present on this machine) to map
  member slide IDs to PathoBench `slide_id`s **before** extraction or any
  compute; this pass did not have `$EAF_WSI_ROOT` mounted, so the listing
  itself was not run here -- see "Not run in this pass" below

### DHMC CCRCC

- **dataset_id**: `dhmc_ccrcc`
- **local source**: `datasets/downstream/wsi_level/dhmc_ccrcc_v1`
- **raw format**: `archive_zip`, 11 archive parts, **not extracted**
- **PathoBench mapping**: `cptac_ccrcc_dhmc/OncoTreeCode`
- **mapping**: `PARTIAL`/`UNVERIFIED_RAW_ID`
- **preprocessing**: `NEEDS_EXTRACTION`
- **blocker**: same as DHMC LUAD -- archive inventory before extraction
- **tier**: EXTENDED
- **next action**: same as DHMC LUAD (archive-listing first)

### PANDA

- **dataset_id**: `panda`
- **local source**: `datasets/downstream/wsi_level/panda_v1/wsi`
- **raw format**: TIFF
- **PathoBench mapping**: `panda/isup_grade`, 9555 PathoBench-labeled slides
  total
- **locally matched**: ~1827/9555 (~19.1%) per the prior audit and the
  registry `notes` field on `datasets.panda` ("Only ~1827/9555 ... available
  locally as of the last audit") -- `UNVERIFIED` as an exact figure in this
  pass (no fresh count run; kept as previously reported, not re-derived)
- **task type**: 6-class ISUP grade (0-5)
- **status**: `INCOMPLETE_DOWNLOAD`
- **mapping**: `PARTIAL` (subset only)
- **tier**: `EXTENDED_PENDING_DATA`
- **explicit rule**: the reduced local subset must **not** be included in
  `pathobench_core_v1` under any circumstances (partial-N would silently
  change the benchmark's statistical power/composition)
- **next action**: complete the official 9555-slide download before any
  publication-grade evaluation; no task registered for PANDA in this pass

## 3. Auxiliary (non-PathoBench) datasets

### MULTISCANNER

- **dataset_id**: `multiscanner`
- **PathoBench mapping**: none locally
- **tier**: `AUXILIARY`
- **potential future use**: scanner/domain-shift robustness studies
- **explicit rule**: no task labels are invented for this dataset

### COMET

- **dataset_id**: `comet`
- **raw format**: NDPI
- **raw slide count**: 21 slides (prior-audit figure, not re-verified here)
- **local metadata**: EPN metadata exists locally
- **PathoBench mapping**: none locally
- **tier**: `AUXILIARY`
- **explicit rule**: only usable after a separate task/protocol is
  explicitly defined; do not fold into any PathoBench result reporting

## 4. Expansion matrix

| Dataset | Tier | Format | Mapping | Tasks | Blocker |
|---|---|---|---|---|---|
| BRACS | CORE / EXTENDED | SVS | VERIFIED (547/547) | slidelevel_coarse (core), slidelevel_fine (ext) | none |
| MUT-HET-RCC | CORE / EXTENDED | SVS | VERIFIED (1291/1291) | PBRM1 (core), BAP1, SETD2 (ext) | none |
| UCLA Lung | CORE | NDPI | VERIFIED (112/112) | progression_regression | none |
| Valentino (.tif) | CORE / EXTENDED | TIF | VERIFIED (136-170/178-set) | valentino_msi, OS (core); molecular_subtype, PFS (ext) | survival evaluator NOT_READY (OS/PFS only) |
| SURGEN (SR386) | EXTENDED_HIGH_PRIORITY | CZI | PARTIAL (OS 144/144 verified; others UNVERIFIED) | OS, died_within_5_years, braf/mmr/ras mutant | NEEDS_CZI_READER |
| Valentino BRAF | EXTENDED | CZI | UNVERIFIED | grading, mmr, tils, synapto, lymphovas_invasion | NEEDS_CZI_READER |
| Valentino MISSONI | AUXILIARY | CZI | NON_PATHOBENCH | none | no task defined |
| CPTAC_EXT (6 cohorts) | EXTENDED | DICOM | PARTIAL/UNVERIFIED_SLIDE_ID | ccrcc_dhmc, hnsc, pda, gbm, ov, ucec (not yet registered) | NEEDS_DICOM_MAPPING |
| DHMC LUAD | EXTENDED | archive_zip | PARTIAL/UNVERIFIED_RAW_ID | growth-pattern subtype (5-class) | NEEDS_EXTRACTION |
| DHMC CCRCC | EXTENDED | archive_zip | PARTIAL/UNVERIFIED_RAW_ID | cptac_ccrcc_dhmc/OncoTreeCode | NEEDS_EXTRACTION |
| PANDA | EXTENDED_PENDING_DATA | TIFF | PARTIAL (~19.1% local) | isup_grade (6-class) | INCOMPLETE_DOWNLOAD |
| MULTISCANNER | AUXILIARY | unspecified | NON_PATHOBENCH | none defined | n/a |
| COMET | AUXILIARY | NDPI | NON_PATHOBENCH | none defined | n/a |

## 5. Representation reuse (dataset-level, not task-level)

Preprocessing and WSI-level inference are keyed on **(dataset, representation)**,
never on (task, representation) -- see `docs/wsi_evaluation.md` Section 14
and `src/wsi_pipeline/metadata_registry.py::resolve_legacy_teacher_cache_dir`/
`resolve_legacy_tile_cache_dir`. Concretely:

- **MUT-HET-RCC**: one representation cache serves `PBRM1_mutation` (core),
  and, once built, `BAP1_mutation`/`SETD2_mutation` (extended) with zero
  additional inference -- all three read the same 1291-slide tile/WSI cache.
- **Valentino**: one representation cache over the 178 VALENTINO `.tif`
  slides serves `valentino_msi`, `OS_VALENTINO` (core) and
  `valentino_molecular_subtype`, `PFS_VALENTINO` (extended) identically.
- **SURGEN**: once a CZI reader exists and the 427-slide `SR386_WSIs`
  representation is built, it serves `OS`, `died_within_5_years`,
  `braf_mutant_binary`, `mmr_loss_binary`, `ras_mutant_binary` all from the
  same cache -- the CZI-reader integration is the only heavy engineering
  item; every task after that is a downstream-head-only addition.

**Registry consequence**: the task registry (`configs/registry/tasks.toml`)
must reference an existing `dataset_id` (which resolves to one
representation cache per representation) rather than re-triggering
inference per task. This is already how `tasks.toml` is structured (each
task declares `train_datasets`/`test_datasets` by `dataset_id`, not by a
separate cache path), and the extended tasks added in this pass follow the
same pattern.

## 6. Registry verification (this pass)

```
$ python -c "
from src.wsi_pipeline import metadata_registry as mr
reg = mr.load_and_validate()
print('errors:', reg.errors)
print('pathobench_core_v1 tasks:', reg.benchmarks['pathobench_core_v1'].tasks)
print('external_v1 tasks:', reg.benchmarks['external_v1'].tasks)
"
errors: ()
pathobench_core_v1 tasks: ('pathobench_bracs_coarse', 'pathobench_mut_het_rcc_pbrm1', 'pathobench_ucla_lung_progression', 'pathobench_valentino_msi', 'pathobench_valentino_os')
external_v1 tasks: ('external_tcga_cptac_brca_pik3ca', 'external_tcga_cptac_crc_kras', 'external_tcga_cptac_crc_msi', 'external_tcga_cptac_luad_egfr', 'external_tcga_cptac_luad_stk11', 'external_tcga_cptac_luad_tp53')
```

Both tuples are byte-identical to their pre-existing values in
`configs/registry/benchmarks.toml` (unchanged by this pass -- confirmed by
`tests/wsi_pipeline/test_metadata_registry_extended.py::test_core_v1_membership_unchanged`).

## 7. Not run in this pass

`$EAF_WSI_ROOT` was unset/unmounted in this session, so none of the
read-only audit scripts (`audit_wsi_readiness.py`, `audit_slide_identity.py`,
`audit_compute_inventory.py`, `precompute_check.py`) or archive listings
(`unzip -l` for DHMC LUAD/CCRCC) could be executed against live data here.
Every number in this document is either a registry-declared, already-audited
field (dated 2026-09-25, prior session) or an explicitly labeled
prior-audit/UNVERIFIED figure. Re-run the audit scripts once `$EAF_WSI_ROOT`
is available in a working session to refresh any `UNVERIFIED` entry above.

## 8. Dataset enablement checklist (standard process for a future dataset)

1. Acquire raw WSI data onto `$EAF_WSI_ROOT`.
2. Register a canonical `dataset_id` in `configs/registry/datasets.toml`
   (raw path, raw format, availability, cache key if applicable).
3. Enumerate a raw-slide manifest (`scripts/data/build_raw_slide_manifest.py`,
   `src/wsi_pipeline/raw_manifest.py`) -- filesystem metadata only, no pixel
   reads.
4. Establish a `slide_uid` (`"<dataset_id>:<slide_id>"`,
   `src/wsi_pipeline/slide_identity.py`).
5. Map case/patient IDs using the dataset's own authoritative metadata
   source (e.g. `BRACS.xlsx` for BRACS) -- never filename-derived IDs when
   an authoritative source exists.
6. Map slide/case IDs to the PathoBench (or other) label source.
7. Verify ID intersection between raw manifest and label/split source
   (`src/wsi_pipeline/join_audit.py`) -- record exact matched/total counts.
8. Register the task(s) in `configs/registry/tasks.toml` (canonical target,
   raw column names, case grouping, metrics, evaluation protocol).
9. Verify the official folds/splits exist and are being read verbatim
   (`k=all.tsv` or equivalent), never a regenerated random split.
10. Verify task semantics precisely (classification vs. survival; ordinal
    vs. nominal; binned label vs. true time-to-event) before wiring an
    evaluator.
11. Preprocess/tessellate the raw WSIs into the pipeline's tile-coordinate
    convention.
12. Generate the FF (full/frozen baseline) representation.
13. Generate the EE (EAF) representation.
14. Run a postcompute completeness audit (`scripts/evaluation/postcompute_check.py`)
    -- expected vs. complete vs. missing vs. duplicate vs. unexpected slide IDs.
15. Run the downstream task evaluator and record results with full
    provenance (`src/wsi_pipeline/result_schema.py`).
16. Run the paired FF-vs-EE comparison (`src/wsi_pipeline/paired_comparison.py`)
    before treating any delta as a claim.

Only after all 16 steps for a *new* dataset/task combination, and only into
a new benchmark version (`_v2`), may it join a frozen benchmark's evaluation
report -- never by editing `_v1` membership in place.
