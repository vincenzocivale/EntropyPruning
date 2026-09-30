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
- **representation-cache status** (updated 2026-09-30): COMPLETE, cache key `bracs_v1`.
  Full CONCH tile, Full TITAN and pruned Tile-EAF `src02_keep15` caches cover
  547/547 slides; frozen WSI-EAF `src01_keep15` embeddings materialized 547/547
  (Full<->EAF 1:1, 0 skipped) under `caches/wsi_eaf/bracs_v1/{titan,src01_keep15}`.
  Cache build done 2026-09-30 with the frozen exporter (`scripts/features/export_wsi_eaf_embeddings.py --dataset-key <key> --variant eaf_final --cohorts ''`); checkpoints verified by sha256 (tile `f5144983...`, WSI `507d480e...`). (History: an earlier `audit_compute_inventory.py` finding, before
  2026-09-30, stated that `pathobench_core_v1` datasets had no cache at any
  stage; that is superseded for BRACS.)
- **panel result** (2026-09-30): evaluated in `pathobench_panel_v1`, see
  `docs/pathobench_panel_v1.md`. Case structure audit:
  `docs/methods/bracs_case_vs_slide.md` (official split case-disjoint in all 5
  folds; 114/189 cases have >1 slide; label disagreement inside a case in 56
  cases/298 slides (coarse) and 78 cases/374 slides (fine); audit at
  `results/audits/bracs_case_labels/20260930T083831Z/`).
- **blocker**: none
- **tier**: CORE (coarse) / EXTENDED (fine)
- **next action**: none for caching (complete); downstream results are in
  `docs/pathobench_panel_v1.md`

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
- **representation-cache status** (updated 2026-09-30): COMPLETE, cache key
  `mut_het_rcc_v1`. 1307 slides in cache (1291 in the official split + 16 raw
  slides not in the split), Full/EAF 1:1, 0 skipped. Cache build done 2026-09-30 with the frozen exporter (`scripts/features/export_wsi_eaf_embeddings.py --dataset-key <key> --variant eaf_final --cohorts ''`); checkpoints verified by sha256 (tile `f5144983...`, WSI `507d480e...`).
- **panel result** (2026-09-30): BAP1, PBRM1, SETD2 run in `pathobench_panel_v1`
  (`docs/pathobench_panel_v1.md`).
- **blocker**: none
- **tier**: CORE (PBRM1) / EXTENDED (BAP1, SETD2)
- **next action**: none for caching; all three tasks reuse **one** WSI representation built for `pathobench_mut_het_rcc_pbrm1` -- adding BAP1/SETD2 requires a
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
- **representation-cache status** (updated 2026-09-30): COMPLETE, cache key
  `ucla_lung_v1`, 112/112 Full and EAF. Cache build done 2026-09-30 with the frozen exporter (`scripts/features/export_wsi_eaf_embeddings.py --dataset-key <key> --variant eaf_final --cohorts ''`); checkpoints verified by sha256 (tile `f5144983...`, WSI `507d480e...`).
- **panel result** (2026-09-30): `progression_regression` run in
  `pathobench_panel_v1` (`docs/pathobench_panel_v1.md`).
- **blocker**: none
- **tier**: CORE
- **next action**: none for caching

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
- **representation-cache status** (updated 2026-09-30): PARTIAL, cache key
  `valentino_v1`. Tile caches hold 177/178 slides, Full TITAN 176. NO
  `src01_keep15` (WSI-EAF) embeddings were generated: not needed, because both
  Valentino panel tasks are excluded by the frozen eligibility rule (below).
  Cache build done 2026-09-30 with the frozen exporter (`scripts/features/export_wsi_eaf_embeddings.py --dataset-key <key> --variant eaf_final --cohorts ''`); checkpoints verified by sha256 (tile `f5144983...`, WSI `507d480e...`).
- **panel decision (FINAL, 2026-09-30, thresholds unchanged)**:
  `valentino_msi` (131 vs 5 cases) and `valentino_molecular_subtype` (87 vs 9)
  REMAIN EXCLUDED from the panel classification (minority-class unique cases in
  the union of test folds < 10). Additionally `valentino_msi` is data-blocked by
  2 slides (`0004-029`: no usable tissue / no tile cache; `0004-020`: a 1-tile
  slide that crashes the frozen TITAN in the Full cache), which also block
  `OS_VALENTINO` / `PFS_VALENTINO` via the same split. Data cannot unblock this.
- **registry discrepancy (known, not edited)**: `configs/registry/tasks.toml`
  declares `pathobench_valentino_molecular_subtype` as multiclass, but the
  official split on disk is binary ('No RAS/BRAF' 87 vs 'RAS/BRAF' 9); the panel
  evaluator uses the observed type. To be corrected in the next registry
  revision.
- **blocker (survival)**: survival evaluator is `NOT_READY` (no resolvable PathoBench
  CoxNet hyperparameter spec, `sksurv`/`lifelines` not installed -- see
  `docs/wsi_evaluation.md` Section 20/22) for OS and PFS specifically;
  MSI and molecular_subtype are classification and not blocked by this
- **tier**: CORE (MSI, OS) / EXTENDED (molecular_subtype, PFS)
- **next action**: none via data (see panel decision above); the survival
  evaluator status for OS/PFS is unchanged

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
- **representation-cache status**: none (2026-09-30); blocked upstream of caching
- **readiness audit (2026-09-30, CPU-only)**: `results/audits/surgen_readiness/`
  (manifest `surgen_extraction_manifest.csv`). CZI reader
  `src/wsi_pipeline/czi_reader.py` (pylibCZIrw 6.1.0, lazy optional import; NOT
  installed in `eaf_env`, validated in an isolated venv: `pip install pylibCZIrw
  numpy pillow lxml`). Opens 423/427 raw CZI; 4 truncated downloads (T072, T075,
  T079, T091; T091 is also in OS) need re-download. All slides 40x, ~0.1112
  um/px, Bgr24, 2.9-56 Gpx, 8-10 pyramid levels; 1.78 TB raw. TRIDENT already
  supports CZI natively (`CZIWSI`, pylibCZIrw). Minimal changes still needed
  (NOT done): install pylibCZIrw in the runtime env, add `"czi"` to
  `raw_manifest._FORMAT_EXTENSIONS`, same recipe (`--mag 20 --patch-size 512`;
  20x needs downsample ~4.497, TRIDENT reads level 2 and resizes ~1.124).
- **mapping (updated 2026-09-30)**: exact-id 100% for all 5 tasks. 5-fold, each
  case tested once. N: braf 388 cases (0:346, 1:42), mmr 389 (0:359, 1:30), ras
  389 (0:251, 1:138), died_within_5_years 387 (0:242, 1:145), OS 144 (all
  events, 0 censored). Frozen-rule preview: all primary. (Supersedes the
  "UNVERIFIED" entries above, which were true when written.) Split `case_id`
  loses leading zeros for ids < 100: join on integer or `slide_id`.
- **OS status**: all 144 rows are deceased (time-to-death among deceased,
  selected on the outcome); KM censoring distribution identically 1, so Uno C =
  Harrell C (restricted by tau) and IBS = plain Brier integral (verified
  numerically, difference 0.0). Recommended status
  `survival_uncensored_selected_on_event` (secondary/exploratory); C-index is
  valid only as rank concordance among deceased and is not comparable to
  censored OS (TCGA, Valentino).
- **label notes**: `died_within_5_years` = died during observation (161 deaths,
  incl. 9 after 5 years). 10 RAS split rows are labelled 0 despite a mutation in
  `SR386_labels.csv` (all `kras_codon_117` FAIL: probable false negatives).
- **cost estimates (not measured)**: ~1.04 M tiles, ~3.2 GB CONCH cache, ~1.9 h
  CONCH GPU time for 423 slides; segmentation/decode time unmeasured and likely
  dominant.
- **blocker**: CZI ingestion not wired into the runtime env (see minimal changes)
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
- **locally matched** (audit 2026-09-30, `results/audits/panda_readiness/`,
  CPU-only; supersedes the earlier ~1827/9555 prior-audit figure): 2032 local
  tiffs = 1827 official + 205 not in the official split; 7728 official slides
  missing (766 test, 6962 train). The local subset is a contiguous alphabetical
  id block (first ~19.1% of official ids; id-prefix permutation p=0.0001) with
  no detectable ISUP/provider bias (permutation p=0.677/0.795). Test coverage
  19.7% (188/954), train 19.1%; smallest local test class ISUP5 = 16 cases.
  Exploratory-use criteria fixed before reading results (C1 test coverage>=50%,
  C2 every class>=20 local test cases, C3-C5 permutation p>=0.05 for
  ISUP/provider/id-prefix, C6 train coverage>=50%) are NOT all met: not eligible
  even as exploratory. A valid benchmark needs the full official split (~268 GB,
  7728 slides); completing only the test set ~26.5 GB. Manifest:
  `panda_missing_manifest.csv`.
- **task type**: 6-class ISUP grade (0-5)
- **status**: `INCOMPLETE_DOWNLOAD`
- **mapping**: `PARTIAL` (subset only)
- **tier**: `EXTENDED_PENDING_DATA`
- **explicit rule**: the reduced local subset must **not** be included in
  `pathobench_core_v1` under any circumstances (partial-N would silently
  change the benchmark's statistical power/composition)
- **next action**: complete the official 9555-slide download (only after SURGEN; needs the full split) before any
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
| BRACS | CORE / EXTENDED | SVS | VERIFIED (547/547) | slidelevel_coarse (core), slidelevel_fine (ext) | none; caches complete 547/547 (2026-09-30), panel-evaluated |
| MUT-HET-RCC | CORE / EXTENDED | SVS | VERIFIED (1291/1291) | PBRM1 (core), BAP1, SETD2 (ext) | none; caches complete 1307 (2026-09-30), panel-evaluated |
| UCLA Lung | CORE | NDPI | VERIFIED (112/112) | progression_regression | none; caches complete 112/112 (2026-09-30), panel-evaluated |
| Valentino (.tif) | CORE / EXTENDED | TIF | VERIFIED (136-170/178-set) | valentino_msi, OS (core); molecular_subtype, PFS (ext) | survival evaluator NOT_READY (OS/PFS only); msi/molecular_subtype EXCLUDED from panel (minority < 10); msi + OS/PFS data-blocked by 2 slides; tile caches 177/178 |
| SURGEN (SR386) | EXTENDED_HIGH_PRIORITY | CZI | exact-id 100% for all 5 tasks (2026-09-30 audit) | OS, died_within_5_years, braf/mmr/ras mutant | CZI reader not installed in runtime env; 4 truncated files; no cache |
| Valentino BRAF | EXTENDED | CZI | UNVERIFIED | grading, mmr, tils, synapto, lymphovas_invasion | NEEDS_CZI_READER |
| Valentino MISSONI | AUXILIARY | CZI | NON_PATHOBENCH | none | no task defined |
| CPTAC_EXT (6 cohorts) | EXTENDED | DICOM | PARTIAL/UNVERIFIED_SLIDE_ID | ccrcc_dhmc, hnsc, pda, gbm, ov, ucec (not yet registered) | NEEDS_DICOM_MAPPING |
| DHMC LUAD | EXTENDED | archive_zip | PARTIAL/UNVERIFIED_RAW_ID | growth-pattern subtype (5-class) | NEEDS_EXTRACTION |
| DHMC CCRCC | EXTENDED | archive_zip | PARTIAL/UNVERIFIED_RAW_ID | cptac_ccrcc_dhmc/OncoTreeCode | NEEDS_EXTRACTION |
| PANDA | EXTENDED_PENDING_DATA | TIFF | PARTIAL (1827/9555 official, 19.1%; audited 2026-09-30, not eligible) | isup_grade (6-class) | INCOMPLETE_DOWNLOAD |
| MULTISCANNER | AUXILIARY | unspecified | NON_PATHOBENCH | none defined | n/a |
| COMET | AUXILIARY | NDPI | NON_PATHOBENCH | none defined | n/a |

Other extension candidates (audited 2026-09-30, unchanged, not benchmarkable now):
DHMC LUAD (raw zips not extracted; smallest class 5), DHMC ccRCC (PNG,
cohort-confounded), CPTAC extended DICOM (mapping incomplete; slides mapping to
tissue slides: ccRCC 122/245, GBM 119/243, HNSCC 142/256, OV 0/160, PDA 134/242,
UCEC 52/93).

## 5. Representation reuse (dataset-level, not task-level)

Preprocessing and WSI-level inference are keyed on **(dataset, representation)**,
never on (task, representation) -- see `docs/wsi_evaluation.md` Section 14
and `src/wsi_pipeline/metadata_registry.py::resolve_legacy_teacher_cache_dir`/
`resolve_legacy_tile_cache_dir`. Concretely:

- **Status (2026-09-30)**: caches are built for BRACS, MUT-HET-RCC and UCLA Lung
  (complete), Valentino (tile caches only, no WSI-EAF), not for SURGEN.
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

(Historical, dated 2026-09-25: this describes the registry pass only. On 2026-09-30 the
CPU-only audits listed in the panel doc were run against the live store, and the
caches for BRACS, MUT-HET-RCC, UCLA Lung were built; see the dataset sections above
and `docs/pathobench_panel_v1.md`. Entries still marked `UNVERIFIED` above were not
re-audited.)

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
