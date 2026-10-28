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

- **Readiness state (final, from 2026-10-02)**: the registry
  `configs/registry/pathobench_readiness_v1.csv` is the source of truth; see
  `docs/pathobench_readiness.md`. Four states:
  - `ready`: data, mapping and reading verified; extraction/evaluation can proceed.
  - `ready_for_gpu_extraction`: all CPU-verifiable checks pass; only GPU feature
    extraction remains.
  - `blocked_data`: missing or unusable data or tooling (e.g. no decoder, no MPP,
    incomplete download); the next action is a DATA action.
  - `excluded_by_protocol`: excluded by a frozen protocol rule (e.g. DHMC-LUAD
    minority class < 10). This is a protocol fact, not an infrastructure gap.
- **Mapping** (historical vocabulary, superseded where a readiness state exists):
  `VERIFIED` / `PARTIAL` / `UNVERIFIED` / `NON_PATHOBENCH`
- **Preprocessing** (historical vocabulary, superseded where a readiness state
  exists): `SUPPORTED` / `NEEDS_CZI_READER` / `NEEDS_DICOM_MAPPING`
  / `NEEDS_EXTRACTION` / `INCOMPLETE_DOWNLOAD`
- **Evaluation tier**: `CORE` / `EXTENDED` / `AUXILIARY`

## 1. Core datasets (pathobench_core_v1 members)

### BRACS

<!-- readiness:begin dataset=bracs -->
- **readiness (registry v1, generated)**: `ready` -- slidelevel_coarse=`ready`, slidelevel_fine=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->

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

<!-- readiness:begin dataset=mut_het_rcc -->
- **readiness (registry v1, generated)**: `ready` -- BAP1_mutation=`ready`, PBRM1_mutation=`ready`, SETD2_mutation=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->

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

<!-- readiness:begin dataset=ucla_lung -->
- **readiness (registry v1, generated)**: `ready` -- progression_regression=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->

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

<!-- readiness:begin dataset=valentino -->
- **readiness (registry v1, generated)**: `mixed` -- OS_VALENTINO=`ready`, PFS_VALENTINO=`ready`, valentino_molecular_subtype=`excluded_by_protocol`, valentino_msi=`excluded_by_protocol`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->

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
  `valentino_v1`. Tile caches hold 177/178 slides, Full TITAN 176, WSI-EAF
  `src01_keep15` 176 (written 2026-10-02 10:19; the 2026-10-08 re-run of the
  exporter only re-audited pairing, `0004-020` skipped as a degenerate 1-tile
  slide). The earlier statement "no `src01_keep15` embeddings" (2026-09-30) is
  superseded. Since 2026-10-09 TITAN caches record the per-slide `patch_size_level0` (lattice step) in each slide's metadata.
  Cache build done 2026-09-30 with the frozen exporter (`scripts/features/export_wsi_eaf_embeddings.py --dataset-key <key> --variant eaf_final --cohorts ''`); checkpoints verified by sha256 (tile `f5144983...`, WSI `507d480e...`).
- **panel decision (FINAL, 2026-09-30, thresholds unchanged)**:
  `valentino_msi` (131 vs 5 cases) and `valentino_molecular_subtype` (87 vs 9)
  REMAIN EXCLUDED from the panel classification (minority-class unique cases in
  the union of test folds < 10). Additionally `valentino_msi` is data-blocked by
  2 slides (`0004-029`: no usable tissue / no tile cache; `0004-020`: a 1-tile
  slide that crashes the frozen TITAN in the Full cache). UPDATE 2026-10-08:
  these 2 slides do NOT block `OS_VALENTINO` / `PFS_VALENTINO` (survival tasks
  run on 168 / 167 paired cases, coverage 0.988 >= 0.98); see
  `pathobench_extension_v1/valentino_surv` in `docs/pathobench_panel_v1.md`.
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

<!-- readiness:begin dataset=surgen_sr386 -->
- **readiness (registry v1, generated)**: `ready` -- OS=`ready`, braf_mutant_binary=`ready`, died_within_5_years=`ready`, mmr_loss_binary=`ready`, ras_mutant_binary=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->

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
- **preprocessing**: `SUPPORTED` since 2026-10-02 (historical value `NEEDS_CZI_READER`): `pylibCZIrw==6.1.0` is
  installed in `eaf_env` and pinned in `environment.yml`; `raw_manifest` handles `.czi`; the tile-cache step reads CZI
  through `czi_reader.read_region`/`read_window` (validated pixel-exact vs TRIDENT `CZIWSI` on 9 real windows,
  `results/audits/surgen_czi_read_validation/`)
- **representation-cache status**: none (no Full and no EAF cache yet); the state is `ready_for_gpu_extraction`, see the
  generated registry block above
- **readiness audit (2026-09-30, CPU-only)**: `results/audits/surgen_readiness/`
  (manifest `surgen_extraction_manifest.csv`). CZI reader
  `src/wsi_pipeline/czi_reader.py` (pylibCZIrw 6.1.0, lazy optional import; NOT
  installed in `eaf_env`, validated in an isolated venv: `pip install pylibCZIrw
  numpy pillow lxml`). Opens 423/427 raw CZI; 4 truncated downloads (T072, T075,
  T079, T091; T091 is also in OS) need re-download. All slides 40x, ~0.1112
  um/px, Bgr24, 2.9-56 Gpx, 8-10 pyramid levels; 1.78 TB raw. TRIDENT already
  supports CZI natively (`CZIWSI`, pylibCZIrw). Done 2026-10-02: pylibCZIrw installed + pinned in `eaf_env`,
  `"czi"` added to `raw_manifest._FORMAT_EXTENSIONS`, CPU smoke
  `scripts/evaluation/smoke_czi_runtime.py` (5 real slides: width/height/origin/MPP identical to TRIDENT `CZIWSI`).
  **Geometry verdict (2026-10-02, `results/audits/surgen_patch_geometry/`)**: TRIDENT buckets these slides as 80x, so the
  window is 2048 px at level 0 (read at pyramid level 2, no resize; effective 0.445 um/px, FOV 227.8 um = -11% vs 256 um,
  the same convention as Valentino); the earlier statement "20x needs ~4.497 + resize 1.124" was the nominal calculation,
  not what TRIDENT does. The reference command's `--patch-size-level0 512` is WRONG for SURGEN: TITAN's grid is contiguous
  only with **2048** (512 would give a 4x sparse grid), so the Full teacher AND the EAF exporter
  must use 2048 (since 2026-10-09 both default to the per-slide lattice step, so no flag is needed). OpenSlide cannot open these CZI (JPEG XR): the tile-cache step has a pylibCZIrw branch (validated).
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
- **blocker**: none on the CPU side (2026-10-02). Open points that need a GPU/model run: segmenter choice for CZI H&E
  (grandqc per the reference script; HEST fallback, neither validated on CZI), CONCH/TITAN behaviour at the -11% FOV and the
  contiguous 2048 grid vs the 512 training geometry, TRIDENT wall time on 20-56 Gpx slides, multi-worker load of a per-worker
  CZI handle. The 4 truncated files (T072, T075, T079, T091) are excluded from the manifests (coverage >= 0.989 per task).
- **tier**: **EXTENDED_HIGH_PRIORITY**
- **reason for priority**: one preprocessing integration (a CZI reader, now done) unlocks five endpoints on the same
  427-slide WSI corpus -- OS, died_within_5_years, braf_mutant_binary, mmr_loss_binary, ras_mutant_binary all reuse one
  dataset representation once it exists
- **next action**: run `python scripts/evaluation/smoke_czi_runtime.py`, then the GPU sequence in the registry row
  (`surgen_next_commands.sh` under `results/audits/pathobench_readiness/surgen_v2/`): TRIDENT seg+coords, `eaf.py cache tile` full +
  pruned (now with the CZI read branch), `cache_wsi_teacher.py ...`,
  `export_wsi_eaf_embeddings.py --dataset-key surgen_v1 ...` (per-slide step 2048 by default since 2026-10-09). Optional data action: re-download the 4
  truncated files (~21.4 GB, BioStudies S-BIAD1285, resumable) to restore full coverage.
- **UPDATE 2026-10-10**: extracted (per-slide TITAN `patch_size_lv0`) and evaluated Full vs EAF with the fixed
  Patho-Bench probe: `pathobench_extension_v1/surgen/20261010T092957Z__full_vs_eaf_keep15`; numbers in
  `docs/pathobench_panel_v1.md` (Extension: SURGEN).

### Valentino BRAF subcohort

<!-- readiness:begin dataset=valentino_braf_missoni -->
- **readiness (registry v1, generated)**: `ready` -- braf_grading=`ready`, braf_lymphovas_invasion=`ready`, braf_mmr=`ready`, braf_synapto=`ready`, braf_tils=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->

- **dataset_id**: `valentino_braf_missoni` (raw_path covers both `BRAF/` and
  `MISSONI/` subfolders under `valentino_v1/wsi`; this entry covers `BRAF/` only)
- **raw format**: CZI
- **raw slide count**: 234 BRAF CZI files
- **available tasks**: `braf_grading`, `braf_mmr`, `braf_tils`,
  `braf_synapto`, `braf_lymphovas_invasion` -- all newly registered
  (`pathobench_valentino_braf_*`)
- **mapping (audit 2026-10-02)**: splits exist under `pathobench_v1/splits/crc_outcomes`
  and map exactly by slide id to the 234 BRAF CZI files; case coverage 0.991-0.993
- **unusable files**: 7 of the 349 CZI files (BRAF + MISSONI) are unusable: 6
  truncated (`066_BF_PD_P1`, `075_BP_PD_M1`, `130_CM_PD_P1`, `294_MC_OMTO_M1`,
  `652_GM_PD_P1` in BRAF; `106_MM_TO_M2` in MISSONI) and `182_FA_PD_P1` is an HTML
  page, not a CZI. Only `652_GM_PD_P1` is in a split. Audit 2026-10-20 (all 234 BRAF CZI): 5 BRAF files fail to open (the 5 truncated ones above) and `041_BPG_PD_P1`, `312_MG_PD_P1` open but their metadata XML is truncated (no MPP); none of these two is in a task manifest. The extraction set is therefore the 136 task slides (union of the 5 task manifests = 137 minus `652_GM_PD_P1`); the other 97 BRAF CZI (M1/M2/M3 metastasis files, extra P1) are in no task and are NOT extracted
- **MPP (verified 2026-10-20 from the CZI headers)**: 0.1111224 um/px, isotropic, on all 229 of the 234 BRAF CZI that open (range min = max); pixel type Bgr24; 10 pyramid levels at most (stored 2x pyramid). TRIDENT buckets this as 80x, so the 20x/512 px window is 2048 px at level 0 (effective 0.445 um/px; per-slide lattice step 2048, the same convention as SURGEN and Valentino); the earlier "4.5x non-integer downsample" was the nominal calculation. 154/229 files are multi-scene (up to 54 scenes) with a negative global origin; `czi_reader` and TRIDENT `CZIWSI` both translate by the total bounding rectangle (checked pixel-identical on 9 windows of 3 multi-scene slides; TRIDENT coords of all 136 task slides read cleanly, mean black-void fraction of sampled tiles about 1%)
- **readiness state** (2026-10-22): `ready` for all 5 BRAF tasks (Full + EAF caches complete for 136/136 task slides; was `ready_for_gpu_extraction` until the extraction of 2026-10-20/21)
- **preprocessing**: same CZI constraints as SURGEN: `pylibCZIrw` is installed
  in `eaf_env` (2026-10-02); the tile-reading CZI path and the per-slide `patch_size_level0`
  geometry are the ones validated for SURGEN and apply identically here
- **blocker** (historical, superseded): "CZI reader (same as SURGEN)"
- **UPDATE 2026-10-20**: TRIDENT seg (GrandQC, CPU fp32) + coords (20x, 512 px, 0 overlap) done for the 136 task slides (`patch_size_level0` 2048 on all, 182-15581 tiles/slide). The 2026-10-17 GPU chain failed in seconds because `src/wsi_pipeline/preprocess.py` launched TRIDENT with the bare name `python` (base interpreter without openslide under nohup); it now uses `sys.executable`. Full/EAF/EAGLE caches and the evaluation were produced by the unattended chain (`logs/wsi_baselines_v1/vbraf_extract_20261020T100709/`, `FINAL_SUMMARY.md`)
- **UPDATE 2026-10-21 (extracted and evaluated)**: 12 caches under `caches/{tile_eaf,wsi_eaf}/valentino_braf_v1` with 136/136 slides each (Full CONCH v1.5 + TITAN, Tile-EAF src02_keep15 + WSI-EAF src01_keep15, EAGLE original k25/k100/k400, EAGLE + Virchow2 Tile-EAF k25/k100/k400); the only slide not extracted is the truncated `652_GM_PD_P1` (in all 5 task manifests). No task excluded. Mean primary metric over the 5 tasks (AUROC; macro one-vs-rest for grading): Full 0.717, EAF 0.719, EAGLE original 0.746 / 0.762 / 0.741 (k25 / k100 / k400), EAGLE + V2-EAF 0.742 / 0.754 / 0.734. Only one paired delta vs Full has a 95% CI above zero (TILs, EAGLE original k100, +0.105 [+0.013, +0.192]); 110-134 cases per task. Per-task table and paired deltas: `docs/pathobench_panel_v1.md` (Extension: Valentino-BRAF)
- **tier**: EXTENDED

### Valentino MISSONI subcohort

- **dataset_id**: not separately registered (falls under
  `valentino_braf_missoni`'s `MISSONI/` path)
- **raw format**: CZI
- **raw slide count**: 115 (one file, `106_MM_TO_M2`, truncated and unusable;
  audit 2026-10-02)
- **PathoBench mapping**: **none** -- no split maps to the 115 MISSONI files
  (verified 2026-10-02); MISSONI matters for no task. Do not conflate with the
  PathoBench Valentino tasks (`valentino_msi`/`OS_VALENTINO`/etc., which
  belong to the separate `valentino` dataset/`crc_outcomes` split family)
- **mapping**: `NON_PATHOBENCH`
- **tier**: `AUXILIARY` (not registered as a PathoBench task in this pass)

### CPTAC extended DICOM cohorts (CPTAC_EXT)

<!-- readiness:begin dataset=cptac_ccrcc -->
- **readiness (registry v1, generated)**: `ready` -- BAP1_mutation=`ready`, Immune_class=`ready`, OS=`ready`, PBRM1_mutation=`ready`, VHL_mutation=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->
<!-- readiness:begin dataset=cptac_gbm -->
- **readiness (registry v1, generated)**: `ready` -- EGFR_mutation=`ready`, Immune_class=`ready`, TP53_mutation=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->
<!-- readiness:begin dataset=cptac_hnscc -->
- **readiness (registry v1, generated)**: `ready` -- CASP8_mutation=`ready`, Histologic_Grade=`ready`, Immune_class=`ready`, OS=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->
<!-- readiness:begin dataset=cptac_ov -->
- **readiness (registry v1, generated)**: `ready` -- Immune_class=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->
<!-- readiness:begin dataset=cptac_pda -->
- **readiness (registry v1, generated)**: `ready` -- Immune_class=`ready`, OS=`ready`, SMAD4_mutation=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->
<!-- readiness:begin dataset=cptac_ucec -->
- **readiness (registry v1, generated)**: `ready` -- CTNNB1_mutation=`ready`, Immune_class=`ready`, PTEN_mutation=`ready`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->

- **dataset_ids**: `cptac_ccrcc`, `cptac_gbm`, `cptac_hnsc`, `cptac_ov`,
  `cptac_pda`, `cptac_ucec` (all already declared in `datasets.toml`,
  `availability = "partial"`)
- **local source**: `datasets/downstream/wsi_level/cptac_v1_ext/raw/cptac_*`
- **raw format**: DICOM
- **header index (2026-10-02)**: full index of 20,587 instances / 3,296 tissue
  series. MPP valid on all 3,296 series (~0.494 um/px; OV 0.2501)
- **mapping (2026-10-02)**: ccRCC/GBM/HNSCC/PDA/UCEC map 100% of split slides by
  exact id (split `slide_id` == `ContainerIdentifier`, `case_id` == `PatientID`).
  This **CORRECTS** the earlier partial figures (e.g. ccRCC 122/245) which came
  from probing only the first file of each series
- **OV**: split `slide_id` = `PatientID`-`ContainerIdentifier`. The composite rule
  `patient_id_plus_container_identifier` was **ACCEPTED on 2026-10-02 under a
  Check-3 gate that was REVISED AFTER the first run**: the first run rejected it
  because the gate required `SpecimenIdentifier` agreement, which identifies the
  specimen/block and not the slide (58/160). The revised gate requires at least 2
  independent fields at >= 0.99 (PatientID dir/header, StudyInstanceUID,
  SeriesInstanceUID, intra-series uniformity: all 160/160). The revision was decided
  after seeing the data and is recorded in the `cptac_ov_mapping_v2` provenance; the
  rejected run is preserved. Result: 160/160 slides and 51/51 cases mapped; manifest
  v2 carries `mapping_rule` on every row
- **former blocker (2026-10-02, RESOLVED 2026-10-20)**: "no DICOM SM decoder in the pipeline". OpenSlide 4.0.1 (the
  eaf_env library) reads DICOM SM natively -- JPEG baseline, JPEG 2000 and uncompressed frames -- from ANY instance of a
  series directory; no `wsidicom`/`pylibjpeg` is needed. The `decoder_ok=False` of the readiness audit only reflected
  the missing Python codecs, not OpenSlide. Three real problems were found and fixed by the adapter
  `src/wsi_pipeline/dicom_sm.py` (CPU, tested in `tests/wsi_pipeline/test_dicom_sm.py` on 1 JPEG and 1 JPEG 2000 slide):
  1. **slide id vs file stem**: the IDC files are named by a random uuid, the splits and caches by slide id. Each slide is
     staged as `datasets/downstream/wsi_level/cptac_v1_ext/wsi_stage/<slide_id>/<slide_id>.dcm` (symlink to the level-0
     VOLUME instance) next to symlinks to the other instances of its series (OpenSlide's directory scan needs them).
     Only VOLUME instances form the pyramid; THUMBNAIL / LABEL / OVERVIEW are associated images and never tiled
     (every series: 2-4 VOLUME levels + THUMBNAIL (+ LABEL, OVERVIEW); verified level-0 size, number of levels, MPP =
     PixelSpacing and agreement of the coarsest level with the DICOM thumbnail for every slide);
  2. **JPEG 2000 colour space (OV, 112/160 slides + 1 UCEC)**: Aperio "J2K/YUV16" frames carry PhotometricInterpretation
     `YBR_ICT` without MCT in the codestream; OpenSlide returns the raw YCbCr as RGB (background salmon (242,127,126),
     tissue cyan; MAD to the DICOM thumbnail 67). `install_openslide_ybr_fix()` wraps `OpenSlide.read_region` with the
     JFIF/BT.601 full-range transform for exactly those slides (MAD 2.7, corr 0.99). It is installed by `patch_dataset` /
     `baseline_encoders` and, for TRIDENT subprocesses, by `scripts/ops/openslide_dicom_fix/sitecustomize.py` (added to
     `PYTHONPATH` by `preprocess.run_trident_preprocessing`). JPEG baseline slides are bit-identical to an independent PIL
     decode of the same frame. A J2K slide with `RGB` photometric (UCEC C3L-01925-27) needs no fix;
  3. **damaged coarse levels (3 slides)**: OV `04OV023-...`, `04OV024-...` (undecodable last tile row of the two coarsest
     RESAMPLED levels, "OpenJPEG error: Expected a SOC marker") and PDA `C3N-00198-21` (teal fill in the coarsest level,
     thumbnail MAD 13.6). OpenSlide errors are sticky, so the damaged level instances are left out of the staged
     directory (levels 0-2 / 0-1 intact; level 0 is never dropped). Listed in `manifests/cptac_v1_ext/slides_report.csv`
     (`dropped_levels`) and `stage_provenance.json`.
- **staging / tiling (2026-10-20, CPU)**: `scripts/features/stage_cptac_ext_dicom.py` stages the union of the official
  split slides of the 6 cohorts: **1243 slides** (ccRCC 245, GBM 243, HNSC 259, OV 160, PDA 242, UCEC 94) -> 1243 verified,
  0 skipped (`manifests/cptac_v1_ext/`). TRIDENT segmentation: GrandQC on CPU in fp32
  (`scripts/features/trident_seg_cpu_fp32.py`; TRIDENT's hard-coded fp16 is pathologically slow on CPU), 3 shards,
  ~3.7 h; no empty tissue mask, so no HEST fallback. Coordinates: 20x / 512 px / no overlap
  (`datasets/.../cptac_v1_ext/artifacts/trident/20x_512px_0px_overlap/patches`), **1,499,970 tiles**
  (`scripts/evaluation/audit_cptac_ext_geometry.py`: 1243/1243 with coords, attribute `patch_size_level0` == predicted ==
  empirical lattice step, all on the lattice and inside the slide). Per-slide geometry: ccRCC/GBM/HNSC/PDA/UCEC at
  MPP 0.4942-0.5031 -> 20x bucket, `patch_size_level0` = TITAN `patch_size_lv0` = 512 (window 253-258 um instead of
  256 um, -1.2% .. +0.6%); OV at MPP 0.2501 -> 40x bucket, 1024 (read at level 0 and resized x0.5, exact 0.5 um/px)
  -- 1083 slides use 512 and 160 use 1024, so the hard-coded 512 would have been wrong for OV. One slide is outside the
  nominal-magnification arithmetic of TRIDENT: UCEC `C3L-01925-27` has MPP 0.3225 (a 31x scan) but TRIDENT buckets it to
  20x, so its 512 px window is 165 um (-35.5% field of view); kept (1 of 1243 slides, listed in `geometry_check.csv`)
- **frozen eligibility previews**: 10 tasks are secondary_low_power-class minority
  (e.g. HNSCC CASP8, 11 cases); none excluded
- **audit/manifests**: `results/audits/pathobench_readiness/{cptac_ext,cptac_ov_mapping,cptac_ov_mapping_v2}/`;
  `$EAF_WSI_ROOT/manifests/pathobench_readiness_v1/cptac_ext/` and `.../v2/cptac_ov/`
- **registered tasks (2026-10-20)**: the 19 rows of the six cohorts above (`cptac_ccrcc`, `cptac_gbm`, `cptac_hnsc`, `cptac_ov`,
  `cptac_pda`, `cptac_ucec`; Immune_class, mutations, OS, Histologic_Grade). `cptac_ccrcc_dhmc`/`OncoTreeCode` stays unregistered
  and `blocked_data` (DHMC flat PNGs without pyramid/MPP, cohort-confounded); other endpoints of these families in the local
  PathoBench splits are not enumerated here
- **mapping** (historical vocabulary): `PARTIAL`/`UNVERIFIED_SLIDE_ID` and
  `NEEDS_DICOM_MAPPING` are superseded by the audit above; the header/manifest
  reconciliation blocker is resolved
- **extraction and evaluation (2026-10-20/22)**: group `cptac_ext` of `configs/registry/pathobench_extension.toml` (cache key
  `cptac_v1_ext`, 19 tasks registered in `tasks.toml`). Ten caches with 1243/1243 slides each (Full CONCH v1.5 + TITAN,
  Tile-EAF src02_keep15 + WSI-EAF src01_keep15, EAGLE original k25/k100/k400, EAGLE + Virchow2 Tile-EAF k25/k100/k400), 0 slides
  skipped, no task excluded (12 primary, 7 `secondary_low_power`). GPU time (one lock, sequential): CONCH ~5 h, Tile-EAF ~16 h
  (JPEG 2000 reads of the OV slides dominate), TITAN 15 min, WSI-EAF 11 min, EAGLE pre-pass 45 min, EAGLE original 66 min,
  EAGLE + V2-EAF 48 min. Mean primary metric over the 19 tasks (AUROC / macro one-vs-rest AUROC / Uno C): Full 0.633, EAF 0.626,
  EAGLE original 0.633 / 0.634 / 0.626 (k25 / k100 / k400), EAGLE + V2-EAF 0.625 / 0.625 / 0.616. The paired deltas vs Full have
  wide CIs (93-107 cases per cohort, 51 for OV); 1 task has a CI above zero and 2 below for EAF, 1 and 2 for EAGLE + V2-EAF k400,
  none for EAGLE + V2-EAF k25/k100. Per-task table: `docs/pathobench_panel_v1.md` (Extension: CPTAC extended); raw summary
  `logs/wsi_baselines_v1/cptac_ext_20261020T094939/FINAL_SUMMARY.md`
- **tier**: EXTENDED
- **state**: all 19 rows `ready` (2026-10-22, `cptac_ext_ready_v2`)

### DHMC LUAD

<!-- readiness:begin dataset=dhmc_luad -->
- **readiness (registry v1, generated)**: `excluded_by_protocol` -- label=`excluded_by_protocol`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->

- **dataset_id**: `dhmc_luad`
- **local source**: `datasets/downstream/wsi_level/dhmc_luad_v1`
- **raw format**: `archive_zip`, 4 archive parts; extracted 2026-10-02 (143 tif,
  55.36 GB uncompressed, CRC32 verified) into
  `$EAF_WSI_ROOT/datasets/downstream/wsi_level/dhmc_luad_v1/wsi_extracted/`;
  pyramidal BigTIFF, OpenSlide reads 143/143
- **PathoBench mapping**: `dhmc_luad/label` -- **5-class histological
  growth-pattern subtype** (Acinar / Lepidic / Micropapillary / Papillary /
  Solid). This is a nominal subtype label, **not an ordinal grading task** --
  do not describe it as grading anywhere downstream
- **MPP**: the embedded TIFF MPP is an unusable placeholder (1000 um/px); MPP is
  taken from the vendor MetaData CSV (~0.5028 um/px, 20x). A first run with a bogus
  MPP was superseded (kept as `*_superseded_bogus_mpp_run1`)
- **mapping (2026-10-02)**: exact-id 143/143; 5 folds, each case tested once;
  classes Acinar 59, Lepidic 19, Micropapillary 9, Papillary 5, Solid 51
- **readiness state**: `excluded_by_protocol` -- the frozen rule (minority class
  < 10) excludes it (Papillary 5, Micropapillary 9). This is a **PROTOCOL fact**
  (frozen class threshold), **not an infrastructure gap**: data, mapping and reading
  all work
- **audit/manifests**: `results/audits/pathobench_readiness/dhmc_luad/`;
  `$EAF_WSI_ROOT/manifests/pathobench_readiness_v1/dhmc_luad/`
- **tier**: EXTENDED
- **next action**: none (excluded by protocol)

### DHMC CCRCC

<!-- readiness:begin dataset=cptac_ccrcc_dhmc -->
- **readiness (registry v1, generated)**: `blocked_data` -- OncoTreeCode=`blocked_data`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->

- **dataset_id**: `dhmc_ccrcc`
- **local source**: `datasets/downstream/wsi_level/dhmc_ccrcc_v1`
- **raw format**: `archive_zip`, 11 archive parts (563 PNG members, 94.5 GB, md5
  verified, deliberately **not extracted**)
- **PathoBench mapping**: `cptac_ccrcc_dhmc/OncoTreeCode`
- **audit (2026-10-02)**: registry state `blocked_data`. All PNG are flat images
  without pyramid or MPP. Of 871 split rows, 467 are DHMC PNGs (mapped 467/467 but
  0 usable) and 404 are CPTAC C3L/C3N DICOM rows, of which 211 map to tissue
  VOLUME series and 193 do not. Usable coverage 211/871 = 0.242 < 0.98. Subtype is
  confounded with cohort (Cramer's V 0.315 over unique cases; all non-clear-cell
  cases are DHMC). Outputs in `results/audits/pathobench_readiness/`
  (see `docs/pathobench_readiness.md`).
- **mapping** (historical vocabulary): `PARTIAL`/`UNVERIFIED_RAW_ID` superseded by
  the audit above
- **tier**: EXTENDED
- **next action**: DATA -- obtain the original pyramidal DHMC WSIs with MPP; ~45.7 GB
  estimated DICOM series for the 193 unmapped CPTAC rows

### PANDA

<!-- readiness:begin dataset=panda -->
- **readiness (registry v1, generated)**: `blocked_data` -- isup_grade=`blocked_data`. Source of truth: `configs/registry/pathobench_readiness_v1.csv`.
<!-- readiness:end -->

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
- **readiness audit (2026-10-02)**: state `blocked_data`. Criteria C1, C2, C5, C6
  fail, so the local subset is not usable even as exploratory. Manifests frozen in
  `$EAF_WSI_ROOT/manifests/pathobench_readiness_v1/panda/`. A resumable, verified
  downloader exists (`scripts/data/download_panda_resumable.py`; dry-run by default,
  `--execute` required; **NOT executed**). Completing the full split is ~268 GB
  (261-274); test only ~26.5 GB.
- **status** (historical vocabulary): `INCOMPLETE_DOWNLOAD`
- **mapping**: `PARTIAL` (subset only)
- **tier**: `EXTENDED_PENDING_DATA`
- **explicit rule**: the reduced local subset must **not** be included in
  `pathobench_core_v1` under any circumstances (partial-N would silently
  change the benchmark's statistical power/composition)
- **next action** (DATA action, requires the full split): `python
  scripts/data/download_panda_resumable.py --role test --execute`, then
  `--role train --execute`, before any publication-grade evaluation; no task
  registered for PANDA in this pass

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
| Valentino BRAF | EXTENDED | CZI | VERIFIED exact slide id (234 BRAF CZI; audit 2026-10-02) | grading, mmr, tils, synapto, lymphovas_invasion | state `ready_for_gpu_extraction` (5/5 tasks); CZI tile-reading path pending (see SURGEN) |
| Valentino MISSONI | AUXILIARY | CZI | NON_PATHOBENCH (no split maps to the 115 files) | none | not used by any task; not a readiness target |
| CPTAC_EXT (6 cohorts) | EXTENDED | DICOM | VERIFIED exact id (ccRCC/GBM/HNSCC/PDA/UCEC 100%); OV composite rule accepted 2026-10-02 (160/160) | 19 task rows (ccrcc, gbm, hnscc, ov, pda, ucec) | state `ready_for_gpu_extraction` (19/19, since 2026-10-20): DICOM adapter `src/wsi_pipeline/dicom_sm.py`, 1243 slides staged + tiled on CPU; extraction + evaluation (`pathobench_extension` group `cptac_ext`) queued (see the CPTAC_EXT section) |
| DHMC LUAD | EXTENDED | pyramidal BigTIFF (extracted) | VERIFIED exact id 143/143 | growth-pattern subtype (5-class) | state `excluded_by_protocol`: frozen minority<10 rule (Papillary 5, Micropapillary 9); a PROTOCOL fact, not an infrastructure gap |
| DHMC CCRCC | EXTENDED | PNG in zips (not extracted) | 467/467 DHMC rows mapped but 0 usable; usable coverage 211/871 = 0.242 | cptac_ccrcc_dhmc/OncoTreeCode | state `blocked_data`: needs original pyramidal WSIs with MPP |
| PANDA | EXTENDED_PENDING_DATA | TIFF | PARTIAL (1827/9555 official, 19.1%; audited 2026-09-30, not eligible) | isup_grade (6-class) | state `blocked_data`: download of 7728 official slides (~268 GB) not executed |
| MULTISCANNER | AUXILIARY | unspecified | NON_PATHOBENCH | none defined | n/a |
| COMET | AUXILIARY | NDPI | NON_PATHOBENCH | none defined | n/a |

Other extension candidates (registry states as of 2026-10-02, source of truth
`configs/registry/pathobench_readiness_v1.csv`; none benchmarkable now):
DHMC LUAD (`excluded_by_protocol`; extracted and mapped 143/143, but the frozen
minority<10 rule excludes it -- a protocol fact, not an infrastructure gap), DHMC
ccRCC (`blocked_data`; flat PNG without pyramid/MPP, cohort-confounded), CPTAC
extended DICOM (`ready_for_gpu_extraction`; mapping resolved, DICOM SM adapter added 2026-10-20). The earlier
2026-09-30 figures "ccRCC 122/245, GBM 119/243, HNSCC 142/256, OV 0/160, PDA 134/242,
UCEC 52/93" are SUPERSEDED (they came from probing only the first file of each
series); see the CPTAC_EXT section.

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

(HISTORICAL, dated 2026-09-25; superseded by the 2026-09-30 and 2026-10-02 audits
recorded in the dataset sections above and by `docs/pathobench_readiness.md`. The
statements below describe only the original registry pass, e.g. the DHMC archive
listings were later run and the archives extracted/inventoried. On 2026-09-30 the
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
