# pathobench_panel_v1 (frozen PathoBench panel: Full vs EAF keep15)

Status as of 2026-09-30. Frozen definition: `configs/registry/pathobench_panel.toml`
(fixed 2026-09-30, before any downstream performance was inspected; changes require
`pathobench_panel_v2`). Hardening rules: `configs/registry/pathobench_hardening.toml`
(`pathobench_hardening_v1`). Related: `docs/wsi_evaluation.md` (Section 24),
`docs/wsi_dataset_catalog.md`, `docs/methods/bracs_case_vs_slide.md`.

## 1. Panel definition (13 tasks, by family)

| Family | Task id | Split task | Status |
|---|---|---|---|
| morphology | `pathobench_bracs_coarse` | bracs/slidelevel_coarse | run |
| morphology | `pathobench_bracs_fine` | bracs/slidelevel_fine | run |
| molecular | `pathobench_mut_het_rcc_bap1` | mut_het_rcc/BAP1_mutation | run |
| molecular | `pathobench_mut_het_rcc_pbrm1` | mut_het_rcc/PBRM1_mutation | run |
| molecular | `pathobench_mut_het_rcc_setd2` | mut_het_rcc/SETD2_mutation | run |
| molecular | `pathobench_surgen_braf` | surgen_sr386/braf_mutant_binary | excluded (no cache; CZI) |
| molecular | `pathobench_surgen_mmr` | surgen_sr386/mmr_loss_binary | excluded (no cache; CZI) |
| molecular | `pathobench_surgen_ras` | surgen_sr386/ras_mutant_binary | excluded (no cache; CZI) |
| molecular | `pathobench_valentino_msi` | valentino/valentino_msi | excluded (minority-class rule) |
| molecular | `pathobench_valentino_molecular_subtype` | valentino/valentino_molecular_subtype | excluded (minority-class rule) |
| progression_outcome | `pathobench_ucla_lung_progression` | ucla_lung/progression_regression | run |
| progression_outcome | `pathobench_surgen_died_within_5_years` | surgen_sr386/died_within_5_years | excluded (no cache; CZI) |
| survival | `pathobench_surgen_os` | surgen_sr386/OS | excluded (no cache; CZI) |

There is no grading task in the official split set. CPTAC, DHMC and PANDA are not in
this tranche. Representations: `full` = Full CONCH v1.5 tiles -> full TITAN
(`titan`); `eaf_keep15` = EAF tile encoder (`src02_keep15`) -> EAF WSI encoder
(`src01_keep15`), pruned 15%.

## 2. Eligibility rules (label counts only, frozen)

- Classification: minority-class unique cases in the union of the test folds
  `< 10` -> excluded; `10-19` -> `secondary_low_power`; `>= 20` -> primary.
  (`min_minority_cases_excluded_below = 10`, `min_minority_cases_primary = 20`.)
- Survival: events `< 20` -> excluded; `20-39` -> `secondary_low_power`;
  `>= 40` -> primary. (`min_events_excluded_below = 20`, `min_events_primary = 40`.)
- A task whose Full/EAF cache covers < 98% of its split (`min_cache_coverage = 0.98`)
  is excluded and written to `exclusions.csv`; Full-only results are never reported as
  panel results.

## 3. Protocol

Official `k=all.tsv` splits only (5 = k-fold partition, 50 = independent Monte-Carlo
resamples); no validation column, so hyperparameters are fixed a priori: the official
Patho-Bench linear-probe default, `LogisticRegression(C=0.5, class_weight="balanced",
max_iter=10000)` on raw embeddings, no scaler (mahmoodlab/Patho-Bench@660e770,
`advanced_usage/configs/linprobe/linprobe.yaml`, `patho_bench/ExperimentFactory.py:82`,
`patho_bench/experiments/LinearProbeExperiment.py:71-78`). **Probe corrected 2026-10-09
to the Patho-Bench default; previous C=1+scaler results invalid.** PRIMARY aggregation: pooled
out-of-fold score per case (k-fold) or per-case mean over held-out folds
(Monte-Carlo); metrics on the pooled per-case scores; mean-over-folds is secondary
descriptive. Paired uncertainty: case-clustered bootstrap, ONE shared case draw per
replicate for Full and EAF (2000 replicates, seed 42). Delta = EAF - Full. Tasks are
not exchangeable: family summaries are descriptive, with no flat all-task mean.

## 4. Reproduce

All commands run from the repository root, CPU-only except the export step. Use
placeholders; never absolute paths.

```bash
export EAF_WSI_ROOT=<path-to-WSI-store> OMP_NUM_THREADS=8

# 1. Cache export (GPU; one call per dataset key, frozen exporter; checkpoints are sha256-verified)
for key in bracs_v1 mut_het_rcc_v1 ucla_lung_v1; do
  python scripts/features/export_wsi_eaf_embeddings.py --dataset-key "$key" --variant eaf_final --cohorts '' --device cuda:0
done

# 2. Disk audit of the panel (read-only)
python scripts/evaluation/audit_pathobench_panel.py --probe-dicom

# 3. Evaluation (dry run first, then the frozen panel)
python scripts/evaluation/evaluate_pathobench_panel.py --dry-run
python scripts/evaluation/evaluate_pathobench_panel.py

# 4. Main table and figures
python scripts/evaluation/make_pathobench_main_table.py --latest

# 5. Hardening (secondary, exploratory) and its figures
python scripts/evaluation/harden_pathobench_panel.py --run-dir <run_dir>
python scripts/evaluation/make_pathobench_hardening_report.py --hardening-dir <run_dir>__hardening_v1

# 6. BRACS case-vs-slide audit
python scripts/evaluation/audit_bracs_case_labels.py --panel-run <run_dir>

# 7. Readiness audits (metadata only)
python scripts/evaluation/audit_surgen_readiness.py --czi-site-packages <isolated venv>/lib/python3.11/site-packages
python scripts/evaluation/audit_panda_readiness.py
```

`<run_dir>` = `$EAF_WSI_ROOT/results/wsi_evaluation/pathobench_panel/pathobench_panel_v1/20261010T075207Z__full_vs_eaf_keep15`.
Flags of steps 4-5 and 7 follow each script's own `--help`; the commands above are
taken from their docstrings.

## 5. Results (run `20261010T075207Z__full_vs_eaf_keep15`)

Re-run 2026-10-10 with the fixed Patho-Bench probe (C=0.5, balanced, no scaler;
`STRICT_LINEAR_PROBE_LOGREG_KWARGS`) on caches rebuilt with per-slide TITAN
`patch_size_lv0` (`patch_geometry.titan_patch_size_lv0`; bracs, mut_het_rcc, ucla).
The earlier run `20260930T082408Z` (C=1 + scaler, legacy 512 geometry) was deleted;
its key numbers are archived in `results/wsi_evaluation/_superseded_key_numbers/`.
Training-free pruning ablations on the same panel (cls_topk `20261010T102020Z`;
rand_tok seeds 0/1/2 `20261010T102332Z`, `102645Z`, `103002Z`) are summarised in
`results/wsi_baselines_v1/frontier/prelim_20261010/prelim_ablations.md`.

6 of 13 tasks run. Delta AUROC = EAF - Full (macro-AUROC OvR for BRACS), paired 95% CI.

| Task | Delta AUROC | 95% CI |
|---|---|---|
| BRACS coarse | -0.0057 | [-0.0211, +0.0098] |
| BRACS fine | -0.0125 | [-0.0242, -0.0000] |
| Mut-Het-RCC BAP1 | -0.0176 | [-0.0332, -0.0011] |
| Mut-Het-RCC PBRM1 | +0.0002 | [-0.0139, +0.0139] |
| Mut-Het-RCC SETD2 | +0.0303 | [+0.0128, +0.0485] |
| UCLA progression_regression | -0.0371 | [-0.1009, +0.0355] |

Positive deltas are differences on this benchmark, not a causal improvement claim.

## 6. Hardening summary (`..._hardening_v1/`, secondary exploratory analysis)

- Bootstrap p and BH/Holm over the 6 primary Delta AUROC: q_BH = SETD2 0.018
  (only survivor at 0.05, also under Holm); BRACS fine 0.100, BAP1 0.100,
  BRACS coarse 0.624, PBRM1 0.960, UCLA 0.474 (not). Over the 4 binary Delta AUPRC
  only SETD2 (q = 0.004).
- Retention R = (AUROC_EAF - 0.5) / (AUROC_Full - 0.5), reported only if
  AUROC_Full - 0.5 >= 0.10: BAP1 0.95, PBRM1 1.00, SETD2 1.14, UCLA 0.87;
  multiclass R not defined.
- Mechanical heterogeneity classes (rule in `configs/registry/pathobench_hardening.toml`;
  narrow CI width 0.06, large effect 0.10): BRACS coarse preserved, BRACS fine
  modest_degradation, BAP1 modest_degradation, PBRM1 preserved, SETD2
  positive_delta, UCLA uncertain_wide_ci.
- Signed effects cancel within the molecular family: sum|Delta| = 0.048 vs
  |sum Delta| = 0.013.

**Conclusion (supported by the explicit check in the config):**

PathoBench shows heterogeneous task-specific retention rather than a systematic performance collapse.

BRACS case structure (`docs/methods/bracs_case_vs_slide.md`, audit
`results/audits/bracs_case_labels/20260930T083831Z/`): the official split is
case-disjoint in all 5 folds of both tasks; 114 of 189 cases have more than one
slide; labels disagree inside a case for 56 cases/298 slides (coarse) and 78
cases/374 slides (fine); the case-clustered paired bootstrap therefore stays
appropriate. A descriptive post-hoc breakdown shows opposite-sign subgroup
contributions and should not be over-interpreted (computed on the superseded
2026-09-30 run's predictions; the audit has not been re-run on `20261010T075207Z`).

## 7. Limitations

- Only 6 of 13 frozen tasks were evaluated; the panel is not a complete benchmark.
- No survival result exists in the frozen panel run (SURGEN OS was not run there);
  UPDATE 2026-10-10: Valentino OS/PFS and all 5 SURGEN tasks are now reported in
  `pathobench_extension_v1` (see the Extension sections below).
- SURGEN was blocked at freeze time (no cache, CZI); Valentino tasks are excluded by the frozen
  minority-class rule (msi 131 vs 5, molecular_subtype 87 vs 9) and cannot be
  unblocked by data; PANDA is not eligible (19.1% local subset).
- BRACS slides of one case can carry different labels (see above).
- Tasks are not exchangeable; the hardening statistics are secondary and
  exploratory. Registry discrepancy (known, not edited): `configs/registry/tasks.toml`
  declares `pathobench_valentino_molecular_subtype` as multiclass; the on-disk split
  is binary and the panel evaluator uses the observed type.
- SURGEN OS, when eventually run: all 144 rows are deceased (selected on the event);
  KM censoring is identically 1, so Uno C = Harrell C and IBS is a plain Brier
  integral; recommended status `survival_uncensored_selected_on_event`
  (secondary/exploratory), not comparable to censored OS (TCGA, Valentino).

## 8. What to unblock first when a GPU is available

1. **SURGEN (SR386)** -- unlocks 5 tasks (braf, mmr, ras, died_within_5_years, OS).
   Audit: `results/audits/surgen_readiness/` (manifest
   `surgen_extraction_manifest.csv`). Steps: install `pylibCZIrw` in the runtime env
   (`pip install pylibCZIrw numpy pillow lxml`); add `"czi"` to
   `raw_manifest._FORMAT_EXTENSIONS` (one line); re-download the 4 truncated CZI files
   (T072, T075, T079, T091); then segmentation/tiling (`--mag 20 --patch-size 512`),
   CONCH, TITAN, and EAF (tile `src02_keep15`, WSI `src01_keep15`) via the frozen
   exporter. Estimates (not measured): ~1.04 M tiles, ~3.2 GB CONCH cache, ~1.9 h CONCH
   GPU time for 423 slides; decode time likely dominant. Label note: 10 RAS rows
   labelled 0 despite a mutation (`kras_codon_117` FAIL).
2. **PANDA** -- only with a full download of the official split (~268 GB, 7728
   slides; test set alone ~26.5 GB). Audit: `results/audits/panda_readiness/`.
3. **Valentino** -- classification tasks (msi, molecular_subtype) cannot be unblocked
   (minority-class rule); the survival tasks OS/PFS are runnable and were run in
   `pathobench_extension_v1` (see below).
4. Other candidates (DHMC LUAD, DHMC ccRCC) are audited and not benchmarkable; CPTAC extended DICOM
   became benchmarkable after the DICOM adapter (2026-10-20) and is evaluated in `pathobench_extension_v1`
   group `cptac_ext`, outside this closed panel; see `docs/wsi_dataset_catalog.md`.

## Readiness registry (updated 2026-10-02)

The per-dataset readiness (CPU-only infrastructure audit) is now unified in
[`pathobench_readiness.md`](pathobench_readiness.md) and `configs/registry/pathobench_readiness_v1.csv`
(four final states: `ready`, `ready_for_gpu_extraction`, `blocked_data`, `excluded_by_protocol`). It supersedes the
earlier "blocked" statements about SURGEN in this document: SURGEN is `ready_for_gpu_extraction` (423/427 CZI readable;
4 truncated files excluded, coverage >= 0.989 per task), PANDA is `blocked_data`, DHMC-LUAD is `excluded_by_protocol`,
DHMC-ccRCC and the CPTAC-extended cohorts are `blocked_data`. The frozen panel `pathobench_panel_v1` itself is unchanged.

**Update 2026-10-22**: the registry was rebuilt after the extractions (`build_pathobench_readiness.py`, overrides `cptac_ext_ready_v2` and `extracted_ready_v1`): SURGEN, Valentino-BRAF and the 19 CPTAC-extended task rows are now `ready` (Full + EAF caches complete); 37 task rows are `ready`, 2 `blocked_data` (`cptac_ccrcc_dhmc`, PANDA) and 3 `excluded_by_protocol` (DHMC-LUAD, Valentino msi / molecular subtype).

## Extension: Valentino survival (`pathobench_extension_v1`, group `valentino_surv`, updated 2026-10-10)

Run `results/wsi_evaluation/pathobench_extension/pathobench_extension_v1/valentino_surv/20261010T075206Z__full_vs_eaf_keep15`
(CPU only, 3 seeds, 2000 bootstrap, official 5-fold splits). Re-run 2026-10-10 on the valentino caches rebuilt
with per-slide TITAN `patch_size_lv0`; it supersedes the deleted runs `20261002T082901Z` and `20261008T145536Z`
(key numbers archived in `results/wsi_evaluation/_superseded_key_numbers/`). Pruning ablations: cls_topk
`20261010T102109Z`, rand_tok s0/s1/s2 `20261010T102415Z`, `102731Z`, `103048Z`. The first attempt (2026-10-02) aborted with
`times must be finite and > 0`: case `0001-027` has `PFS_VALENTINO_days = 0`. Such rows are now excluded and counted
(`invalid_survival_time`, declared under `official_split_deviations`), never imputed. Coverage 168/170 (OS), 167/169 (PFS).

| task | metric | Full | EAF keep15 | delta (95% CI) |
|---|---|---|---|---|
| OS (108 events) | Uno C | 0.582 | 0.576 | -0.006 (-0.042, +0.028) |
| PFS (151 events) | Uno C | 0.553 | 0.519 | -0.034 (-0.072, +0.004) |

EAF is lower than Full on both tasks, but neither CI excludes 0 (the earlier "OS CI excludes 0" result came from the
legacy-geometry cache and no longer holds). Absolute C-indices are close to chance for both arms. Descriptive; n = 2 tasks.
Valentino-BRAF: see the extension below.

## Extension: SURGEN (`pathobench_extension_v1`, group `surgen`, 2026-10-10)

Run `results/wsi_evaluation/pathobench_extension/pathobench_extension_v1/surgen/20261010T092957Z__full_vs_eaf_keep15`
(fixed probe, per-slide `patch_size_lv0` geometry, official splits, 2000 bootstrap).

| task | metric | n | Full | EAF keep15 | delta (95% CI) |
|---|---|---|---|---|---|
| braf_mutant_binary | AUROC | 384 | 0.718 | 0.697 | -0.021 (-0.091, +0.046) |
| mmr_loss_binary | AUROC | 385 | 0.873 | 0.860 | -0.013 (-0.058, +0.028) |
| ras_mutant_binary | AUROC | 385 | 0.670 | 0.643 | -0.027 (-0.064, +0.009) |
| died_within_5_years | AUROC | 383 | 0.717 | 0.678 | -0.039 (-0.073, -0.005) |
| OS (secondary, uncensored) | Uno C | 142 | 0.660 | 0.626 | -0.033 (-0.059, -0.008) |

OS is `secondary_low_power` / exploratory: all 142 cases are events (selected on the event, see Limitations).
Cross-benchmark summary: `results/wsi_baselines_v1/frontier/prelim_20261010/prelim_all_tasks.md`.

## Extension: Valentino-BRAF (`pathobench_extension_v1`, group `valentino_braf`, 2026-10-21)

Five tasks on the 136 BRAF slides of the task manifests (`652_GM_PD_P1` is truncated and not extracted); 110-134 cases per task, no task
excluded. Full = CONCH v1.5 + TITAN, EAF = Tile-EAF src02_keep15 + WSI-EAF src01_keep15, EAGLE = CTransPath@2 MPP + CHIEF selection -> Virchow2
class token, mean-pooled (k = 25 / 100 / 400 tiles), EAGLE + V2-EAF = same with the pruned Virchow2 Tile-EAF student. All arms go through the
same probe and official splits (baselines through the EAF slot via `--cache-override-eaf`). Primary metric = AUROC (macro one-vs-rest for grading).
Run dirs and paired deltas with 95% case-clustered CIs: `logs/wsi_baselines_v1/vbraf_extract_20261020T100709/FINAL_SUMMARY.md`.

| task | metric | eligibility | Full | EAF | EAGLE-orig k25 | EAGLE-orig k100 | EAGLE-orig k400 | EAGLE+V2EAF k25 | EAGLE+V2EAF k100 | EAGLE+V2EAF k400 |
|---|---|---|---|---|---|---|---|---|---|---|
| braf_grading | macro_auroc_ovr | primary | 0.690 | 0.683 | 0.726 | 0.732 | 0.718 | 0.725 | 0.736 | 0.707 |
| braf_mmr | auroc | primary | 0.908 | 0.913 | 0.916 | 0.923 | 0.914 | 0.912 | 0.911 | 0.900 |
| braf_tils | auroc | primary | 0.630 | 0.621 | 0.681 | 0.735 | 0.708 | 0.688 | 0.717 | 0.702 |
| braf_synapto | auroc | primary | 0.645 | 0.659 | 0.668 | 0.689 | 0.640 | 0.646 | 0.673 | 0.648 |
| braf_lymphovas_invasion | auroc | primary | 0.711 | 0.721 | 0.741 | 0.733 | 0.726 | 0.738 | 0.734 | 0.714 |

Mean over the 5 tasks: Full 0.717, EAF 0.719, EAGLE 0.746 / 0.762 / 0.741, EAGLE + V2-EAF 0.742 / 0.754 / 0.734. Only one paired delta vs Full has a CI
excluding 0 (TILs, EAGLE k100: +0.105 [+0.013, +0.192]); all others are compatible with 0. The five tasks come from one cohort and are correlated.
EAGLE uses Virchow2 (1280-d, mean-pooled) while Full uses CONCH v1.5 + TITAN (768-d), so the EAGLE rows mix selection and encoder effects (no
"Virchow2 on all tiles" control was run).

## Extension: CPTAC extended (`pathobench_extension_v1`, group `cptac_ext`, 2026-10-22)

Six DICOM cohorts (ccRCC, GBM, HNSC, OV, PDA, UCEC), 1243 slides, 19 tasks (12 primary, 7 `secondary_low_power`), none excluded. DICOM SM is read
through OpenSlide with the adapter `src/wsi_pipeline/dicom_sm.py` (staging, JPEG 2000 YBR_ICT colour fix on 114 slides, 3 damaged coarse levels
dropped); per-slide TITAN `patch_size_lv0` = 512 (1083 slides) or 1024 (160 OV slides, 40x). Same arms and probe as above. Metric: AUROC,
macro one-vs-rest AUROC for Immune_class / Histologic_Grade, Uno C for OS. Paired deltas and CIs: `logs/wsi_baselines_v1/cptac_ext_20261020T094939/FINAL_SUMMARY.md`.

| dataset | task | metric | tier | Full | EAF | EAGLE-orig k25 | EAGLE-orig k100 | EAGLE-orig k400 | EAGLE+V2EAF k25 | EAGLE+V2EAF k100 | EAGLE+V2EAF k400 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cptac_ccrcc | BAP1_mutation | auroc | secondary_low_power | 0.660 | 0.683 | 0.725 | 0.635 | 0.610 | 0.730 | 0.642 | 0.605 |
| cptac_ccrcc | Immune_class | macro_auroc_ovr | primary | 0.588 | 0.640 | 0.572 | 0.590 | 0.572 | 0.562 | 0.585 | 0.567 |
| cptac_ccrcc | OS | uno_c | secondary_low_power | 0.600 | 0.645 | 0.601 | 0.589 | 0.607 | 0.625 | 0.586 | 0.584 |
| cptac_ccrcc | PBRM1_mutation | auroc | primary | 0.562 | 0.487 | 0.467 | 0.457 | 0.416 | 0.484 | 0.466 | 0.443 |
| cptac_ccrcc | VHL_mutation | auroc | primary | 0.510 | 0.434 | 0.540 | 0.552 | 0.605 | 0.516 | 0.552 | 0.593 |
| cptac_gbm | EGFR_mutation | auroc | primary | 0.755 | 0.756 | 0.717 | 0.689 | 0.645 | 0.645 | 0.652 | 0.617 |
| cptac_gbm | Immune_class | macro_auroc_ovr | primary | 0.726 | 0.771 | 0.691 | 0.704 | 0.692 | 0.661 | 0.676 | 0.662 |
| cptac_gbm | TP53_mutation | auroc | primary | 0.867 | 0.807 | 0.876 | 0.867 | 0.889 | 0.873 | 0.880 | 0.889 |
| cptac_hnsc | CASP8_mutation | auroc | secondary_low_power | 0.564 | 0.522 | 0.606 | 0.568 | 0.519 | 0.588 | 0.496 | 0.479 |
| cptac_hnsc | Histologic_Grade | macro_auroc_ovr | secondary_low_power | 0.745 | 0.757 | 0.736 | 0.747 | 0.752 | 0.735 | 0.761 | 0.768 |
| cptac_hnsc | Immune_class | macro_auroc_ovr | primary | 0.642 | 0.664 | 0.678 | 0.681 | 0.680 | 0.685 | 0.671 | 0.676 |
| cptac_hnsc | OS | uno_c | secondary_low_power | 0.532 | 0.543 | 0.505 | 0.561 | 0.564 | 0.533 | 0.580 | 0.561 |
| cptac_ov | Immune_class | macro_auroc_ovr | secondary_low_power | 0.575 | 0.545 | 0.581 | 0.583 | 0.553 | 0.579 | 0.584 | 0.562 |
| cptac_pda | Immune_class | macro_auroc_ovr | primary | 0.560 | 0.493 | 0.510 | 0.579 | 0.592 | 0.494 | 0.570 | 0.590 |
| cptac_pda | OS | uno_c | primary | 0.590 | 0.600 | 0.553 | 0.559 | 0.553 | 0.549 | 0.560 | 0.539 |
| cptac_pda | SMAD4_mutation | auroc | primary | 0.524 | 0.506 | 0.555 | 0.534 | 0.525 | 0.552 | 0.516 | 0.500 |
| cptac_ucec | CTNNB1_mutation | auroc | primary | 0.684 | 0.672 | 0.771 | 0.787 | 0.808 | 0.751 | 0.765 | 0.803 |
| cptac_ucec | Immune_class | macro_auroc_ovr | primary | 0.683 | 0.678 | 0.688 | 0.702 | 0.603 | 0.693 | 0.684 | 0.589 |
| cptac_ucec | PTEN_mutation | auroc | secondary_low_power | 0.659 | 0.687 | 0.649 | 0.668 | 0.708 | 0.623 | 0.658 | 0.673 |

Mean over the 19 tasks: Full 0.633, EAF 0.626, EAGLE 0.633 / 0.634 / 0.626, EAGLE + V2-EAF 0.625 / 0.625 / 0.616 (12 primary tasks: Full 0.641, EAF 0.626,
EAGLE 0.635 / 0.642 / 0.632, EAGLE + V2-EAF 0.622 / 0.631 / 0.622). With 93-107 cases per cohort (51 for OV) the CIs are wide: vs Full, EAF has 1 task with a
CI above 0 and 2 below, EAGLE k400 1 and 1, EAGLE + V2-EAF k400 1 and 2, the other EAGLE arms none. Descriptive; tasks of one cohort are correlated.
One slide (UCEC `C3L-01925-27`, MPP 0.3225 bucketed to 20x by TRIDENT) has a 35.5% smaller field of view; kept.

