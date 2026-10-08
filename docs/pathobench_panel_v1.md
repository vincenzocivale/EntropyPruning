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
resamples); no validation column, so hyperparameters are fixed a priori (balanced
logistic regression, C=1, train-only StandardScaler). PRIMARY aggregation: pooled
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

`<run_dir>` = `$EAF_WSI_ROOT/results/wsi_evaluation/pathobench_panel/pathobench_panel_v1/20260930T082408Z__full_vs_eaf_keep15`.
Flags of steps 4-5 and 7 follow each script's own `--help`; the commands above are
taken from their docstrings.

## 5. Results (run `20260930T082408Z__full_vs_eaf_keep15`)

6 of 13 tasks run. Delta AUROC = EAF - Full (macro-AUROC OvR for BRACS), paired 95% CI.

| Task | Delta AUROC | 95% CI |
|---|---|---|
| BRACS coarse | +0.0047 | [-0.0147, +0.0235] |
| BRACS fine | -0.0206 | [-0.0345, -0.0060] |
| Mut-Het-RCC BAP1 | -0.0459 | [-0.0777, -0.0131] |
| Mut-Het-RCC PBRM1 | +0.0021 | [-0.0194, +0.0243] |
| Mut-Het-RCC SETD2 | +0.0483 | [+0.0178, +0.0772] |
| UCLA progression_regression | -0.0261 | [-0.0917, +0.0465] |

Positive deltas are differences on this benchmark, not a causal improvement claim.

## 6. Hardening summary (`..._hardening_v1/`, secondary exploratory analysis)

- Bootstrap p and BH/Holm over the 6 primary Delta AUROC: q_BH = BRACS fine 0.014,
  BAP1 0.014, SETD2 0.006 (significant at 0.05); BRACS coarse 0.703, PBRM1 0.864,
  UCLA 0.703 (not). Over the 4 binary Delta AUPRC only SETD2 (q = 0.016).
- Retention R = (AUROC_EAF - 0.5) / (AUROC_Full - 0.5), reported only if
  AUROC_Full - 0.5 >= 0.10: BAP1 0.86, PBRM1 1.01, SETD2 1.32, UCLA 0.90;
  multiclass R not defined.
- Mechanical heterogeneity classes (rule in `configs/registry/pathobench_hardening.toml`;
  narrow CI width 0.06, large effect 0.10): BRACS coarse preserved, BRACS fine
  modest_degradation, BAP1 modest_degradation, PBRM1 preserved, SETD2
  positive_delta, UCLA uncertain_wide_ci.
- Signed effects cancel within the molecular family: sum|Delta| = 0.096 vs
  |sum Delta| = 0.0045.

**Conclusion (supported by the explicit check in the config):**

PathoBench shows heterogeneous task-specific retention rather than a systematic performance collapse.

BRACS case structure (`docs/methods/bracs_case_vs_slide.md`, audit
`results/audits/bracs_case_labels/20260930T083831Z/`): the official split is
case-disjoint in all 5 folds of both tasks; 114 of 189 cases have more than one
slide; labels disagree inside a case for 56 cases/298 slides (coarse) and 78
cases/374 slides (fine); the case-clustered paired bootstrap therefore stays
appropriate. A descriptive post-hoc breakdown shows opposite-sign subgroup
contributions and should not be over-interpreted.

## 7. Limitations

- Only 6 of 13 frozen tasks were evaluated; the panel is not a complete benchmark.
- No survival result exists: SURGEN OS (and all survival tasks) were not run.
- SURGEN is blocked (no cache, CZI); Valentino tasks are excluded by the frozen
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
4. Other candidates (DHMC LUAD, DHMC ccRCC, CPTAC extended DICOM) are audited and not
   benchmarkable; see `docs/wsi_dataset_catalog.md`.

## Readiness registry (updated 2026-10-02)

The per-dataset readiness (CPU-only infrastructure audit) is now unified in
[`pathobench_readiness.md`](pathobench_readiness.md) and `configs/registry/pathobench_readiness_v1.csv`
(four final states: `ready`, `ready_for_gpu_extraction`, `blocked_data`, `excluded_by_protocol`). It supersedes the
earlier "blocked" statements about SURGEN in this document: SURGEN is `ready_for_gpu_extraction` (423/427 CZI readable;
4 truncated files excluded, coverage >= 0.989 per task), PANDA is `blocked_data`, DHMC-LUAD is `excluded_by_protocol`,
DHMC-ccRCC and the CPTAC-extended cohorts are `blocked_data`. The frozen panel `pathobench_panel_v1` itself is unchanged.

## Extension: Valentino survival (`pathobench_extension_v1`, group `valentino_surv`, 2026-10-08)

Run `results/wsi_evaluation/pathobench_extension/pathobench_extension_v1/valentino_surv/20261008T145536Z__full_vs_eaf_keep15`
(CPU only, 3 seeds, 2000 bootstrap, official 5-fold splits). The first attempt (2026-10-02) aborted with
`times must be finite and > 0`: case `0001-027` has `PFS_VALENTINO_days = 0`. Such rows are now excluded and counted
(`invalid_survival_time`, declared under `official_split_deviations`), never imputed. Coverage 168/170 (OS), 167/169 (PFS).

| task | metric | Full | EAF keep15 | delta (95% CI) |
|---|---|---|---|---|
| OS (108 events) | Uno C | 0.614 | 0.569 | -0.044 (-0.081, -0.007) |
| PFS (151 events) | Uno C | 0.564 | 0.527 | -0.037 (-0.076, +0.003) |

EAF is lower than Full on both tasks (the OS CI excludes 0); discordance is consistent with the CRC TCGA survival result
(dUnoC -0.022 on DSS). Absolute C-indices are close to chance for both arms. Descriptive; n = 2 tasks.
SURGEN and Valentino-BRAF are still `ready_for_gpu_extraction`.
