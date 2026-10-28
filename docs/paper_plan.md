# Paper plan — EAF (target: Nature Biomedical Engineering)

Source of truth for what the experiments must support. The paper outline itself is kept
outside this repo; this file records the claims, the evaluation contract and the open gaps
so that every run can be traced to a Results figure. Status as of 2026-10-20.

## Core claims

1. **Final-layer attention is predictable early.** A small module reading an early block
   (tile: `src02`; WSI: `src01`) forecasts the final-layer CLS attention far better than the
   raw attention of that same block.
2. **Label-free, task-agnostic pruning.** EAF and both distillation stages use unlabeled
   HISTAI only. One pruned encoder serves every downstream task, so embeddings are computed
   once and reused — the property that makes foundation models useful.
   - Supervised token-pruning methods (DynamicViT, A-ViT, AdaViT, DiffRate, fine-tuned EViT)
     need task labels. Pathology has no tile labels, and slide labels do not localise
     (MIL attention is weak and task-specific). A task-specific pruner also forces
     re-encoding per task.
   - Label-free methods do exist (ToMe, ATS, Zero-TPrune, raw CLS-attention top-k,
     smaller distilled FMs). They are applicable, so the claim that EAF beats them must be
     shown empirically: they are mandatory baselines.
   - EAGLE's selector (CHIEF attention) comes from tumour-centric weakly supervised
     pretraining. EAF's selector is derived from the FM itself.
3. **Two-level pruning.** Most of the saving comes from Tile-EAF. WSI-EAF has two roles:
   (a) prune tiles inside the slide encoder; (b) adapt the slide encoder to embeddings that
   were already tile-pruned (error compensation). Both roles must be separated by ablation.
4. **Clinical non-inferiority** vs the full pipeline, with a pre-specified margin, plus
   measured end-to-end savings (time, memory, energy).
5. **Complementary to EAGLE.** EAGLE reduces how many tiles are encoded; EAF reduces the cost
   per tile and adapts the slide encoder. The savings multiply.

## Evaluation contract

- **Efficiency is reported per stage**: read/tiling, selector pre-pass, tile encoder, slide
  encoder.
  - Wall-clock end-to-end time per slide is the headline metric; FLOPs are supporting only.
  - `overall_retention` (tile retention × WSI retention) mixes patch tokens and tile tokens.
    It is not a compute measure and must not be plotted as one.
- **WSI-EAF does not reduce tile-encoding compute.** Every tile is encoded before TITAN
  prunes (`efficiency.run_arm_once`), so the WSI-level gain must be quantified on its own
  (slide-encoder latency and **peak memory vs number of tiles**).
- **Non-inferiority**: pre-specify the margin (proposal: ΔAUROC/ΔC ≥ −0.02 primary,
  −0.01 sensitivity) and test the lower bound of the patient-clustered bootstrap CI per
  benchmark.
- **Baselines are evaluation-only** and never change the frozen EAF recipe (see `AGENTS.md`).
  - Tile, label-free: random tokens, raw source-layer CLS-attention top-k, ToMe, ATS/EViT
    off-the-shelf, reduced input resolution, smaller distilled FMs at matched FLOPs.
  - WSI, label-free: random_k, grid, cluster_k, TTIS, `cls_topk`, `rand_tok`, EAGLE.
  - Supervised oracles, labelled as such: DynamicViT trained on THUNDER labels; ABMIL
    attention top-k.
- **Seeds**: final forecaster and distillation runs need 3 seeds.

## Results figures → required experiments

| Fig. | Content | Required runs |
|---|---|---|
| 1 | Overview + compute breakdown | per-stage timing of the full pipeline |
| 2 | Attention predictability | ρ / top-k recall / KL vs source layer, EAF vs raw attention of that block, tile + WSI, per FM; OOD (organ/centre); cell composition of kept vs dropped tokens |
| 3 | THUNDER | all 15 datasets at keep 0.15 × ≥3 tile FMs; keep curve from the no-distillation arm (inference only, keep {0.05…0.30}); baselines; distillation ablation; embedding fidelity (cosine/CKA); full THUNDER task families |
| 4 | Slide-level | forest plot of Δ vs Full with NI margin; WSI-EAF factorial (below); memory vs #tiles |
| 5 | EAGLE | faithful EAGLE (per-patient selection), EAGLE+Tile-EAF, EAGLE+Tile-EAF+WSI-EAF; accuracy vs time per slide; k × keep heatmap |
| 6 | Deployment | latency on A100 / consumer GPU / CPU; energy (NVML) per 1000 slides; peak memory |
| 7 | Reliability | tumour-region retention vs keep (CAMELYON16 annotations); lesion-size stratification; site/scanner shift; failure cases |

**WSI-EAF factorial** (Fig. 4). All arms use Tile-EAF embeddings as input:

| Arm | Slide encoder | Isolates |
|---|---|---|
| A | full TITAN, no adaptation | loss without compensation |
| B | TITAN + LoRA, no tile pruning | adaptation alone |
| C | WSI-EAF (LoRA + forecaster pruning) | adaptation + pruning |
| D | TITAN + LoRA, raw-attention / random top-k | value of the learned selector |

## Prioritised gaps

P0 = blocking, P1 = reviewers will ask, P2 = Nat BME fit, P3 = Extended Data.

| P | Gap | Status | Next action |
|---|---|---|---|
| P0 | End-to-end timing | absent; all timing jobs failed (`$EAF_WSI_ROOT/results/gpu_jobs/timing_*`) | see the failure list below this table |
| P0 | ≥3 tile FMs / ≥2 slide FMs | CONCH v1.5 + TITAN only; Virchow2 has no THUNDER eval; UNI2-h forecaster weak (ρ 0.53); TITAN only for slides | THUNDER for Virchow2; fix the UNI2-h recipe; add H-optimus / GigaPath tile; add pruning to a second slide encoder |
| — | THUNDER keep sweep with distillation | **out of scope (user decision 2026-10-20)**; keep fixed at 0.15 | the curve comes from the no-distillation arm |
| P0 | WSI-EAF role separation | absent | factorial arms A–D above |
| P1 | Tile-level baselines | absent on this branch (ToMe/EViT/DynamicViT on `origin/ablation_study`) | port them as evaluation-only arms |
| P1 | Raw-attention baseline vs source layer | partial (tile KL for src00–03, ρ only for src01; WSI src00–01) | full ρ/recall/KL table, EAF vs raw, tile + WSI |
| P1 | Distillation ablation | absent | Tile-EAF pruning without LoRA vs with LoRA at the same keep |
| P1 | Non-inferiority analysis | absent (CIs exist) | margin + one-sided test; note that SURGEN (−0.023) and Valentino (−0.018) currently have CIs entirely below 0 |
| ✓ (noted) | THUNDER leakage | SPIDER↔HISTAI overlap undeterminable (anonymised IDs; likely, since SPIDER is built from HISTAI slides). SPIDER's own train/test share slides (77–92% of test patches). **User decision 2026-10-20: considered minor.** Keep `spider_*` in the main THUNDER results; disclose both issues in Methods; report THUNDER without `spider_*` as a sensitivity analysis in Extended Data | none beyond disclosure |
| ✓ | EAF val split | already case-grouped in all stages; 5,495 slides = 5,495 cases (see `docs/phase0_report.md`) | none |
| P1 | Slide-task coverage | CAMELYON absent; PANDA **out of scope (user decision 2026-10-20)** | add CAMELYON16/17 |
| P1 | EAGLE faithfulness | per-slide selection, original cohorts unavailable | per-patient option + reproduction table vs the paper's TCGA→CPTAC numbers |
| P1 | Seeds | all seed 42 | 3 seeds for the final runs |
| P2 | Energy / hardware tiers | absent | NVML energy sampling; CPU + consumer-GPU runs |
| P2 | Tumour retention / lesion size | absent | CAMELYON16 annotations |
| P2 | Domain shift | TCGA→CPTAC only | stratify by site/scanner; THUNDER robustness tasks |
| P2 | TCGA cache consistency | old 512 geometry; no full CONCH TCGA tiles | re-extract |
| P3 | Unlabeled-data amount | absent | 10/25/50/100% of HISTAI on CONCH |
| P3 | Cross-organ transfer | absent | train on a subset of organs, test on held-out organs |

**Timing failures** (P0, end-to-end timing):

| Run | Error | Fix |
|---|---|---|
| `timing_compute_20261010T135909_t1` | `ImportError: cannot import name 'get_free_symbols' from 'torch._inductor.ir'` | `eaf_env` was repaired on 2026-10-12; a clean `eaf_timing` env also exists now (see `docs/phase0_report.md`) |
| `timing_compute_rerun_20261012T151052` | `GPUBusyError` | needs an idle-GPU window |
| `timing_compute_rerun_20261014T180456` | no command log (GPU lock held) | needs an idle-GPU window |
| `timing_compute_rerun_20261017T020731` | `TypeError` in `tile_selection.budget_ratio(None)` | the grid arm reached `select_tiles` with a knob that carries neither `k<int>` nor `r<float>`, so `parse_knob` returned budget None. Validate grid/random arm knobs in `efficiency.py`, or default the stride. |

FLOPs fields are null because no counting code is wired: fvcore is installed in `eaf_env`, and `detect_flop_estimation_support()` only checks that it imports. Phase 0 status (2026-10-20, `docs/phase0_report.md`): the inductor error is fixed and the grid knob is fixed; the `eaf_timing` env is ready.

## Pre-registered analysis plan (PROPOSAL — pending user confirmation)

Drafted 2026-10-20 (Phase 0, task 0.6; see `docs/phase0_report.md`). Nothing below is in force until the
user confirms it. Once confirmed, freeze it (commit plus date) **before** any final-seed run is evaluated.

**Comparison.** Full (FF: full CONCH v1.5 tiles + full TITAN) vs EAF (EE: `eaf_final` = Tile-EAF
`src02_keep15` + WSI-EAF `src01_keep15`). Δ = metric(EAF) − metric(Full); a negative Δ means EAF is worse.

**Primary metric per task family.** These follow the tiers already coded as `METRIC_TIER` in
`tcga_benchmark.py`, `external_benchmark.py` and `pathobench_panel.py`. The code tags both AUROC and AUPRC
as "primary", so one must be picked to avoid a hidden multiplicity; this plan picks AUROC.

| Family | Primary | Secondary (descriptive) | Code |
|---|---|---|---|
| Slide binary classification (TCGA, TCGA→CPTAC, PathoBench binary) | AUROC | AUPRC, balanced acc., macro-F1 | `tcga_benchmark.DELTA_METRICS`, `external_benchmark.METRICS` |
| Slide multiclass (BRACS) | macro-AUROC OvR (`macro_auroc_ovr`) | balanced acc., macro-F1 | `pathobench_panel.MULTICLASS_METRICS` |
| Survival (TCGA, Valentino, SURGEN, …) | Uno's C (`uno_c`) | Harrell's C, IBS | `tcga_survival.uno_cindex`, `pathobench_panel.SURVIVAL_METRICS` |
| THUNDER tile tasks | balanced accuracy | macro-F1, AUROC | `scripts/evaluation/evaluate_tile_thunder.py` (linear probe selected on balanced acc.) |

**Margin.** The primary margin is δ = 0.02, i.e. ΔAUROC / ΔUno-C ≥ −0.02. The sensitivity margin is
δ = 0.01. For THUNDER the same δ is applied in balanced-accuracy units; this needs user confirmation.

**Test.** H0: Δ ≤ −δ vs H1: Δ > −δ, one-sided at α = 0.025. This is equivalent to requiring that the lower
bound of the two-sided 95% patient-clustered percentile bootstrap CI exceeds −δ. Use 2,000 replicates and
seed 42, which are the existing function defaults. The resampling unit is the patient/case, never the slide.

Existing functions to use:
- Task level:
  - `paired_comparison.paired_delta_metric_patient_clustered`;
  - `repeated_cv_bootstrap.paired_delta_repeated_cv_patient_clustered` (downstream probe seeds averaged
    within each replicate);
  - `tcga_survival.paired_delta_cindex_numpy` / `paired_comparison.paired_delta_cindex` for ΔC.
- Benchmark level: `repeated_cv_bootstrap.joint_cohort_patient_bootstrap` draws one patient resample per
  cohort, shared by all tasks, so the macro Δ has a valid CI. Use it through the `joint_replicates` path of
  `external_benchmark.macro_summary_rows` / `tcga_benchmark.family_macro_summary_rows`. Those functions are
  currently descriptive (no p-values); the NI decision is a thin new layer that reads the joint-replicate
  lower bound.
- THUNDER has no bootstrap yet. A slide-clustered bootstrap is needed where slide IDs exist (e.g. SPIDER
  `slide_XXXX`), and a patch-level bootstrap with an explicit caveat elsewhere.

**Primary endpoints.** There is one per benchmark: the macro Δ of the family's primary metric over
primary-eligible tasks, with one vote per task. The proposed benchmarks are:
1. TCGA classification (`tcga_wsi_classification_v1`);
2. TCGA survival (`tcga_wsi_survival_v1`);
3. TCGA→CPTAC external (`external_v1_paper`);
4. PathoBench panel (`pathobench_panel_v1`): classification and survival as two endpoints;
5. PathoBench extension (SURGEN, Valentino);
6. THUNDER (15 datasets).

The exact list must be confirmed and frozen.

**Multiplicity.**
- The overall claim "EAF is clinically non-inferior" requires every primary benchmark endpoint to pass.
  This is an intersection–union test, so no α adjustment is needed at one-sided 0.025 each.
- Task-level Δs are secondary. They are reported with CIs plus Holm and BH adjusted p-values, as in the
  existing `pathobench_hardening` outputs. They are never used to rescue or overturn a benchmark verdict.
- Superiority (lower bound > 0) may be claimed only after NI passes, in a fixed hierarchical order
  (closed testing, no α cost).

**Seeds.** The final Tile-EAF forecaster, tile distillation, WSI-EAF forecaster and WSI distillation each
need 3 training seeds (42, 43, 44).
- The primary analysis is the frozen seed-42 pipeline, the deployed model.
- Robustness: report the per-seed benchmark Δ and its lower bound. The claim is "robust" only if all 3
  seeds pass at δ = 0.02.
- Downstream probe seeds stay as already implemented (e.g. 42–46, averaged inside each bootstrap
  replicate).

**Pass / fail.**
- **Pass:** lower bound > −0.02.
- **Fail:** lower bound ≤ −0.02. This includes "point estimate above −0.02 but CI crosses the margin",
  which is reported as "non-inferiority not shown", never as "comparable".
- The δ = 0.01 result is reported for every benchmark as sensitivity and does not change the verdict.
- Known from existing CIs (see "Prioritised gaps"): SURGEN (−0.023) and Valentino (−0.018) have CIs
  entirely below 0. Under this plan, SURGEN would fail at δ = 0.02 and Valentino would very likely fail.
  This must be accepted before the plan is frozen, not after.

**Pre-specified sensitivity analyses.**
1. THUNDER without `spider_*`. The SPIDER↔HISTAI overlap is undeterminable (Phase 0, task 0.4).
2. THUNDER SPIDER results flagged for SPIDER's own train/test slide overlap.
3. TCGA benchmarks only on caches rebuilt with per-slide `patch_size_lv0` (Phase 0, task 0.7). Legacy
   512-geometry results are not used for claims.
