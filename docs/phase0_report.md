# Phase 0 report: infrastructure and checks (2026-10-20)

This covers Phase 0 of the roadmap in `docs/paper_plan.md`.

- No git operations were run, no runs were launched and no processes were touched.
- `eaf_env` was not modified.
- The only GPU use was a 16 MB CUDA smoke test, plus NVML reads, in the new `eaf_timing` env.
- Helper scripts and logs are in `$EAF_WSI_ROOT/logs/ops/phase0/`.

"Verified" means checked by a command whose output is quoted here; "inferred" means reasoned from evidence.

## Change log

| Path | Change | Why |
|---|---|---|
| **`src/wsi_pipeline/efficiency.py`** (another session's uncommitted file) | **+8 lines, 1 line modified**, applied with an mtime guard (file mtime `2026-10-19 14:17:32.81` checked before and after writing). Backup of the previous state: `$EAF_WSI_ROOT/logs/ops/phase0/efficiency.py.before_phase0`. Three changes: (1) new `grid_stride(knob)` helper next to `parse_knob`: `g<int>` → stride; (2) `parse_arm` raises `ValueError` for a grid arm whose knob has neither `g<stride>` nor `k`/`r`; (3) the `ModelBank.arm_models` selector closure passes `stride=grid_stride(arm.knob) if arm.method == "grid" else None` to `select_tiles`. | Task 0.2: grid-arm crash (details below). **Owner of `efficiency.py`: please keep these lines when you commit.** |
| `tests/efficiency/test_grid_knob_phase0.py` | new, 11 tests | regression test for 0.2 |
| `src/wsi_pipeline/energy.py` | new: `EnergyMeter`, `EnergyReading`, `measure_energy`, `trapezoid_joules` | task 0.3 |
| `tests/wsi_pipeline/test_energy.py` | new, 6 tests, NVML mocked | task 0.3 |
| `scripts/analysis/check_thunder_histai_leakage.py` | new, CPU-only, read-only audit | task 0.4 |
| `docs/paper_plan.md` | appended the section "Pre-registered analysis plan (PROPOSAL — pending user confirmation)"; corrected the wrong sentence "FLOPs fields are null because fvcore/ptflops are not installed" | tasks 0.6 and 0.1 |
| `docs/phase0_report.md` | this file | — |
| conda env `eaf_timing` (`/data2/home/vcivale/miniconda3/envs/eaf_timing`, 11 GB) | new | task 0.1 |
| `$EAF_WSI_ROOT/logs/ops/phase0/` | `mk_eaf_timing.sh` and `.log`, `fvcore_flops_probe.py`, the efficiency backup | provenance |
| `$EAF_WSI_ROOT/results/audits/thunder_histai_leakage/spider_vs_histai_eaf_wsi_v1.json` | output of the 0.4 script | task 0.4 |

---

## 0.1 Timing env: done

**Why `eaf_env` broke (verified).**
- `eaf_env/conda-meta/history` shows torch first installed from conda: `pytorch-2.5.1-py3.11_cuda12.4` plus `torchtriton-3.1.0`.
- `thunder-bench 0.2.2` was pip-installed on 2026-05-09. It requires `torch>=2.6`, `torchvision>=0.21` and `transformers>=4.57.1`; `pip check` still reports these.
- The 2026-10-10 traceback goes through `torch/_inductor/kernel/custom_op.py` and `torch/_inductor/codegen/subgraph.py`. Those modules do not exist in torch 2.5.1, and the latter imports `get_free_symbols` from `ir.py`, which 2.5.1 does not have.
- So newer-torch inductor files were sitting inside the conda-owned 2.5.1 tree. This is inferred: most likely a pip install or upgrade pulled by thunder-bench that left files behind.
- On **2026-10-12 15:00**, someone ran `conda remove --force -y pytorch torchtriton` and pip-reinstalled `torch 2.5.1+cu124`. All `site-packages/torch*` mtimes are 2026-10-12 15:04.

**Current `eaf_env` state (verified).**
- On-disk files match the wheel RECORD exactly: 13,440 entries, 0 stray, 0 missing.
- CPU `torch.compile` works.
- The 2026-10-12 15:10 and 2026-10-17 timing jobs got past imports and compiled. The 10-17 job timed arms with `@opt`, i.e. `torch.compile`, before crashing on the grid bug.
- **The inductor error is therefore already fixed in `eaf_env`.**
- Remaining risks:
  - the conda metadata still lists `torchvision`/`torchaudio` as conda packages while pip owns the files;
  - `thunder-bench`'s unmet `torch>=2.6` pin means any `pip install -U` or dependency resolution can bring the problem back.
- Recommendation: never `pip install` thunder-bench dependencies into `eaf_env`.

**`eaf_timing` (verified).**
- Built with `conda create --clone eaf_env`, then a pip `--force-reinstall --no-deps` of `torch==2.5.1+cu124 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124 triton==3.1.0` from `https://download.pytorch.org/whl/cu124`, then `nvidia-ml-py` and `ptflops`. fvcore 0.1.5 was already present.
- Build time 16 min. Disk: /data2 had 69 TB free; the env is 11 GB.
- Verification:
  ```
  RECORD check (eaf_timing): n_record 13440 n_stray 0 / missing 0
  torch 2.5.1+cu124 cuda build 12.4 git a8d6afb511
  kernel.custom_op: absent in this torch version (No module named 'torch._inductor.kernel.custom_op')
  cpu torch.compile: 7.274379253387451
  cuda available: True
  cuda matmul ok; max_alloc_MB 16.1
  cuda torch.compile (triton): 646.15
  nvml power W 37.5   energy counter mJ 134482857663
  pip: fvcore 0.1.5.post20221221, nvidia-ml-py 13.615.71, ptflops 0.7.5
  ```
  - `torch._inductor.kernel.custom_op` cannot be imported in *any* correct 2.5.1 install: it is a 2.6+ module. Its absence is the sign of a clean tree. The equivalent check is `import torch._inductor.lowering`, which imports every `kernel/*` submodule, and it passes.
- pytest in `eaf_timing` (CPU, `CUDA_VISIBLE_DEVICES=`):
  ```
  tests/efficiency tests/test_tile_selection.py tests/test_token_baselines.py tests/test_tc_ssa.py tests/wsi_pipeline/test_energy.py
  78 passed, 12 skipped in 23.53s
  ```
  - The 12 skips need `EAF_YOTTIXEL_REPO`, a clone of the reference repo.
- Dry run with `eaf_timing` on all 35 arms of the failed job × `default`/`opt` (CPU, `--dry-run --skip-gpu-check`): `benchmark wsi_efficiency_v1 n_slides 32 timing_arms 70`, `flop_estimation {"library": "fvcore", "supported": true}`.
  - Minor quirk: `environment.python_version` reports "Python 3.13.11". The interpreter really is 3.11 (`eaf_timing`), so a subprocess picks up another python; this is cosmetic.

## 0.2 Grid budget bug: done (code fix)

**Cause (verified).**
- The arms come from the CLI (`--arms` in the job record), not from `configs/registry/efficiency/wsi_efficiency_v1.toml`, which defines no arms.
- The failing arms are `bl__grid__g2__{none,tile_wsi}__titan`, `…g3…` and `…g4…`.
- The knob `g<stride>` is the established grid convention: `scripts/features/export_baseline_embeddings.knob()` writes `f"g{budget}"`, and its budget for grid is the stride.
- `efficiency.parse_knob` only knows `k<int>`/`r<float>`, so it returns budget None. The `ModelBank` selector closure never passed `stride`, so `select_tiles("grid", …, budget=None, stride=None)` reached `budget_ratio(None)`.
- **A config-only fix was not possible.** There are no arms in a config file, and renaming the knob (e.g. `r0.25`) would break the join between timing and the accuracy caches already exported as `bl__grid__g2__…`. Hence the 8-line code fix in the change log.

**Verification (eaf_env, CPU).**
```
tests/efficiency/test_grid_knob_phase0.py tests/efficiency/test_baseline_timing_frontier.py tests/test_tile_selection.py
36 passed, 12 skipped in 14.23s
```
Smoke test of all 35 arms from `timing_compute_rerun_20261017T020731` × 2 profiles. `parse_arm` was run on each, and for coordinate selectors the same `select_tiles` call as the closure on a 30×30 lattice:
```
OK bl__grid__g2__none__titan@default   method=grid budget=None stride=2 selected=225/900
OK bl__grid__g3__none__titan@default   method=grid budget=None stride=3 selected=100/900
OK bl__grid__g4__none__titan@default   method=grid budget=None stride=4 selected=64/900
OK bl__random_k__r0.15_s0__none__titan@default method=random_k budget=0.15 selected=135/900
...
70/70 arm specs built (35 arms x 2 profiles)
```
- The test `test_model_bank_grid_selector_passes_stride` exercises the real `ModelBank.arm_models` closure, with the encoder loaders stubbed.
- `run_wsi_efficiency_benchmark.py --help` and `--dry-run` work.

## 0.3 Energy and FLOPs: done (module); integration proposed

**`src/wsi_pipeline/energy.py`.**
- `with EnergyMeter(nvml_index) as em: ...` and then `em.result` gives `joules`, `mean_watts`, `peak_watts`, `duration_s`, `method` and `n_samples`.
- It prefers `nvmlDeviceGetTotalEnergyConsumption` (method `counter`; verified supported on this A100). Otherwise it integrates `nvmlDeviceGetPowerUsage` samples taken by a background thread (method `sampled`).
- Without NVML it degrades to `method="unavailable"` and never raises.
- Test: `tests/wsi_pipeline/test_energy.py`: `6 passed in 0.49s`.
- Caveats, also in the module docstring:
  - NVML reports **board** energy, so other processes on the GPU are included. Measure on an idle GPU, or subtract an idle baseline.
  - NVML indices follow PCI order, not `CUDA_VISIBLE_DEVICES` order.

**Integration point (NOT wired; `efficiency.py` and the runner belong to another session).** In `scripts/evaluation/run_wsi_efficiency_benchmark.py::run_benchmark`, wrap the measured runs:

```python
from src.wsi_pipeline.energy import EnergyMeter   # top of file
...
                    if cuda:
                        torch.cuda.reset_peak_memory_stats(device)
                    with EnergyMeter(0) as em:            # NVML index of the timed GPU (single A100 -> 0)
                        runs = [call() for _ in range(tc.measured_runs)]
                        if cuda:
                            torch.cuda.synchronize(device)
...
                row = summarize_runs(...)
                e = em.result
                row.update(energy_joules_per_run=None if e.joules is None else e.joules / tc.measured_runs,
                           energy_mean_watts=e.mean_watts, energy_method=e.method)
```

- Also add `"energy_joules_per_run", "energy_mean_watts", "energy_method"` to `efficiency.TIMING_EXTRA_FIELDS`.
- Measure one idle baseline per run (`with EnergyMeter(0): time.sleep(30)`) and store it in `environment.json` so the idle draw can be subtracted.
- Energy per 1000 slides = 1000 × mean over slides of `energy_joules_per_run`. This includes the idle draw unless it is subtracted; report both.

**FLOPs (verified).**
- fvcore is installed in `eaf_env` *and* in `eaf_timing`. The FLOPs fields are null because nothing computes them: `detect_flop_estimation_support()` only checks importability, and `estimated_tile_flops`/`estimated_wsi_flops` are never assigned.
- Probe: `$EAF_WSI_ROOT/logs/ops/phase0/fvcore_flops_probe.py` (eaf_env, CPU, real weights from the HF cache, offline).
  - **Meta tensors fail.** The trace hits a data-dependent assert.
  - **CPU tracing of CONCH fails as-is.** `interpolate_pos_encoding` calls `F.interpolate` with traced sizes.
  - The workaround is to capture the eager positional encoding once and return it as a constant during tracing; interpolation FLOPs are negligible.
  - **fvcore does not count `aten::scaled_dot_product_attention`.** Without a custom handle it silently drops attention (11% of CONCH at 448 px, and more under token pruning, since that term is quadratic in tokens). Fix: `FlopCountAnalysis(...).set_op_handle("aten::scaled_dot_product_attention", h)` with h = 2·B·H·N·M·d MACs.
  - Results, with fvcore's 1 "flop" = 1 MAC convention:
    ```
    CONCH v1.5 448px: 238.5 GMAC/tile without SDPA handle -> 269.4 GMAC/tile with it (analytic: ~238 linear + 30 attention)
    TITAN slide encoder: n=64 tiles 2.88 GMAC, n=256 tiles 11.38 GMAC (no SDPA) -> 11.99 GMAC (with SDPA)
    ```
  - For pruned arms (Tile-EAF keep 15% after block 2, WSI-EAF after block 1), trace the pruned module itself so the shorter token sequence is counted. An analytic per-block formula is a cross-check.
- FLOPs remain supporting evidence only (`docs/paper_plan.md` evaluation contract).

## 0.4 SPIDER ↔ HISTAI leakage: done; verdict **undeterminable**

**What was checked (verified).**
- THUNDER SPIDER split files: `data_splits/spider_*.json`, with paths `<split>/<class>/<slide_id>/<patch>`.
- SPIDER slide IDs are anonymised per-dataset indices (`slide_0000`…`slide_3779`); the highest index matches each dataset's total slide count. They share no namespace with HISTAI `case_XXXX`.
- The original SPIDER `metadata.json` is not on disk.
- `$EAF_WSI_ROOT/sources/histai` has TIFFs only, with no per-case metadata.
- Neither the SPIDER README nor the paper (arXiv:2503.02876) publishes source-slide IDs ("proprietary").
- The HISTAI paper (arXiv:2505.12120, Sec. 3) states that SPIDER "utilizes slides from the HISTAI dataset". **Overlap is therefore likely (inferred) but cannot be counted.**

**Script.**
- `scripts/analysis/check_thunder_histai_leakage.py` (`--out`, `--mapping-csv`).
- Without a mapping it reports `verdict=undeterminable`, `mapping_available: false`.
- With a `spider_slide_id → histai_slide_id/case_id` mapping it reports exact slide- and case-level overlap per split. This branch was tested only with a synthetic 2-row mapping.
- Output: `$EAF_WSI_ROOT/results/audits/thunder_histai_leakage/spider_vs_histai_eaf_wsi_v1.json`.

| Dataset | Slides train / val / test | Patches train / val / test | Organ-matched EAF cohort (slides) |
|---|---|---|---|
| spider_breast | 663 / 165 / 322 | 67,581 / 13,277 / 12,034 | HISTAI-breast 1,687 |
| spider_colorectal | 1,310 / 327 / 778 | 46,892 / 17,097 / 13,193 | colorectal-b1 996 + b2 62 |
| spider_skin | 2,761 / 690 / 1,677 | 102,815 / 28,349 / 28,690 | skin-b1 1,763 (skin-b2 excluded from the corpus) |
| spider_thorax | 295 / 75 / 158 | 49,562 / 13,757 / 14,988 | thorax 653 |

**Side finding: a THUNDER-internal leak (verified).** SPIDER's train and test splits share slides:

| Dataset | Test slides also in train | Test patches on those slides |
|---|---|---|
| spider_breast | 275 / 322 | 90.9% |
| spider_colorectal | 696 / 778 | 85.7% |
| spider_skin | 1,348 / 1,677 | 77.4% |
| spider_thorax | 117 / 158 | 92.3% |

- In colorectal, skin and thorax, no shared slide has the same class in both splits. This suggests a per-class slide split (inferred).
- In spider_breast, 149 shared slides have the same class in both splits.
- This inflates absolute SPIDER scores for every model, Full and EAF alike, and should be disclosed.

**Impact (inferred).** Any exposure is unlabeled pixels only, seen during EAF forecaster and distillation training; labels are never used. A bias, if any, would favour EAF on the four spider datasets.

**Proposed next steps (not run).**
1. Ask HistAI for the SPIDER-slide → HISTAI-case mapping and rerun with `--mapping-csv`.
2. Pre-specified sensitivity analysis: THUNDER without the four `spider_*` datasets (11 remain); added to the pre-registration.
3. Near-duplicate check. This needs the GPU and a registry entry, and no SPIDER embeddings are cached.
   - Encode the 68,905 SPIDER test patches with CONCH v1.5, using the 1120 px context crop to 512 px resized to 448 so the area matches the HISTAI tiles. About 1–2 min on the A100.
   - Search for the max cosine match against the organ-matched HISTAI tile cache: about 11.4 M tiles, about 17.6 GB fp16.
   - Calibrate the match threshold on offset HISTAI tiles.
   - Count, per split, the SPIDER slides with several matches.

## 0.5 EAF validation split: done; **no retrain needed**

**The task's premise is not what the code does (verified).**

- **Tile stages** (`train_tile_eaf.py`, `distill_tile_encoder.py`):
  - They call `src/data/wsi_tile_stream.load_wsi_manifest`, which assigns val by a stable hash of `split_key = f"{cohort}:{case_id}"`, i.e. **case-grouped** (val_fraction 0.10, split_seed 42).
  - The cohort-scoped key was added in commit 5e6f740, which is an ancestor of the frozen commit 975b460.
  - The frozen `tile_joint_source_keep_conch15/src02_keep15/seed_42/run.json` records `val_fraction=0.1`, `split_seed=42` and `exclude_cohort=[HISTAI-mixed, HISTAI-skin-b2]`.
- **WSI stages** (`train_wsi_eaf.py`, `distill_wsi_titan.py`):
  - They call `src/data/wsi/splits.assign_case_splits` (via `wsi_forecaster_dataset.assign_splits`): 70/15/15 **by case** within project, split_seed 17.
  - The split actually used is saved in `checkpoints/wsi_eaf/{forecaster/wsi_source_ablation_conch15_titan/src01,distillation/wsi_joint_source_keep_conch15_titan/src01_keep15}/seed_42/manifest.csv`.

**Numbers (exact reproduction on CPU with the repo functions).**
```
manifest rows 5495, split non-empty 0, patient_id non-empty 0
(cohort,case) groups 5495; with >1 slide: 0 cases  (max slides/case 1)
bare case_id strings 2836, shared by >1 cohort 2327   (per-cohort numbering, not patients)
TILE  load_wsi_manifest: train 4957 / val 538 (9.79%); val slides sharing (cohort,case_id) with train: 0
      counterfactual slide-random 10%: val slides sharing a case with train: 0 of 542
WSI   forecaster src01 and distillation src01_keep15 manifests: train 3843 / validation 823 / test 825;
      val slides sharing (project,case) with train: 0 | sharing bare case_id: 0 | test sharing with train: 0
cross-stage: 742 WSI-val slides were Tile-EAF train slides; 383 WSI-train slides were Tile-EAF val slides
```
Existing tests that pin this down: `tests/test_wsi_tile_stream.py::test_manifest_paths_and_case_disjoint_split` and `tests/data/wsi/test_splits.py` (`9 passed`).

**Assessment.**
- The HISTAI EAF manifest has exactly one slide per (cohort, case). No case crosses train/val in any stage, and even a slide-level random split would be case-disjoint.
- The empty `patient_id` remains a residual unknown (inferred): HISTAI does not say whether one patient can have more than one case, or appear in both colorectal-b1 and -b2.
- Cross-stage overlap: 742 of the 823 WSI-EAF val slides were in the Tile-EAF *train* set. WSI-EAF val inputs come from the Tile-EAF student, so they are slightly in-distribution for it.
  - This affects only early stopping and the src00/src01 choice.
  - Both candidates were compared on the identical split, so the selection is fair (inferred).
- No code change was made: the split is already case-grouped, and an opt-in "group by case_id" flag would be a no-op.
- If HISTAI patient IDs ever become available, add `--split-group-column patient_id` to `load_wsi_manifest` and `assign_case_splits`, keeping today's default.
- **Recommendation: no retrain.** Update the P1 gap row in `docs/paper_plan.md` ("EAF val split") to "verified case-disjoint, 1 slide/case".

## 0.6 Pre-registration: done (PROPOSAL)

- The section was appended to `docs/paper_plan.md`.
- Margin: δ = 0.02 primary, 0.01 sensitivity.
- Test: one-sided α = 0.025, i.e. the lower bound of the 95% patient-clustered bootstrap CI must exceed −δ, with 2,000 replicates and seed 42.
- Primary metric per family, per the code's `METRIC_TIER`:
  - AUROC for binary tasks (AUPRC demoted to secondary to avoid a double primary);
  - `macro_auroc_ovr` for multiclass;
  - `uno_c` for survival;
  - balanced accuracy for THUNDER.
- One primary endpoint per benchmark, combined by an intersection–union test (no α adjustment). Task-level endpoints are secondary, with Holm/BH.
- 3 training seeds: the frozen seed-42 pipeline is primary; all three seeds must pass for "robust".
- Functions cited: `paired_delta_metric_patient_clustered`, `paired_delta_repeated_cv_patient_clustered`, `joint_cohort_patient_bootstrap`, `paired_delta_cindex(_numpy)`, `macro_summary_rows` / `family_macro_summary_rows`.
- **Gap: THUNDER has no bootstrap/CI code yet.**

## 0.7 TCGA cache regeneration: plan ready (NOT launched)

**State (verified).**
- 3,166 TCGA slides in the `TCGA-*_titan_slides.csv` manifests: BRCA 1126, COAD 442, LUAD 528, LUSC 512, READ 158, STAD 400.
- TRIDENT coords are complete (3,169).
- The full CONCH tile cache `caches/tile_eaf/tcga_v1/conch_v15` has **3** slides.
- The pruned cache `conch_v15__pruned_src02_keep15` is complete: 3,169 slides, 10.48 M tiles, 31 GB, with correct geometry.
- The full TITAN cache `caches/wsi_eaf/tcga_v1/titan` (15 GB, 2026-08-31) and `src01_keep15` (2026-09-29) predate the per-slide `patch_size_lv0` fix.
- 2,998 of 3,169 TCGA slides (94.6%) have a lattice step ≠ 512 (2,989 at 1024).
- On the CPTAC rebuild, step-1024 slides changed to cosine mean 0.913 (min 0.699) against the legacy cache.
- **`external_v1` currently mixes geometries**: CPTAC is rebuilt, TCGA is not.

**Registry.**
- No cache-rebuild entry exists; the 10-09 rebuild was done as a reusable teacher cache via `scripts/ops/gpu_job.py`.
- `tcga_wsi_classification_v1` is ready, with an out-of-date blocker note.
- `tcga_wsi_survival_v1` is blocked, but both blockers look stale (the CDR csv exists and 7 runs exist).
- `tcga_wsi_compute_frontier_v1` is blocked (keep20/keep10, timing).

**Prerequisite.** The per-slide `patch_size_lv0` default in `cache_wsi_teacher.py`, `export_wsi_eaf_embeddings.py`, `pruned_titan.py` and `patch_geometry.py` is another session's **uncommitted** work. At HEAD, `cache_wsi_teacher.py` still defaults to `--patch-size-level0 512`. Commit it first, or step 4 rebuilds the same bug.

**Commands** (eaf_env, repo root, after approval):
```bash
source /data2/home/vcivale/miniconda3/etc/profile.d/conda.sh; conda activate eaf_env
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI PYTHONPATH=/data2/home/vcivale/projects/imaging/EAF
cd /data2/home/vcivale/projects/imaging/EAF
W=$EAF_WSI_ROOT/datasets/downstream/wsi_level/tcga_v1; P=$EAF_WSI_ROOT/logs/tcga_v1_geometry_rebuild; mkdir -p $P
T=$EAF_WSI_ROOT/caches/tile_eaf/tcga_v1/conch_v15; WS=$EAF_WSI_ROOT/caches/wsi_eaf/tcga_v1
# 1 (CPU) slides.csv + fresh coords registry (the old registry points to the deleted eagle_tcga_v1 path)
python - <<'EOF'
import pandas as pd, glob, os
m = os.environ["EAF_WSI_ROOT"] + "/datasets/downstream/wsi_level/tcga_v1/manifests"
d = [pd.read_csv(f).assign(project=os.path.basename(f).split("_titan")[0]) for f in sorted(glob.glob(m + "/TCGA-*_titan_slides.csv"))]
pd.concat(d).to_csv(os.environ["EAF_WSI_ROOT"] + "/logs/tcga_v1_geometry_rebuild/slides.csv", index=False)
EOF
python scripts/runs/_precompute_helpers.py build-coords-registry --job-dir $W/artifacts/trident --slides $P/slides.csv --out $P/coords_registry.csv   # expect 3166/3166
# 2 (GPU, ~16-23 h) full CONCH v1.5 tile cache
python scripts/ops/gpu_job.py --name tcga_conch_full --out-dir $EAF_WSI_ROOT/results/gpu_jobs/tcga_conch_full_$(date -u +%Y%m%dT%H%M%S) -- \
  python scripts/eaf.py cache tile --data-root $EAF_WSI_ROOT --slides $P/slides.csv --coords-registry $P/coords_registry.csv \
  --output-dir $T --encoder conch_v15 --early-layer 2 --input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 \
  --storage-dtype float16 --dataset tcga --num-workers 8
# 3 (CPU) per-cohort symlink dirs
for c in BRCA COAD READ LUAD LUSC STAD; do mkdir -p $T/TCGA-$c
  tail -n +2 $W/manifests/TCGA-${c}_titan_slides.csv | cut -d, -f1 | while read s; do ln -sfn ../$s.npyd $T/TCGA-$c/$s.npyd; done; done
# 4 (GPU, ~2-4 h) full TITAN, per-slide patch_size_lv0 (do NOT pass --patch-size-level0)
for c in BRCA COAD READ LUAD LUSC STAD; do
  python scripts/ops/gpu_job.py --name tcga_titan_TCGA-$c --out-dir $EAF_WSI_ROOT/results/gpu_jobs/tcga_titan_TCGA-${c}_$(date -u +%Y%m%dT%H%M%S) -- \
    python scripts/features/cache_wsi_teacher.py --tile-cache-dir $T/TCGA-$c --output-dir $WS/titan.rebuild_tmp/TCGA-$c --model titan --storage-dtype float16
done
# 5 (GPU, ~1.3-3.5 h) WSI-EAF eaf_final (= src01_keep15) from the existing pruned cache, paired with the new teacher
python scripts/ops/gpu_job.py --name tcga_wsi_eaf_export --out-dir $EAF_WSI_ROOT/results/gpu_jobs/tcga_wsi_eaf_export_$(date -u +%Y%m%dT%H%M%S) -- \
  python scripts/features/export_wsi_eaf_embeddings.py --dataset-key tcga_v1 --variant eaf_final --out-subdir src01_keep15.rebuild_tmp --full-subdir titan.rebuild_tmp --device cuda:0
# 6 (CPU) verify 3166 slides, one_to_one pairing_audit.json, no patch_size_level0 warnings, cosine ~1.0 on step-512 slides; then swap
mkdir -p $EAF_WSI_ROOT/archives/caches/wsi_eaf/tcga_v1
mv $WS/titan $EAF_WSI_ROOT/archives/caches/wsi_eaf/tcga_v1/titan.legacy_psl0_512 && mv $WS/titan.rebuild_tmp $WS/titan
mv $WS/src01_keep15 $EAF_WSI_ROOT/archives/caches/wsi_eaf/tcga_v1/src01_keep15.legacy_psl0_512 && mv $WS/src01_keep15.rebuild_tmp $WS/src01_keep15
```

**Estimates (inferred; the basis is in each row).**

| Step | Estimate | Basis |
|---|---|---|
| 2: full CONCH | ~17.8 h (15.7–22.7 h) | TCGA pruned build 212 tiles/s × CPTAC full/pruned ratio 0.77 ≈ 164 tiles/s, over 10.48 M tiles |
| 4: full TITAN | 1.8–3.8 h | 0.87–4.3 s/slide on the 10-09 rebuild |
| 5: WSI-EAF export | 1.3–3.5 h | the 09-29 TCGA export took ~1.25 h |
| **Total** | **~20–30 h on the shared A100** | |

- Disk: about 40 GB new (CONCH ~31 GB, TITAN ~8 GB); archiving the old caches adds 15 GB.
- `docs/wsi_baselines.md`'s "hundreds of GB" is not supported by these numbers.

**Re-runs needed afterwards.**
1. `tcga_cptac_external/external_v1_paper` first, because of the mixed geometry.
2. `tcga_classification/tcga_wsi_v1`.
3. `tcga_survival/tcga_survival_v1`, including the EAGLE Δ rows.
4. The 24 TCGA rows of `wsi_baselines_v1/frontier`.
5. `make_tcga_main_table.py`, `make_survival_main_table.py`, `make_external_main_table.py`.

**Not affected (inferred):** the pruned tile cache, the EAGLE meanpool caches, PathoBench (already rebuilt) and timing (which uses HISTAI).

**Collision check.**
- No TCGA extraction is currently running.
- `gpu_lock` will refuse to start while the TRIDENT CPU jobs (valentino_braf_v1, cptac_v1_ext) are running: their command lines contain "trident" and no `--device cpu`.
- Another user's Jupyter kernel holds 5.9 GB on the GPU.

---

## Decisions needed from the user

1. **Commit the per-slide `patch_size_lv0` work** (another session) before the TCGA rebuild. Then decide on a registry entry for the rebuild, or treat it as a reusable teacher cache as on 10-09, and refresh the stale blockers on `tcga_wsi_classification_v1` and `tcga_wsi_survival_v1`.
2. **Confirm or edit the pre-registration**: δ, AUROC over AUPRC as the single primary, the THUNDER margin unit, the benchmark list, and the seed policy. Note that SURGEN would fail at δ = 0.02 and Valentino would very likely fail.
3. **SPIDER**: contact HistAI for the mapping; approve the GPU near-duplicate check (needs a registry entry); approve "THUNDER without spider_*" as a sensitivity analysis; disclose SPIDER's internal train/test slide overlap.
4. **Energy wiring**: the owner of `efficiency.py` / `run_wsi_efficiency_benchmark.py` should paste the snippet in 0.3. FLOPs wiring needs the SDPA handle and the pos-embed workaround.
5. **Timing registry**: the timing runner uses `--run-name`, not `--experiment-id`, and `tcga_wsi_compute_frontier_v1` lists "efficiency benchmark measurements not produced" as a blocker. Decide whether the timing run counts under `wsi_baselines_v1` (status ready) or needs its own entry. Its job records so far all used timestamped run names.

## Next GPU step: timing benchmark in `eaf_timing` (needs an idle GPU; not launched)

Same arms and flags as the failed 2026-10-17 job, only the interpreter changes. `gpu_job.py` records the dirty state; run it after the `efficiency.py` fix is committed.

```bash
cd /data2/home/vcivale/projects/imaging/EAF
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI PYTHONPATH=$PWD
TS=$(date -u +%Y%m%dT%H%M%S)
ARMS=$(python3 -c "import json; c=json.load(open('$EAF_WSI_ROOT/results/gpu_jobs/timing_compute_rerun_20261017T020731/job_record.json'))['command']; print(' '.join(c[c.index('--arms')+1:c.index('--batch-size')]))")
/data2/home/vcivale/miniconda3/envs/eaf_timing/bin/python scripts/ops/gpu_job.py --name timing_compute_rerun \
  --out-dir $EAF_WSI_ROOT/results/gpu_jobs/timing_compute_rerun_$TS -- \
  /data2/home/vcivale/miniconda3/envs/eaf_timing/bin/python scripts/evaluation/run_wsi_efficiency_benchmark.py \
  --arms $ARMS --batch-size 64 --num-workers 7 --warmup-runs 1 --measured-runs 3 --device cuda:0 \
  --profiles default opt --modes compute --run-name baselines_v1_compute_rerun_$TS
```

- A pre-flight dry run (CPU) is already verified: add `--dry-run --skip-gpu-check` to the inner command.
- Peak VRAM on the 10-17 attempt was 17.1 GB.
