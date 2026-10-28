# Supervised token-reduction oracles (tile level)

**These are SUPERVISED ORACLES.** Each one is trained per THUNDER task on that task's train labels and
selected on that task's val split. They are upper bounds for a task-specific pruner, never part of the EAF
recipe (`AGENTS.md`). Every table and figure must label them "supervised oracle (per-task training)".

Status: implemented and CPU-tested, with a 2-minute GPU smoke on hal. Registry entries are `blocked` until the
user approves the budget.

## Which methods and why

**Selection criteria**
- The method must need labels.
- It must run on a frozen or LoRA'd CONCH v1.5 ViT-L at 448 px.
- It must be a reference method in learned token reduction, with official code.
- Each one runs in its **own native configuration** (its paper's locations, schedule, keep rate or FLOP target),
  not at EAF's keep 0.15 after block 2.
- Comparisons are made on the accuracy-vs-GMACs plane.

| Method | Reference | Code (commit) | Licence | What learns |
|---|---|---|---|---|
| DynamicViT | Rao, Zhao, Liu, Lu, Zhou, Hsieh. *DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification*. NeurIPS 2021; extended as *Dynamic Spatial Sparsification for Efficient ViTs and CNNs*, IEEE TPAMI 2023 | https://github.com/raoyongming/DynamicViT (`1322e626`) | MIT | prediction modules + LoRA r8 + head |
| EViT (fine-tuned) | Liang, Ge, Tong, Song, Wang, Xie. *Not All Patches are What You Need: Expediting Vision Transformers via Token Reorganizations*. ICLR 2022 | https://github.com/youweiliang/evit (`5ca95a7c`) | Apache-2.0 | LoRA r8 + head |
| DiffRate | Chen, Shao, Xu, Lin, Zhang, Chao, Ji, Qiao, Luo. *DiffRate: Differentiable Compression Rate for Efficient Vision Transformers*. ICCV 2023 | https://github.com/OpenGVLab/DiffRate (`91ae3e37`) | **no licence file** → re-implemented, no code copied | per-layer prune/merge rates only (frozen backbone and head) |

The three methods cover the three families of learned token reduction:
- a learned scorer (DynamicViT);
- learned adaptation to a fixed attention rule, the fine-tuned counterpart of our off-the-shelf EViT
  baseline, which isolates the value of supervision;
- a learned per-layer compression schedule under a FLOP target (DiffRate). DiffRate is the only one with a
  FLOP-target knob, so it is the one that gives an EAF-matched point.

**Not chosen**
- **A-ViT** (CVPR 2022) and **AdaViT** (CVPR 2022): per-token or per-sample halting gives ragged sequences, so
  batched inference gains no dense wall-clock speed without custom kernels, and both need full fine-tuning.
- **ABMIL top-k** stays the slide-level oracle (`paper_plan.md`).

## Native configurations on CONCH v1.5 (24 blocks, 784 patches + CLS)

Locations are mapped to the same relative depth: 12-block {3, 6, 9} → 24-block {6, 12, 18}
(`scale_locations`).

| Variant | Config | Patch tokens per block | fvcore GMACs/tile (smoke) |
|---|---|---|---|
| full | — | 784 | 269.4 |
| `dynamicvit_r07` (native) | ρ=0.7 before blocks 6/12/18 → keep 0.7/0.49/0.343 of 784 | 784 ×6, 548 ×6, 384 ×6, 268 ×6 | 169.7 (0.63×) |
| `dynamicvit_r05` | ρ=0.5 | 784, 392, 196, 98 | ≈ 0.47× (est.) |
| `evit_ft_k07` (native) | keep 0.7 inside blocks 6/12/18, + 1 fused token | 784 → 550 → 386 → 272 | 170.8 (0.63×) |
| `evit_ft_k05` | keep 0.5 | 784 → 393 → 198 → 100 | ≈ 0.47× (est.) |
| `diffrate_f687` (native) | target 0.687 × full analytic GMACs (= ViT-L MAE 42.3/61.6) | learned | target ≈ 185 |
| `diffrate_f503` | 0.503 (= 31.0/61.6) | learned | target ≈ 135 |
| `diffrate_eafmatch` | 0.25 ≈ EAF src02_keep15 (~66 analytic GMACs) | learned | target ≈ 67 |

DynamicViT and EViT prune for the first time at 1/4 depth, so they can never go below 25% of the FLOPs.
Only DiffRate reaches EAF's operating point.

## Implementation

**Files**
- `src/models/tile/supervised_oracles.py`: `SupervisedOracleEncoder`, `OracleSpec`, the losses, and the
  compute accounting.
- `scripts/training/train_tile_oracle.py`: teacher head → training → val selection → export.
- `tests/models/test_tile_supervised_oracles.py`: 24 CPU tests.

**Encoder mechanics**
- The trunk's `blocks` are swapped for a runner while the oracle forward runs.
- The CONCH attentional pooler gets the same key policy and token sizes as the trunk. LoRA layers are
  injected in place.
- `teacher()` = the frozen full model with adapters disabled.

**DynamicViT**
- `PredictorLG`, `softmax_with_policy` and `DistillDiffPruningLoss_dynamic` are ported, with the DeiT
  settings: `mse_token=True`, `ratio_weight=2`, `distill_weight=0.5`, `clf_weight=1`.
- Training uses hard Gumbel masks; inference uses real top-k removal of `int(784·ρ^s)` tokens.

**EViT**
- Pruning happens after the attention residual: keep ceil(r·n) tokens by head-mean CLS attention, plus one
  token fused with unnormalised CLS-attention weights, then the MLP.
- Training equals inference.
- `adjust_keep_rate` cosine warm-up 1 → r. The 300-epoch schedule (start 10, shrink 100) is rescaled to
  the step budget.

**DiffRate**
- Every block except block 0 runs: attention with proportional (log-size) bias → sort by CLS attention →
  prune → merge into the most similar kept token (sizes weighted by similarity).
- Candidates: 784 → 16 in steps of g=16. This is the paper's g=4 of 196, rescaled.
- STE ceil/min proxies.
- Loss: CE + 5·(GMACs − target)², with GMACs rescaled so that the full model = 61.6, the paper's ViT-L
  units, to keep λ's relative weight.
- AdamW on the rate logits only, lr 0.01 → 0.001 cosine, 3 epochs.

**Compute**
- `measure_gmacs` uses fvcore with an SDPA handle. CONCH's bicubic position-embedding interpolation is
  frozen to a constant so that it can be traced.
- `analytic_gmacs` is computed on the observed token schedule with the `token_baselines.arm_macs`
  conventions (fvcore and analytic agree within 1.5%), so oracle points sit on the same axis as the D1
  baselines.

**Selection and evaluation**
- The model is selected on val balanced accuracy of its own head (≤ 5k val images, every 1000 steps).
  DiffRate states are eligible only within 2% of the target.
- The selected oracle exports `full` + `<variant>` embeddings for train/val/test in the
  `extract_tile_thunder_arms.py` layout, scored by the unchanged `evaluate_tile_thunder_arms.py`: linear
  probe, kNN, SimpleShot, ECE, bootstrap vs Full, CKA.
- The own-head test balanced accuracy is also reported in `oracle_summary.json`.

### Deviations from the papers (all forced by the setting; disclose in Methods)

1. **No ImageNet-pretrained classifier.** A class-balanced linear "teacher head" is fitted on full frozen
   CONCH embeddings: ≤ 50k train images, wd ∈ {0, 1e-4, 1e-3, 1e-2} chosen on val.
   - DynamicViT/EViT start from it.
   - DiffRate keeps it frozen, as its pretrained head is.
   - The teacher logits for DynamicViT's KL come from this head on the full model.
2. **LoRA r8 instead of full fine-tuning** (DynamicViT/EViT). This matches the EAF distillation budget,
   lr 2e-4. Predictor lr is 1e-3, head lr 1e-4, AdamW wd 0.05, 5% warm-up + cosine, bf16, grad-clip 5,
   gradient checkpointing.
3. **Budget.** At most 30 epochs (DynamicViT/EViT fine-tuning) or 3 epochs (DiffRate), capped at 250k
   images seen. 250k is about one EAF distillation epoch (≈2.5k slides × 100 tiles).
4. **No DeiT augmentation, mixup or label smoothing.** Only the THUNDER transform is applied. CE is
   class-balanced, as the THUNDER probes are.
5. **Locations rescaled** to 24 blocks; DiffRate granularity rescaled to 784 patches.
6. **The embedding is CONCH's attentional-pooler output**, not a CLS token. Masks and sizes are therefore
   also applied in the pooler.

## Commands (after the user sets `status = "ready"`)

```bash
export EAF_WSI_ROOT=<WSI store>   # hal: see docs/phase0_report.md
TH=$THUNDER_BASE_DATA_FOLDER/datasets
# one dataset, one variant (repeat over datasets; the full arm is exported only by the first variant)
python scripts/training/train_tile_oracle.py --experiment-id tile_supervised_oracles_conch15 \
  --variant-id dynamicvit_r07 --method dynamicvit --keep-rate 0.7 --prune-locations 6 12 18 \
  --dataset crc --base-data-folder $TH --gradient-checkpointing --batch-size 16
python scripts/training/train_tile_oracle.py --experiment-id tile_supervised_oracles_conch15 \
  --variant-id evit_ft_k07 --method evit_ft --keep-rate 0.7 --prune-locations 6 12 18 --dataset crc ...
python scripts/training/train_tile_oracle.py --experiment-id tile_supervised_oracles_conch15 \
  --variant-id diffrate_f687 --method diffrate --target-flops-ratio 0.687 --granularity 16 --dataset crc ...
# score (CPU)
python scripts/evaluation/evaluate_tile_thunder_arms.py --experiment-id tile_supervised_oracles_eval_thunder_conch15 \
  --variant dynamicvit_r07=dynamicvit_r07 \
  --emb-dir $EAF_WSI_ROOT/caches/experiments/tile_supervised_oracles_conch15/dynamicvit_r07/seed_42/thunder_embeddings \
  --base-data-folder $TH --scratch <scratch> --host hal
```

Smoke (no registry, output only under `--smoke-dir`): add `--smoke --smoke-dir /tmp/... --max-steps 40`.

## Smoke (hal A100-PCIe-40GB, idle; bach, bs 16, 40 steps, bf16, gradient checkpointing)

| Variant | Train img/s (steps only) | Peak GiB | fvcore GMACs | Own-head test BA | Linear-probe BA (Full 0.888) |
|---|---|---|---|---|---|
| dynamicvit_r07 | 10.3 | 7.3 | 169.7 | 0.79 | 0.784 |
| evit_ft_k07 | 35.7 | 3.6 | 170.8 | 0.87 | — |
| diffrate_f687 | 11.6 | 8.6 | 152.7 (still moving toward the 185 target) | 0.83 | — |

These are 40-step runs: they show the pipeline is wired end to end (training → selection → export →
`evaluate_tile_thunder_arms.py --score-only`). They are not results.

## Cost (A100-40GB, smoke throughputs, bs 16 + checkpointing; conservative)

**Assumptions**
- Training images per dataset = min(epochs × N_train, 250k).
- Teacher head = min(N_train, 50k) + 5k val at ~100 img/s.
- Export = train + val + test of every dataset: oracle at ~150 img/s; Full once at ~100 img/s (2.33M images).
- Selection evaluations ≈ 1 h per variant over the 15 datasets.

| Variant | Training images (15 datasets) | Training h | + teacher / selection / export h | **GPU-h, 15 datasets** | **GPU-h, 5 datasets** |
|---|---|---|---|---|---|
| dynamicvit_r07 | 3.14M | 85 | 7 | **92** | **25** |
| evit_ft_k07 | 3.14M | 25 | 7 | **32** | **8** |
| diffrate_f687 | 2.34M | 56 | 7 | **63** | **9** |
| Full export (once) | — | — | 6.5 | **6.5** | **0.5** |
| **Native trio** | | | | **≈ 195** | **≈ 43** |
| + dynamicvit_r05, evit_ft_k05, diffrate_f503, diffrate_eafmatch | | | | +250 → **≈ 445** | +52 → **≈ 95** |

**Reduced option: 5 datasets**
- bracs, break_his, ccrcc, crc, tcga_crc_msi: several organs, small to large, binary/multiclass, morphology +
  MSI.
- No `spider_*` (leakage caveat) and no wilds/esca/tcga_tils/tcga_uniform (the largest exports).

**Cost notes**
- DynamicViT dominates. It runs a teacher forward and masked dense attention through all 24 blocks.
- bs 32 without checkpointing on a dedicated GPU should cut all training figures by about 1.3–1.5×.
- Capping training at 100k images cuts DynamicViT to ≈ 40 h on 15 datasets.
