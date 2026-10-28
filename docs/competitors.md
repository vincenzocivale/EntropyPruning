# External token-reduction competitors (tile level, CONCH v1.5)

Evaluation-only competitors from recent work, run in their **own native configuration** and compared with
EAF on the accuracy-vs-compute plane. They never change the EAF recipe (`AGENTS.md`). Status:

- **HAC (WACV 2026): done** (S-HAC).
- **SDTP** (arXiv 2504.04514, an LLM method): on hold.
- **Token Transforming** (arXiv 2506.05709): dropped by the user.

## HAC — Head-wise Attention Correction for token merging (S-HAC)

**Paper.** Ichikawa, Motomura, Chu, Fujiki. *Efficient Vision Transformers via Token Merging with Head-wise
Attention Correction*. WACV 2026.

**Code.** https://github.com/ychikawa/HAC-ToMe @ `fe41cba9e13bdef544cb466815c5145bb0104030`.
- The repo has **no licence file**, so it was re-implemented with no code copied.
- On a timm ViT the re-implementation is numerically equivalent to `models/algo/tome_SHAC.py`:
  - calibrated E[D] matches within 1e-9;
  - output tokens match within 2e-7 (fp32) and 4e-16 (fp64).

**Label use.** Training-free and label-free.
- S-HAC has no parameters. Its per-block, per-head correction E[D] is measured once on unlabelled images.
- L-HAC (learned MLPs, trained with CE on labels) was **skipped** by user decision.

**Method.**
- Every block runs ToMe:
  - constant r merged tokens per block, CLS protected;
  - bipartite matching on head-mean keys;
  - size-weighted merge;
  - proportional attention (`+ log s`).
- S-HAC also adds E[D_l^(h)] to the diagonal attention logit of each token merged in block l−1 (paper Eq. 21).
- The control `tome_r*` is the same pipeline without the correction (the paper's "Prop Attn").

**Native configuration.** r = 20 (paper; ViT-L/MAE, Table 3); calibration on 10% of the ImageNet train set.

**Configuration here.**
- Frozen CONCH v1.5 (LoRA adapters disabled), 448 px, 784 patches, 24 blocks.
- `r20` is the native setting. `r60` is the EAF-matched compute point.
- Calibration: 256 seeded unlabelled train tiles per THUNDER dataset (3,840 total); one E[D] table per r, shared by
  all datasets.

**Files.**
- `src/models/tile/hac_tome.py`
- `tests/models/test_tile_hac_tome.py` (12 CPU tests)
- `scripts/evaluation/extract_tile_thunder_hac.py`

**Registry.**
- `configs/experiments/registry.toml`: `tile_competitors_hac_thunder_conch15`.
- `configs/registry/baselines.toml`: `methods.tile_comp_hac_shac`, `methods.tile_comp_hac_tome_prop`.

**Where it ran.**
- Calibration and extraction on dune (1 GPU), followed by probes in score-only mode.
- Publish pass and bootstrap on ekko.
- Results: `$EAF_WSI_ROOT/results/tile_eaf/evaluation/tile_competitors_hac_thunder_conch15/`, with
  `_competitor_summary/` holding the bootstrap table and the calibration files.

**Compute (GMACs per tile; fvcore and analytic agree).**

| Arm | GMACs/tile |
|---|---|
| Full | 269.2 |
| EAF `lora_k15` | 68.2 |
| r20 | 181.0 |
| r60 | 70.8 |

**Deviations.**
1. Calibration data are THUNDER train tiles (labels never read), not ImageNet train.
2. CONCH's attentional pooler gets the log-size bias but no HAC term, since it has no self-attention diagonal.
3. The official one-directional distortion `q(src)·k(dst)` is kept, including the code's `cat([d0, d0])`.
4. bf16 autocast at inference.

**Results.** THUNDER linear-probe balanced accuracy. Δ vs EAF is a paired test-set bootstrap (1000 resamples,
95% CI). The headline uses the 11 non-SPIDER datasets.

| Arm | GMACs | BA, mean of 11 | Δ vs Full | Δ vs EAF | Datasets with CI > 0 vs EAF | Datasets with CI < 0 vs EAF |
|---|---|---|---|---|---|---|
| Full | 269.2 | 0.840 | — | — | — | — |
| EAF lora_k15 | 68.2 | 0.800 | −0.040 | — | — | — |
| ToMe r20 | 181.0 | 0.816 | −0.024 | +0.016 | 6 | 0 |
| S-HAC r20 | 181.0 | 0.813 | −0.027 | +0.013 | 7 | 0 |
| ToMe r60 | 70.8 | 0.625 | −0.215 | −0.174 | 0 | 11 |
| S-HAC r60 | 70.8 | 0.628 | −0.212 | −0.172 | 0 | 11 |

Over all 15 datasets the means are: Full 0.853, EAF 0.814, S-HAC r20 0.829, S-HAC r60 0.658.

Per-dataset values: `_competitor_summary/summary/hac_summary.csv`. SPIDER datasets go in Extended Data.

**Reading.**
- **At EAF's compute** (r60, 70.8 vs 68.2 GMACs), per-block merging collapses: −0.17 BA vs EAF, significant on
  every dataset.
- **At the native r20**, it costs 2.7× EAF's GMACs and gains only +0.013 to +0.016 BA over EAF.
- **The head-wise correction itself** gives no gain over its own ToMe control on CONCH (mean 0.813 vs 0.816).
- **Likely cause:** a few CONCH heads have very large calibrated distortions (≈ −21 and −54 logits).
