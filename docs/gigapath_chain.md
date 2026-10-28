# Prov-GigaPath EAF chain (second tile FM + second slide FM)

Status: **preparation only** (2026-10-20). Code, tests and design are in place. No training, cache
extraction or benchmark has run, and every registry entry is `blocked` pending user approval.
The frozen CONCH v1.5 + TITAN recipe is inherited unchanged: Tile-EAF `src02` / keep 0.15,
WSI-EAF `src01` / keep 0.15 (AGENTS.md: ablations only on CONCH + TITAN).

Notation: **[V]** = verified on hal (code read, unit test or run); **[I]** = inference / estimate.

## Decisions — 2026-10-20 (user, relayed by the coordinator)

1. **Smoke test approved** under the project GPU lock and the ≤ 10 GB memory limit. Only the process-name scan of
   `gpu_lock.exclusive_gpu_job` is skipped (`check_processes=False`): its matches were CPU-only TRIDENT jobs and other
   sessions' shell watchers. The test must not start if `nvidia-smi` shows real GPU compute (util > 10% or any compute
   app besides amagi's idle 5.9 GB kernel).
2. **WSI target = dense-equivalent final-layer CLS attention** (`attention/global_to_tiles_mass_share`). The true
   dilated-effective attention is stored alongside (`attention/global_to_tiles_dilated_effective`) for diagnostics.
   Segment lengths are **not** rescaled after pruning, and kept tiles stay in **input order**.
3. **Slide readout = `encoder_out`** (`model(x, coords)[0]`).
4. **Budget.**
   (a) Single-pass FF + EE tile cache: implemented in `src/wsi_pipeline/dual_tile_cache.py` +
   `scripts/features/cache_tile_dual.py` (one WSI read, two forwards on one resident backbone; both cache_ids identical
   to `eaf.py cache tile`).
   (b) Downstream scope first: CPTAC (`external_v1_paper`), PathoBench panel (BRACS, MUT-HET-RCC, UCLA-lung), SURGEN,
   Valentino; `tcga_wsi_v1` deferred.
   **Caveat:** `external_v1_paper` trains its heads on TCGA (`configs/registry/external_benchmark.toml`:
   `train_cache_key = "tcga_v1"`, `test_cache_key = "cptac_v1"`). Without TCGA GigaPath caches only the CPTAC *test*
   side exists, so the TCGA→CPTAC evaluation stays blocked. The deferred TCGA line is a prerequisite for it.
5. All registry entries stay `blocked`. Long runs need separate approval and will be launched by the user personally.
   The THUNDER checkpoint symlink is **not** created (not approved).

## 1. Inventory

| Item | State |
|---|---|
| Weights | `prov-gigapath/prov-gigapath` is gated, and the existing HF token already has access [V]. Pinned snapshot `64f9e26c15019f2d4f6d9113c6822f88bb16b01b` is downloaded to the HF cache: `pytorch_model.bin` 4.54 GB, `slide_encoder.pth` 345 MB, `config.json` [V]. No licence was accepted and no credentials were requested in this work. |
| THUNDER path | `--model-name provgigapath` (THUNDER `get_prov_gigapath`) reads `$THUNDER_BASE_DATA_FOLDER/pretrained_ckpts/provgigapath/pytorch_model.bin`. **That file does not exist yet** [V]. `src.models.gigapath_tile.ensure_thunder_checkpoint(link=True)` symlinks it to the pinned blob (not run yet: needs approval). |
| Package | `gigapath` 0.1.0 is installed in `eaf_env` and `eaf_timing` from `prov-gigapath@55431e0`, with vendored `torchscale` and `fairscale` 0.4.13 [V]. torch 2.5.1+cu124, timm 1.0.20, peft 0.10.0 [V]. |
| flash-attn | **Absent** in every env [V]. The LongNet layers assert `flash_attention=True` and call `flash_attn_func`. `gigapath_longnet.install_exact_attention_kernel()` installs an *exact* stand-in returning the same `(out, lse)`: `aten._scaled_dot_product_efficient_attention(compute_log_sumexp=True)` on CUDA, chunked softmax on CPU. **No separate env and no flash-attn build is needed.** Exactness is tested on CPU against the official forward. |
| Existing adapter | `src/wsi_pipeline/wsi_models/gigapath.py` `ProvGigaPathAdapter` is embedding-only (`native_attention=False`). It loads via `create_model("hf_hub:...")`, which force-downloads into `~/.cache/slide_encoder.pth`: the same filename GigaPath-Flash would use (`gigapath/slide_encoder.py` L230-233) [V]. It is left untouched. The new chain uses `gigapath_attention.load_gigapath_slide_encoder` (pinned local file, strict key check). |
| Related baseline | `wsi_baselines_v1/gigapath_flash` (ViT-S/16 384-d + LongNet 12L/384d, `baseline_external.py`) is a different model. Its torch stand-in `_attn_lse` materialises `[B,H,L,L]` fp32, which is infeasible for GigaPath's 32k/185k-token segments at HISTAI sizes. |
| Caches | **No Prov-GigaPath tile or slide cache exists** under `$EAF_WSI_ROOT/caches` (HISTAI, TCGA, CPTAC, panel, SURGEN, Valentino) [V]. |

## 2. Architecture (from code)

### 2.1 Tile encoder [V]
`config.json` @64f9e26: `vit_giant_patch14_dinov2` **with `patch_size=16`**, `img_size=224`, `depth=40`,
`num_heads=24`, `embed_dim=1536`, `init_values=1e-5` (LayerScale), `mlp_ratio=5.33334`, `global_pool="token"`.
So it is a ViT-g/16 with **196 patch tokens + 1 CLS and no register tokens**, not "ViT-g/14, 256 patches".
It has ~1.13 B params [I: standard ViT-g count; the smoke test prints the exact number].
Transform (THUNDER `pretrained_models.py` L583-608, GigaPath `pipeline.py`): Resize 256 bicubic → CenterCrop 224 → ImageNet norm.

The final-block CLS attention is extracted exactly as for CONCH, Virchow2 and UNI2-h:
* the timm `Attention` runs fused SDPA, so the attention matrix never exists. `OnlineAttentionTeacher._target_attention`
  (`online_tile_eaf.py` L122-141) and `HookedViTTileTeacherAdapter._make_final_attn_hook` (`model_adapters.py`
  L273-315) recompute **only the CLS query row** from `qkv` in a forward *pre*-hook on block 39. They then average over the 24 heads,
  drop the CLS column and L1-renormalise. Unit test: identical to the attention the non-fused path really computes
  (captured at `attn_drop`), max abs diff < 1e-5 on a tiny GigaPath-family ViT.
* `PrunedLoRAEncoder._pruning_hook` (L304-320) keeps the 1 prefix token + top-k patches after block 2: round(196·0.15)=29.
  LoRA targets `qkv/proj/fc1/fc2` exist (as on every timm ViT, `proj` also matches `patch_embed.proj`, the pre-existing behaviour).
* **No tile code change is needed.** `train_tile_eaf.py` / `distill_tile_encoder.py` / `eaf.py cache tile` run with
  `--model-name/--encoder provgigapath` once the THUNDER checkpoint path exists. `src/models/gigapath_tile.py` adds only
  the pinned loader, a contract check and the THUNDER link.

### 2.2 Slide encoder [V]
`gigapath_slide_enc12l768d` = `LongNetViT(embed_dim=768, depth=12, mlp_ratio=4)` (`slide_encoder.py` L256-259) with
LongNet config `LongNet_12_layers_768_dim`: 16 heads × 48, FFN 3072, `subln=True`, pre-norm, final encoder LayerNorm
(`LongNetConfig.py` L166-179, `architecture/config.py`).
* **Input**: `patch_embed = Linear(1536→768)`; positions = fixed 2D sin-cos, `pos = floor(x/256)·1000 + floor(y/256) + 1`
  on a 1000×1000 grid (`coords_to_pos` L167-180). Coords must be in **20x pixels of 256-px tiles**. The buffer has
  (1e6+1)×768 entries, i.e. 2.9 GiB in fp32 on the GPU. CLS gets `pos_embed[0]`. Tiles stay in **input order** (no sorting or scattering).
* **Dilated attention** (`dilated_attention.py`). The model overrides the config defaults (`LongNet.py` L91-128) with
  `segment_length = [1024, 5792, 32768, 185363, 1048576]` (`get_optimal_segment_length(262144, 256)`, L137-155) and
  `dilated_ratio = [1, 2, 4, 8, 16]`. Per branch (L199-210): segments of `min(sl, L)` tokens (L83-90); inside a segment the
  heads are split into `dr` groups and group `r` sees positions `≡ r (mod dr)` (`dense_to_sparse` L16-31). Branch outputs are
  merged with weights `softmax_b(lse_b)` (`scattering` L100-131). For HISTAI-size bags (L ≤ 65k), branches 1-4 are all
  *global* with dilation 2/4/8/16 on 8/4/2/1 heads, and branch 0 is local dense attention over 1024-token windows.
* **Readout**: `global_pool=False` (default and official) → `norm(x)[:, 0]` (CLS) (L214-222).
  * `model(x, coords)` (`all_layer_embed=False`) applies the encoder's final LayerNorm, then `norm`.
  * The official `run_inference_with_slide_encoder(...)["last_layer_embed"]` (`pipeline.py` L166-190) uses
    `all_layer_embed=True`, whose states skip that final LayerNorm. These are **two slightly different embeddings**.
  * Default here: `encoder_out` (= `model(x, coords)[0]`, same as `ProvGigaPathAdapter` and the GigaPath-Flash baseline).
    `last_layer_embed` is available through `--readout`.

### 2.3 Re-implementation used by EAF
`src/models/wsi/gigapath_longnet.py::run_longnet_vit` re-implements `LongNetViT.forward` + `Encoder.forward` with
hidden capture, final-layer CLS attention and pruning in a single pass. `check_longnet_contract` asserts every config
assumption: `embed_scale=1`, no `embed_positions`/`layernorm_embedding`/relative position/xpos/multiway/MoE, pre-norm,
`attention_dropout=0`. Unit tests on a tiny official `LongNetViT`, with the official ratios and with a ratio that does not divide
16 heads: `encoder_out` and `last_layer_embed` match the official forward; hidden states match `encoder_states`.

## 3. Attention-target design (key decision)

### 3.1 What the final layer really computes
The LSE merge is algebraically one softmax over the multiset union of keys. For the CLS query (position 0) and head `h`:

    p_h(j) = m_h(j)·exp(s_h(j)) / Σ_j' m_h(j')·exp(s_h(j')),   s_h(j) = q_h(CLS)·k_h(j)/√48

where `m_h(j)` = number of branches in which head h's CLS sees token j (`cls_key_multiplicity`).
**Test:** Σ_j p_h(j)·v_h(j) → inner LN → out_proj reproduces the layer's real CLS output (atol 1e-5), including head padding.

Consequences for GigaPath's geometry [V by multiplicity test; numbers are arithmetic]:
* heads 8-15 never see past sequence position 1023; heads 0-7 see only even positions beyond it; at odd positions ≥ 1025, `p ≡ 0`
  for **all** heads;
* at the HISTAI median (1,371 TRIDENT tiles → 5,484 GigaPath tiles) ≈ 41% of tiles get exactly zero final-layer CLS attention;
  at the max (64,760 tiles) ≈ 49%. The zeros depend on **sequence position** (input order), not content;
* the first 1,023 tiles get attention in every head, so their head-mean mass is inflated by position.

### 3.2 Decision: target = **dense-equivalent final-layer CLS attention**

    a(j) ∝ mean_h softmax_j(s_h(j)) over all tiles   (CLS column dropped, renormalised)

(`attention/global_to_tiles_mass_share` in the GigaPath teacher cache. `global_to_tiles_dilated_effective` stores `p_h` for diagnostics.)

Rationale:
1. The model's own learned final-layer CLS query/key affinities are kept; only the sparsity pattern is removed.
   LongNet's dilation is a compute approximation of dense attention. Its zeros carry no content signal, and a content-based
   forecaster cannot learn sequence parity (KL against structural zeros would be dominated by noise).
2. It matches the regime the pruned model actually runs in: after keep 0.15 the median slide has ~823 tokens < 1024. Every
   head then sees every kept token in branch 0, so the pruned encoder's last layers are effectively dense.
3. It keeps the same contract as tile and TITAN targets: CLS→token probabilities, head mean, L1 renormalisation (done by
   `WSIForecasterDataset`), stored `[1, H, N]` so `--target-layer -1` selects it, and `train_wsi_eaf.py` runs unchanged.
4. It is O(N) memory (CLS query only), even at 65k tokens.

Alternatives (documented, not default):
* **Dilated-effective** `p_h` (faithful to the computation). Kept in the cache as a sensitivity check: report ρ/top-k of the
  trained forecaster against both.
* **Attention rollout** through the 12 dilated layers: it captures indirect flow, so tiles invisible to the final CLS still
  receive credit. It needs per-layer *all-query* dilated attention (cost ≈ one extra forward per layer, implemented per
  branch/segment); dense N×N matrices are infeasible at 65k. Gradient-free; recommended only if the dense-equivalent
  forecaster fails the raw-attention baseline.
* **If the readout were mean pooling** (`global_pool=True`, available in GigaPath for fine-tuning; not the default), the
  final CLS row would be irrelevant to the embedding. The importance would then be rollout towards the mean token (column mass
  of the rolled-out matrix) or the per-token contribution norm. Not needed: the default and official readout is CLS.

### 3.3 Pruning × dilation geometry
* Pruning happens after layer L=1 (`src01`), on the tile tokens of layer 1's output; CLS is always kept.
* Kept tokens are **re-sorted to input order** (`preserve_order=True`). LongNet's segment/dilation assignment depends on sequence
  position, and order preservation keeps segments spatially coherent. The TRIDENT row order and the 2×2 sub-tile order
  (`make_gigapath_coords.py`) are local.
* Segment lengths and ratios are **not rescaled**. After pruning, a 1024-token segment covers ~6.7× more slide area, and bags
  under 1024 tokens become fully dense in branch 0. The geometry therefore changes towards denser, more global attention,
  a superset of the pretrained connectivity. This is accepted; the LoRA distillation (layers 2-11) compensates.
  Rescaling `sl·keep` would change pretrained hyper-parameters, so it is not implemented (possible sanity check only).
* No positional re-slicing is needed: positions are added once at the input and travel with the kept hidden states. This is
  unlike TITAN, whose ALiBi bias must be re-sliced (`pruned_titan.py` L146-150).

### 3.4 Forecaster
Default: reuse `WSIDenseForecaster(embed_dim=768)` (`--architecture dense`), not the ALiBi variant:
* GigaPath has no ALiBi; position is already in the layer-1 hidden state (additive sin-cos). `train_wsi_eaf.py` L322-329
  explicitly allows `dense` for hidden-state inputs.
* `build_alibi_bias` materialises `[H, N, N]` (`alibi.py` L267-308): 4·65k² fp32 = 67 GB at the HISTAI max, which is
  infeasible. Plain dense uses SDPA (memory-efficient).
`PrunedLoRAGigaPathSlideEncoder` accepts both (ALiBi is used only if `isinstance(..., WSIDenseForecasterALiBi)`).

## 4. Implementation (new files only)

| File | Content |
|---|---|
| `src/models/gigapath_tile.py` | pinned tile loader (THUNDER-identical), `check_tile_contract`, `ensure_thunder_checkpoint` |
| `src/models/wsi/gigapath_longnet.py` | exact `flash_attn_func` stand-in, dilated geometry, CLS multiplicity, effective / dense-equivalent CLS attention, `run_longnet_vit` (hidden + attention + pruning) |
| `src/models/wsi/pruned_gigapath.py` | `PrunedLoRAGigaPathSlideEncoder`: LoRA `q/k/v/out_proj, fc1, fc2` (encoder layers only), forecaster pruning after `prune_layer`, input-order kept indices, base Dropout/DropPath frozen in train mode, `encode_with_selection`, LoRA-only state dict |
| `src/wsi_pipeline/wsi_models/gigapath_attention.py` | `load_gigapath_slide_encoder` (pinned, strict, dropout 0), `GigaPathAttentionAdapter` (eaf.wsi.fm_output.v1 keys) |
| `scripts/features/make_gigapath_coords.py` | CPU: TRIDENT 512 px @ 20x → exact 2×2 256 px @ 20x coords files + registry; `--manifest` also writes the derived `manifest_2x2.csv` |
| `src/wsi_pipeline/dual_tile_cache.py` + `scripts/features/cache_tile_dual.py` | single-pass FF + EE tile caches (one WSI read; adapters off → frozen full arm with the standard CLS-attention hook; adapters on → pruned arm); cache_ids identical to `eaf.py cache tile`; per-arm resume; atomic writers |
| `GigaPathEAFAdapter` (in `gigapath_attention.py`) + `cache_wsi_teacher_gigapath.py --eaf-checkpoint` | EE slide embeddings from a `distill_wsi_gigapath.py` checkpoint (+ `auxiliary/kept_index`) |
| `scripts/features/cache_wsi_teacher_gigapath.py` | GigaPath twin of `cache_wsi_teacher.py`; reuses its `extract_one` |
| `scripts/training/distill_wsi_gigapath.py` | runs `distill_wsi_titan.main()` unchanged with TITAN loader/student swapped (registry, splits, loss, checkpoints identical) |
| `tests/models/test_gigapath_tile.py`, `tests/models/test_gigapath_longnet.py`, `tests/scripts/test_gigapath_scripts.py` | CPU tests, tiny random configs, no weights (45 in total incl. `tests/wsi_pipeline/test_dual_tile_cache.py`) |

Not edited: `distill_wsi_titan.py`, `cache_wsi_teacher.py` (uncommitted changes by others), `wsi_models/factory.py`, `gigapath.py`.
`train_wsi_eaf.py`, `train_tile_eaf.py`, `distill_tile_encoder.py` and `eaf.py cache tile` need **no** change.

Optional follow-up patches (not applied; files owned by other work):
1. `scripts/features/cache_wsi_teacher.py`: add `"gigapath"` to `--model` and dispatch to `GigaPathAttentionAdapter`
   (makes the thin twin redundant).
2. `src/wsi_pipeline/tile_cache_pipeline.py::cache_one_slide`: `OpenSlideCoordinateDataset(..., output_size=adapter.input_size)`
   resizes the 256 px region to 224 before GigaPath's own Resize 256 → CenterCrop 224. The field of view is the same as
   official (central 87.5%), but with one extra resampling. Use the transform's first `Resize` size (256) as `output_size`
   when the transform contains Resize+CenterCrop.

## 5. Magnification / tiling
* GigaPath native: **256 px tiles at 20x (0.5 mpp)** → CenterCrop 224 (tile encoder). The slide encoder grid unit is 256 px @ 20x.
* Repo TRIDENT geometry: **512 px @ 20x** (`20x_512px_0px_overlap`). Feeding a 512 px tile resized to 224 would be ~0.44× the
  native scale (≈ 8.75x apparent magnification), off-distribution for both encoders.
* Required re-tiling: an **exact 2×2 split** of every TRIDENT tile (same tissue mask as all CONCH/TITAN arms, as GigaPath-Flash
  does), via `make_gigapath_coords.py` (CPU-only, coords files only). Consequences: **4× the tiles**. HISTAI core goes from 12.08 M to
  48.3 M tiles (median 5,484, p95 26,552, max 64,760 per slide). The 40x/80x cohorts work unchanged, because coords are
  converted with each slide's lattice step (`to_gigapath_coords`).
* Online Tile-EAF training does not need new coords: `--tile-size-at-target-mag 256` jitters 256 px crops inside each
  512 px window. Teacher caches and slide-level inputs do need the 2×2 grid.

## 6. GPU plan v1 (full scope, superseded by §7)

**Throughput basis.** The GPU smoke test (`smoke_gpu.py`, 4 tiles + 2k/16k-tile slides) could not run: the
project GPU guard (`gpu_lock.exclusive_gpu_job`) refused while CPU-only TRIDENT jobs were running, and the guard was
not bypassed. All rates below are therefore **[I]**, scaled from runs measured on hal (single A100-40GB):
* Virchow2 full HISTAI tile cache: 12.08 M tiles in ~31 h wall (≈108 tiles/s, read-bound).
* Tile forecaster, 20 epochs × 1.232 M tiles: Virchow2 46 h wall (122.6 tiles/s in epoch 0); UNI2-h 38 h (183 tiles/s).
* Tile distillation, 20 × 246.4 k tiles: Virchow2 9.4 h (172 tiles/s); CONCH v1.5 19.2 h (86 tiles/s).
* TITAN WSI forecaster: 52 slides/s. TITAN WSI distillation: 1.78 slides/s (10 epochs × 3,843 slides).
* ViT-g/16 @ 224 is ≈ 455 GFLOP/tile, comparable to CONCH v1.5 @ 448 (≈ 536 GFLOP). Compute ceiling ≈ 330 tiles/s at
  ~150 TFLOPS achieved [I].

Assumed rates: full-encoder cache R_full = 200 tiles/s (range 110–330); pruned cache R_pruned = 250 tiles/s (read-bound).
**Re-run `smoke_gpu.py` in an idle-GPU window, then rescale.**

| # | Step | Command (abridged) | Registry id | GPU-h [I] | Disk |
|---|---|---|---|---|---|
| 0 | CPU prep: THUNDER ckpt link; 2×2 coords for HISTAI + every eval cohort; 2×2 HISTAI manifest variant (`coords_path` → 2×2 files) | `ensure_thunder_checkpoint(link=True)`; `make_gigapath_coords.py --coords-registry … --output-dir …` | – | 0 | < 5 GB |
| 1 | HISTAI full GigaPath tile cache (teacher targets + WSI teacher input), 48.3 M tiles | `eaf.py cache tile --encoder provgigapath --slides … --coords-registry <2x2> --patch-size 256 --stride 256 --dataset histai --output-dir caches/tile_eaf/histai_eaf_wsi_v1/provgigapath_2x2`; `eaf.py cache index-tile` | reusable teacher cache (dataset-centric, no exp id) | **67** (41–122) | 170 GB |
| 2 | Tile-EAF forecaster src02 (500 tiles/WSI, 20 ep, cached targets) | `train_tile_eaf.py --experiment-id tile_forecaster_gigapath --variant-id src02 --model-name provgigapath --manifest <2x2 manifest> --target-cache-index <idx> --default-patch-size 256` | `tile_forecaster_gigapath/src02` | **46** (38–60) | < 1 GB |
| 3 | Tile distillation keep 0.15 (100 tiles/WSI, 20 ep, LoRA r8) | `distill_tile_encoder.py --experiment-id tile_joint_source_keep_gigapath --variant-id src02_keep15 --model-name provgigapath --forecaster-ckpt … --target-cache-index <idx> --keep-ratio 0.15 --default-patch-size 256` | `tile_joint_source_keep_gigapath/src02_keep15` | **15** (10–25) | < 1 GB |
| 4 | HISTAI pruned tile cache (WSI student input), 48.3 M tiles | `eaf.py cache tile --pruned-adapter-ckpt <step3 best.pt> --thunder-model-name provgigapath … --output-dir caches/experiments/tile_joint_source_keep_gigapath/src02_keep15/seed_42/tile_pruned` | (derived cache of step 3) | **54** (22–122) | 170 GB |
| 5a | Full-tile + full-slide teacher (5,495 slides) | `cache_wsi_teacher_gigapath.py --tile-cache-dir <step1>/<cohort> --output-dir caches/wsi_eaf/histai_core_v1/provgigapath_2x2__prov_gigapath/<cohort>` | (teacher_wsi_root of `wsi_forecaster_gigapath`) | **1.5** (1–4) | ~6 GB |
| 5b | Student-source cache, hidden layer 1 | same script, `--tile-cache-dir <step4>/<cohort> --hidden-layer 1 --output-dir …/seed_42/wsi_source/<cohort>` | (source_wsi_root) | **1.5** (1–4) | ~80 GB |
| 6 | WSI-EAF forecaster src01 (dense, 20 ep) | `train_wsi_eaf.py --experiment-id wsi_forecaster_gigapath --variant-id src01 --tile-input-root <step4> --source-wsi-root <5b> --teacher-wsi-root <5a> --input-source titan_hidden --titan-hidden-layer 1 --architecture dense --tile-encoder provgigapath --wsi-encoder prov_gigapath` | `wsi_forecaster_gigapath/src01` | **4** (2–8) | < 1 GB |
| 7 | WSI distillation keep 0.15 (10 ep) | `distill_wsi_gigapath.py --experiment-id wsi_joint_source_keep_gigapath --variant-id src01_keep15 --tile-input-root <step4> --teacher-wsi-root <5a> --forecaster-checkpoint <step6> --keep-ratio 0.15` | `wsi_joint_source_keep_gigapath/src01_keep15` | **20** (10–40) | < 1 GB |
| 8a | Downstream full tile caches (FF): TCGA 83.8 M, CPTAC 23.3 M, panel 32.5 M (BRACS 8.0, MUT-HET-RCC 16.2, SURGEN 8.0, Valentino 0.24, UCLA 0.07) = 139.6 M tiles | `eaf.py cache tile --encoder provgigapath` per cohort on 2×2 coords | `wsi_eval_downstream_gigapath/full_baseline` | **194** (118–352) | 485 GB |
| 8b | Downstream pruned tile caches (EE) | `eaf.py cache tile --pruned-adapter-ckpt <step3>` per cohort | `wsi_eval_downstream_gigapath/eaf_final` | **155** (64–352) | 485 GB |
| 8c | Downstream slide embeddings: full GigaPath (FF) + WSI-EAF (EE), ~12.1 k slides | `cache_wsi_teacher_gigapath.py` (FF); EE through the evaluation path | idem | **7** (4–15) | ~10 GB |
| 9 | THUNDER at keep 0.15 (15 datasets; full + pruned) | `evaluate_tile_thunder.py --experiment-id tile_eval_thunder_gigapath --variant-id final --pruned-checkpoint <step3>` | `tile_eval_thunder_gigapath/final` | **4** (2–6) | ~20 GB |
| | **Total (seed 42)** | | | **≈ 570** (≈ 330–1,100) | **≈ 1.4 TB** |

Per-benchmark split of step 8 (FF + EE tiles): `tcga_wsi_v1` ≈ 210 h; `external_v1_paper` (TCGA train + CPTAC test) adds
≈ 58 h; `pathobench_panel_v1` + SURGEN + Valentino ≈ 81 h; CAMELYON later (not counted). Extra seeds 43 and 44 for
steps 2, 3, 6 and 7 add ≈ 170 h. Each seed's pruned caches (steps 4 and 8b) add ≈ 210 h more, unless only seed 42 is cached.

Mitigations (decisions for the user):
1. Run CPTAC + panel first (≈ 139 h), then TCGA.
2. Add a single-pass FF+EE tile cache (one pixel read, two forwards). This new code path is not written and would save
   ~40% of step 8.
3. Store no placeholder `final_attention` in pruned caches (−19 GB HISTAI, −55 GB downstream).
4. Reading 512 px regions once and splitting them in memory would remove the 4× OpenSlide call overhead of 256 px reads [I].

## 7. Runbook and time budget (reduced scope, single-pass cache) — 2026-10-20

Nothing in this section has been launched. The user launches the long runs personally, after flipping the
registry entry named in each step from `blocked` to `ready` and committing the registry.

### 7.1 Throughput: measured vs assumed

| Quantity | Value | Status |
|---|---|---|
| OpenSlide read, GigaPath 2×2 256 px tiles (median HISTAI slide, 1,401 TRIDENT tiles, 8 workers, transform included) | **63.4 tiles/s** (= 15.9 TRIDENT-tile areas/s) | **measured** 2026-10-20 14:5x, under heavy host load (load avg ≈ 225 on 320 cores, mostly other users) |
| Same slide, TRIDENT 512 px tiles | **25.6 tiles/s** | **measured**, same conditions |
| Historical TRIDENT-512 cache rate (Virchow2, 12.08 M tiles in ~31 h) | ≈ 108 tiles/s | measured earlier (normal load) |
| ⇒ planning read rate for 256 px tiles (63.4 × 108 / 25.6, capped by GPU) | **200 tiles/s** full / dual, **250 tiles/s** pruned-only | [I] |
| Tile forecaster / distillation (20 epochs) | 46 h / 15 h | [I] from Virchow2 46 h / 9.4 h and CONCH 19.2 h |
| WSI forecaster / distillation | 4 h / 20 h | [I] from TITAN 52 slides/s / 1.78 slides/s × 4× tiles, 12 layers |
| GPU-side ViT-g/16 tile throughput (full, pruned keep 0.15, dual), LongNet s/slide at 2k/16k tiles, peak memory | **pending** | `smoke_gpu_approved.py` is approved and ready but not yet run. The GPU was held by another session's `vbraf_conch` job (`gpu_job.py`, CONCH cache, ~10/136 slides after 33 min). Run: `EAF_WSI_ROOT=$EAF_WSI_ROOT python /tmp/claude_gigapath/smoke_gpu_approved.py` (≤ 5 min, ≤ 10 GB, lock kept, exits if util > 10%) |

Sensitivity: if reads stay at the loaded rate (63 tiles/s), every read-bound step (S1, S4, S8, TCGA) takes **3.2×** longer.
The GPU-side rate only matters if it falls below 200 tiles/s (estimated ceiling ≈ 330 tiles/s for the full ViT-g/16 at
fp16; ≈ 270 tiles/s for the dual full + pruned pass).

### 7.2 Ordered steps (copy-paste; run from the repo root in `eaf_env`)

Common shell setup (every step):
```bash
cd /path/to/EAF && conda activate eaf_env
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI          # runtime root on hal
export GP=$EAF_WSI_ROOT/datasets/pretraining/histai_eaf_wsi_v1/processed/gigapath_2x2
export HMAN=$EAF_WSI_ROOT/datasets/pretraining/histai_eaf_wsi_v1/manifests/conch_v15_complete_v1
export TILE_FULL=$EAF_WSI_ROOT/caches/tile_eaf/histai_eaf_wsi_v1/provgigapath_2x2
export EXP_T=$EAF_WSI_ROOT/caches/experiments/tile_joint_source_keep_gigapath/src02_keep15/seed_42
export WSI_TEACHER=$EAF_WSI_ROOT/caches/wsi_eaf/histai_core_v1/provgigapath_2x2__prov_gigapath
job() { local name=$1; shift; python scripts/ops/gpu_job.py --name "$name" \
        --out-dir "$EAF_WSI_ROOT/results/gpu_jobs/${name}_$(date -u +%Y%m%dT%H%M%SZ)" -- "$@"; }
COHORTS="HISTAI-breast HISTAI-colorectal-b1 HISTAI-colorectal-b2 HISTAI-gastrointestinal HISTAI-hematologic HISTAI-skin-b1 HISTAI-thorax"
```
`gpu_job.py` takes the exclusive GPU lock, records wall time, peak VRAM and exit code, and refuses to start while another
project GPU job runs. Every step below is **resumable by re-running the same command**: tile and slide caches skip
valid per-slide files, and the trainers take `--resume`.

**P0 — prerequisites (CPU only; needs approval).**
```bash
# (a) THUNDER checkpoint path for --model-name provgigapath (symlink to the pinned HF blob; NOT yet approved)
python -c "from src.models.gigapath_tile import ensure_thunder_checkpoint as e; print(e(link=True))"
# (b) HISTAI 2x2 coords + derived manifest (5,495 slides, 48.3 M tiles; coords files only)
python scripts/features/make_gigapath_coords.py --manifest $HMAN/slides.csv --output-dir $GP
python - <<'PY'   # per-cohort manifests, so caches land in <root>/<cohort>/ like the CONCH chain
import os, pandas as pd
m = pd.read_csv(os.path.expandvars("$GP/manifest_2x2.csv"))
for c, g in m.groupby("cohort"): g.to_csv(os.path.expandvars(f"$GP/manifest_2x2_{c}.csv"), index=False)
PY
# (c) downstream cohorts: same tool on the coords registry used for that cohort's conch_v15 cache
#     (CSV slide_id,path), e.g. for CPTAC:
python scripts/features/make_gigapath_coords.py --coords-registry <cptac coords_registry.csv> \
    --output-dir $EAF_WSI_ROOT/datasets/downstream/wsi_level/cptac_v1/processed/gigapath_2x2
```

**S1 — HISTAI full GigaPath tile cache** (teacher targets + WSI-teacher input; reusable, no experiment id).
```bash
for c in $COHORTS; do
  job gp_s1_tile_full_${c} python scripts/eaf.py cache tile --data-root $EAF_WSI_ROOT --manifest $GP/manifest_2x2_${c}.csv \
      --encoder provgigapath --patch-size 256 --stride 256 --input-mag 20 --input-mpp 0.5 --early-layer 2 \
      --dataset histai --batch-size 64 --num-workers 16 --output-dir $TILE_FULL/$c --profile-json $TILE_FULL/$c/profile.json
done
python scripts/eaf.py cache index-tile --data-root $EAF_WSI_ROOT --slides $GP/manifest_2x2.csv \
    --cache-root $TILE_FULL --output $GP/tile_cache_index_provgigapath.csv
```

**S2 — Tile-EAF forecaster** — flip `tile_forecaster_gigapath` → `status = "ready"` (commit the registry).
```bash
job gp_s2_tile_forecaster python scripts/training/train_tile_eaf.py \
    --experiment-id tile_forecaster_gigapath --variant-id src02 --model-name provgigapath \
    --manifest $GP/manifest_2x2.csv --data-root $EAF_WSI_ROOT --target-cache-index $GP/tile_cache_index_provgigapath.csv \
    --default-patch-size 256 --source-layer 2 --seed 42
# resume: add --resume $EAF_WSI_ROOT/checkpoints/tile_eaf/forecaster/tile_forecaster_gigapath/src02/seed_42/latest.pt
```

**S3 — Tile distillation keep 0.15** — flip `tile_joint_source_keep_gigapath` → ready.
```bash
job gp_s3_tile_distill python scripts/training/distill_tile_encoder.py \
    --experiment-id tile_joint_source_keep_gigapath --variant-id src02_keep15 --model-name provgigapath \
    --manifest $GP/manifest_2x2.csv --data-root $EAF_WSI_ROOT \
    --forecaster-ckpt $EAF_WSI_ROOT/checkpoints/tile_eaf/forecaster/tile_forecaster_gigapath/src02/seed_42/best.pt \
    --target-cache-index $GP/tile_cache_index_provgigapath.csv --prune-layer 2 --keep-ratio 0.15 \
    --default-patch-size 256 --seed 42
# resume: add --resume $EAF_WSI_ROOT/checkpoints/tile_eaf/distillation/tile_joint_source_keep_gigapath/src02_keep15/seed_42/latest.pt
```

**S4 — HISTAI pruned tile cache** (WSI student input).
```bash
TD=$EAF_WSI_ROOT/checkpoints/tile_eaf/distillation/tile_joint_source_keep_gigapath/src02_keep15/seed_42/best.pt
for c in $COHORTS; do
  job gp_s4_tile_pruned_${c} python scripts/eaf.py cache tile --data-root $EAF_WSI_ROOT --manifest $GP/manifest_2x2_${c}.csv \
      --pruned-adapter-ckpt $TD --thunder-model-name provgigapath --patch-size 256 --stride 256 --input-mag 20 \
      --input-mpp 0.5 --early-layer 2 --dataset histai --batch-size 64 --num-workers 16 --output-dir $EXP_T/tile_pruned/$c
done
```

**S5 — WSI caches** (full teacher; student source with hidden layer 1).
```bash
for c in $COHORTS; do
  job gp_s5a_wsi_teacher_${c} python scripts/features/cache_wsi_teacher_gigapath.py \
      --tile-cache-dir $TILE_FULL/$c --output-dir $WSI_TEACHER/$c
  job gp_s5b_wsi_source_${c} python scripts/features/cache_wsi_teacher_gigapath.py \
      --tile-cache-dir $EXP_T/tile_pruned/$c --output-dir $EXP_T/wsi_source/$c --hidden-layer 1
done
```

**S6 — WSI-EAF forecaster** — flip `wsi_forecaster_gigapath` → ready.
```bash
job gp_s6_wsi_forecaster python scripts/training/train_wsi_eaf.py \
    --experiment-id wsi_forecaster_gigapath --variant-id src01 \
    --tile-input-root $EXP_T/tile_pruned --source-wsi-root $EXP_T/wsi_source --teacher-wsi-root $WSI_TEACHER \
    --input-source titan_hidden --titan-hidden-layer 1 --architecture dense \
    --tile-encoder provgigapath --wsi-encoder prov_gigapath --seed 42
# resume: add --resume (reloads <checkpoint_dir>/latest_<run>.pt)
```

**S7 — WSI distillation keep 0.15** — flip `wsi_joint_source_keep_gigapath` → ready.
```bash
job gp_s7_wsi_distill python scripts/training/distill_wsi_gigapath.py \
    --experiment-id wsi_joint_source_keep_gigapath --variant-id src01_keep15 \
    --tile-input-root $EXP_T/tile_pruned --teacher-wsi-root $WSI_TEACHER \
    --forecaster-checkpoint $EAF_WSI_ROOT/checkpoints/wsi_eaf/forecaster/wsi_forecaster_gigapath/src01/seed_42/best.pt \
    --keep-ratio 0.15 --seed 42
# resume: add --resume (reloads <checkpoint_dir>/latest.pt)
```

**S8 — downstream caches, reduced scope** (CPTAC, BRACS, MUT-HET-RCC, UCLA-lung, SURGEN, Valentino) — flip
`wsi_eval_downstream_gigapath` → ready only for the evaluation itself.
```bash
WD=$EAF_WSI_ROOT/checkpoints/wsi_eaf/distillation/wsi_joint_source_keep_gigapath/src01_keep15/seed_42/best.pt
for key in cptac_v1 bracs_v1 mut_het_rcc_v1 ucla_lung_v1 surgen_v1 valentino_v1; do
  CO=$EAF_WSI_ROOT/datasets/downstream/wsi_level/$key/processed/gigapath_2x2      # from P0(c)
  T=$EAF_WSI_ROOT/caches/tile_eaf/$key
  # one WSI read -> FF (full) + EE (Tile-EAF pruned) tile caches
  job gp_s8a_dual_${key} python scripts/features/cache_tile_dual.py --slides <$key slides.csv> \
      --coords-registry $CO/coords_registry.csv --pruned-adapter-ckpt $TD \
      --full-dir $T/provgigapath_2x2 --pruned-dir $T/provgigapath_2x2__pruned_src02_keep15 \
      --patch-size 256 --stride 256 --dataset $key --batch-size 64 --num-workers 16
  # slide embeddings: FF = full tile + full GigaPath; EE = pruned tile + WSI-EAF GigaPath
  job gp_s8b_ff_${key} python scripts/features/cache_wsi_teacher_gigapath.py \
      --tile-cache-dir $T/provgigapath_2x2 --output-dir $EAF_WSI_ROOT/caches/wsi_eaf/$key/provgigapath_2x2__prov_gigapath
  job gp_s8c_ee_${key} python scripts/features/cache_wsi_teacher_gigapath.py --eaf-checkpoint $WD \
      --tile-cache-dir $T/provgigapath_2x2__pruned_src02_keep15 \
      --output-dir $EAF_WSI_ROOT/caches/wsi_eaf/$key/provgigapath_eaf_src02k15_src01k15
done
```
Cohort-structured datasets (CPTAC: one sub-directory per cohort) need the loop body once per `<cohort>` sub-directory,
mirroring their `conch_v15` layout. Evaluation (CPU heads) then needs two representation entries (`gigapath_full`,
`gigapath_eaf`) in `configs/registry/representations.toml` / `external_benchmark.toml` / `pathobench_panel.toml`
pointing at the two `caches/wsi_eaf/<key>/...` sub-directories. These files belong to other work and are not edited here.

**S9 — THUNDER at keep 0.15** — flip `tile_eval_thunder_gigapath` → ready.
```bash
job gp_s9_thunder python scripts/evaluation/evaluate_tile_thunder.py \
    --experiment-id tile_eval_thunder_gigapath --variant-id final \
    --base-data-folder $THUNDER_BASE_DATA_FOLDER --pruned-checkpoint $TD --model-name provgigapath
```


### 7.3 Time budget, disk, outputs (one A100-40GB, steps run serially)

| Step | Registry to flip → ready | GPU-h | Cum. days | Disk | Resume from | Expected outputs |
|---|---|---|---|---|---|---|
| P0 prerequisites (CPU) | – (needs approval of the THUNDER symlink) | 0 | 0 | < 5 GB | re-run | `$GP/{coords_registry.csv, manifest_2x2.csv, manifest_2x2_<cohort>.csv, *_patches.npyd}`; `$THUNDER_BASE_DATA_FOLDER/pretrained_ckpts/provgigapath/pytorch_model.bin` (symlink) |
| S1 HISTAI full tile cache (48.3 M) | – (reusable teacher cache) | 67 | 2.8 | 170 GB | re-run (skips valid slides) | `$TILE_FULL/<cohort>/<slide>.npyd`, `manifest.csv`, `$GP/tile_cache_index_provgigapath.csv` |
| S2 Tile forecaster | `tile_forecaster_gigapath` | 46 | 4.7 | < 1 GB | `--resume …/latest.pt` | `checkpoints/tile_eaf/forecaster/tile_forecaster_gigapath/src02/seed_42/{best,latest}.pt`, `results/…/{run,summary,history}.json` |
| S3 Tile distillation | `tile_joint_source_keep_gigapath` | 15 | 5.3 | < 1 GB | `--resume …/latest.pt` | `checkpoints/tile_eaf/distillation/tile_joint_source_keep_gigapath/src02_keep15/seed_42/{best,latest}.pt` |
| S4 HISTAI pruned tile cache | – (derived cache of S3) | 54 | 7.6 | 170 GB | re-run | `$EXP_T/tile_pruned/<cohort>/` |
| S5 WSI teacher + source | – | 3 | 7.7 | ~86 GB | re-run (skips complete) | `$WSI_TEACHER/<cohort>/` (slide_embedding, mass_share, dilated_effective); `$EXP_T/wsi_source/<cohort>/` (+ hidden_layer_001) |
| S6 WSI forecaster | `wsi_forecaster_gigapath` | 4 | 7.9 | < 1 GB | `--resume` | `checkpoints/wsi_eaf/forecaster/wsi_forecaster_gigapath/src01/seed_42/best.pt` |
| S7 WSI distillation | `wsi_joint_source_keep_gigapath` | 20 | 8.7 | < 1 GB | `--resume` | `checkpoints/wsi_eaf/distillation/wsi_joint_source_keep_gigapath/src01_keep15/seed_42/{best,latest}.pt` |
| S8 downstream dual FF + EE tile caches (CPTAC 23.3 M + BRACS 8.0 + MUT-HET-RCC 16.2 + UCLA 0.07 + SURGEN 8.0 + Valentino 0.24 = 55.8 M tiles; one read) | `wsi_eval_downstream_gigapath` (for evaluation) | 78 | 11.9 | 387 GB | re-run (per-arm resume) | `caches/tile_eaf/<key>/provgigapath_2x2{,__pruned_src02_keep15}/` |
| S8b/c slide embeddings FF + EE (5,753 slides) | idem | 4 | 12.1 | ~5 GB | re-run | `caches/wsi_eaf/<key>/provgigapath_2x2__prov_gigapath/`, `caches/wsi_eaf/<key>/provgigapath_eaf_src02k15_src01k15/` (+ `kept_index`) |
| S9 THUNDER keep 0.15 | `tile_eval_thunder_gigapath` | 4 | 12.3 | ~20 GB | re-run | `results/tile_eaf/evaluation/tile_eval_thunder_gigapath/final/seed_42/{results.csv,summary.json}` |
| **Total, reduced scope** | | **≈ 294 GPU-h** | **≈ 12.3 days** | **≈ 840 GB** | | |
| *Deferred:* TCGA dual caches (83.8 M tiles) + 6,335 slide embeddings | `wsi_eval_downstream_gigapath` | ≈ 120 | +5.0 | ≈ 580 GB | | needed by `tcga_wsi_v1` **and** by the TCGA training side of `external_v1_paper` |

Versus §6 (≈ 570 GPU-h, all benchmarks, two-pass downstream caches), the reduced scope plus the single-pass cache
saves ≈ 276 GPU-h. Extra seeds 43/44 (S2, S3, S6, S7) add ≈ 170 GPU-h.
