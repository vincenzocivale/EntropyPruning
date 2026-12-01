# PRISM2 on Virchow2 Full vs Tile-EAF (R15, reduced protocol)

Frozen PRISM2 slide encoder (`paige-ai/Prism2` @450352d, shard 1/4 only) fed with Virchow2 CLS tokens from the Full
encoder and from the frozen Tile-EAF student (`src02_keep15` + forecaster). No PRISM2 fine-tuning in this step.
Reduced protocol only (Vincenzo, 2026-10-30): PathoBench panel + `pathobench_extension_v1` (cptac_ext, surgen,
valentino, valentino_braf). TCGA and CPTAC (TCGA -> CPTAC external) are TITAN-only.

## Slide encoder (`src/models/wsi/prism2_encoder.py`)
- Loads `image_resampler.*` from shard 1 (`strict=True`); `img_projection` and the Phi-3 decoder are not loaded. No flash-attn,
  no transformers needed.
- Base embedding = `Prism2Model.get_base_embedding` = `image_resampler(tiles, mask)['contrastive'][:, 0]`, 2560-d:
  1 xattn block (256 latents <- tiles, GQA 20 heads / 10 kv heads) + `ff`, 6 latent-only blocks (MHSA 20 heads + `ff`),
  `latent_norm`, then the 1-query xattn pooler `cls_pooler` (`h = o_proj(xattn)`, `LayerNorm(h + mlp(h))`).
- `flash_attn_varlen_func` -> exact SDPA (keys padded per slide + key mask; no mask when all lengths are equal, as in the
  exporter's one-slide-per-forward). Tested against a pure-torch varlen reference and against Paige's own
  `modeling_prism2.py` (flash_attn stubbed with that reference): `tests/models/test_prism2_encoder.py`.

## Tiles (`scripts/features/make_prism2_coords.py`)
The model card requires Virchow2 CLS only, 224 px, 0.5 mpp, foreground tiles, and prescribes no grid or segmentation. We keep
the TRIDENT tissue mask used by every other arm and lay a 224 px lattice over the TRIDENT 512 px @ 20x tissue tiles
(lattice step `S * 224 / 512` level-0 px, origin = minimum TRIDENT corner; a cell is kept when its centre lies in a TRIDENT
tissue tile; ~5.2 cells per TRIDENT tile). Tiles are read from the coarsest pyramid level with downsample <= footprint/224,
bicubic to 224 (`--level0` for level 0).
Deviations: (1) a cell of a partly-background TRIDENT tile can be mostly background; (2) on the cohorts that TRIDENT buckets
as 80x (Valentino, Valentino-BRAF, SURGEN: real 0.111 um/px, `S = 2048`) the 20x window is 0.445 um/px, so a PRISM2 tile
there is 0.445 um/px instead of 0.5 (-11%, the same convention as the TITAN caches on those cohorts); (3) border cells may
extend past the image.

## Pipeline
1. CPU: `python scripts/features/make_prism2_coords.py --cache-key <key>` (writes `_coords/`, `coords_registry.csv`, `slides.csv`).
2. GPU, per cache key: `scripts/features/cache_prism2_virchow2.py --cache-key <key>` = `cache_tile_dual.py` (one WSI read, Full and
   Tile-EAF forwards, per-slide per-arm resume, `manifest.csv`) + the pairing audit (`pairing_audit.json`).
   Always launch it through this script: the pruned cache_id depends on the checkpoint path (frozen symlink).
   Output: `caches/tile_eaf/<key>/virchow2@224px_0.5mpp/` and `.../virchow2__pruned_src02_keep15@224px_0.5mpp/`.
3. GPU: `scripts/features/export_prism2_embeddings.py --cache-key <key>` -> `caches/wsi_eaf/<key>/prism2__virchow2_full/` and
   `.../prism2__virchow2_eaf_src02_keep15/` (`eaf.wsi.fm_output.v1`, float32 2560-d, flat, resume-safe).
4. Evaluate (Full in the Full slot, Tile-EAF in the EAF slot; D = `$EAF_WSI_ROOT/caches/wsi_eaf`, F = `prism2__virchow2_full`,
   E = `prism2__virchow2_eaf_src02_keep15`):
```
evaluate_pathobench_panel.py \
  --cache-override-full bracs=$D/bracs_v1/$F --cache-override-eaf bracs=$D/bracs_v1/$E \
  --cache-override-full mut_het_rcc=$D/mut_het_rcc_v1/$F --cache-override-eaf mut_het_rcc=$D/mut_het_rcc_v1/$E \
  --cache-override-full ucla_lung=$D/ucla_lung_v1/$F --cache-override-eaf ucla_lung=$D/ucla_lung_v1/$E \
  --cache-override-full valentino=$D/valentino_v1/$F --cache-override-eaf valentino=$D/valentino_v1/$E \
  --cache-override-full surgen_sr386=$D/surgen_v1/$F --cache-override-eaf surgen_sr386=$D/surgen_v1/$E
evaluate_pathobench_extension.py --group <valentino_surv|valentino_braf|surgen|cptac_ext> \
  --cache-override-full <dataset>=$D/<key>/$F --cache-override-eaf <dataset>=$D/<key>/$E   # one pair per dataset of the group
  # datasets: valentino, valentino_braf, surgen_sr386, cptac_{ccrcc,gbm,hnsc,ov,pda,ucec} (all six: key cptac_v1_ext)
```

## Estimates (CPU counts, 2026-10-30; GPU numbers are theory, to be replaced by the pilot)
Slides = the slides of each cohort's `conch_v15` tile cache (= TRIDENT patch files).

| cache key | slides | tiles 224 px | median / max per slide |
|---|---|---|---|
| bracs_v1 | 547 | 10,456,296 | 18,240 / 44,146 |
| mut_het_rcc_v1 | 1307 | 21,120,508 | 15,458 / 46,549 |
| ucla_lung_v1 | 112 | 88,788 | 653 / 3,042 |
| valentino_v1 | 177 | 318,402 | 2,032 / 5,148 |
| valentino_braf_v1 | 136 | 4,665,199 | 38,582 / 81,361 |
| surgen_v1 | 385 | 10,472,998 | 26,687 / 51,480 |
| cptac_v1_ext | 1243 | 7,838,367 | 4,366 / 31,754 |
| **total** | **3907** | **54,960,558** | |

- Disk: 2 arms x (1280 x 2 B CLS + 512 B `final_attention` schema placeholder + 16 B coords) = ~6.2 KB/tile, i.e. ~340 GB
  (~280 GB without the placeholder; the pruned arm's constant placeholder compresses). Slide embeddings: 3907 x 2 x 10 KB = ~80 MB.
- GPU (A100, Virchow2 ViT-H/14, 261 tokens at 224, ~335 GFLOP per tile): Full ~420 tiles/s at ~45% of bf16 peak; Tile-EAF
  (3 blocks full, 29 blocks on ~15% of tokens) ~0.24 of that cost; dual ~340 tiles/s => compute floor ~45 A100-h. WSI reads
  decide: at the 200 tiles/s read rate noted in the backlog it is ~76 h, at 63 tiles/s ~240 h. The roadmap's "~1 day" needs
  ~640 tiles/s. BRACS + MUT-HET-RCC are 57% of the tiles. The 50-slide pilot measures `tiles_per_second` per cohort
  (`manifest.csv`, column `tiles_per_second`).
- The dual script autocasts fp16 (same as every other tile cache); PRISM2 itself runs bf16 on GPU.

## Launch (project lead, per job; GPU only with Vincenzo's ok)
Common prefix of the command: `source $(conda info --base)/etc/profile.d/conda.sh && conda activate eaf_env && export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI`.
```
# CPU, no GPU lock needed (run first, all 7 keys, a few minutes each)
launch eaf hal - /data2/home/vcivale/projects/imaging/EAF_wt_prism2 "<prefix> && for k in bracs_v1 mut_het_rcc_v1 ucla_lung_v1 valentino_v1 valentino_braf_v1 surgen_v1 cptac_v1_ext; do python scripts/features/make_prism2_coords.py --cache-key \$k || exit 1; done"
# 50-slide timing pilot (cptac_ext, ~0.2 M tiles; output is a valid prefix of the full cache and is resumed, not redone)
launch eaf hal 0 /data2/home/vcivale/projects/imaging/EAF_wt_prism2 "<prefix> && python scripts/ops/gpu_job.py --name prism2_pilot_cptac --out-dir \$EAF_WSI_ROOT/results/gpu_jobs/prism2_pilot_cptac -- python scripts/features/cache_prism2_virchow2.py --cache-key cptac_v1_ext --max-slides 50"
# same on a second scanner family (80x-bucketed CZI/TIFF): --cache-key valentino_v1 --max-slides 50
# full extraction, one job per key (small first; mut_het_rcc_v1 and bracs_v1 last)
launch eaf hal 0 /data2/home/vcivale/projects/imaging/EAF_wt_prism2 "<prefix> && python scripts/ops/gpu_job.py --name prism2_cache_<key> --out-dir \$EAF_WSI_ROOT/results/gpu_jobs/prism2_cache_<key> -- python scripts/features/cache_prism2_virchow2.py --cache-key <key>"
# slide embeddings (minutes per key, after its cache)
launch eaf hal 0 /data2/home/vcivale/projects/imaging/EAF_wt_prism2 "<prefix> && python scripts/ops/gpu_job.py --name prism2_emb_<key> --out-dir \$EAF_WSI_ROOT/results/gpu_jobs/prism2_emb_<key> -- python scripts/features/export_prism2_embeddings.py --cache-key <key>"
```
Pilot smoke (CPU, 2 UCLA slides x 6 tiles, real Virchow2 + Tile-EAF + PRISM2 weights) ran end to end on 2026-10-30.
git remote -v; grep -n -i "push" README.md AGENTS.md CLAUDE.md | head -5
git add docs/prism2.md configs/registry/prism2 scripts/features/make_prism2_coords.py scripts/features/select_histai_lora_slides.py scripts/features/export_prism2_embeddings.py scripts/training/distill_prism2_lora.py src/models/wsi/prism2_lora.py tests/models/test_prism2_lora.py
git status --short
export CUDA_VISIBLE_DEVICES=
for f in scripts/features/export_prism2_embeddings.py scripts/training/distill_prism2_lora.py scripts/features/select_histai_lora_slides.py scripts/features/make_prism2_coords.py; do python $f --help >/dev/null 2>&1 && echo "help ok $f" || echo "HELP FAIL $f"; done
python -m pytest tests/models/test_prism2_lora.py tests/wsi_pipeline/test_prism2_cache.py tests/test_no_hardcoded_roots.py tests/test_docs_config_consistency.py -q 2>&1 | tail -4

## LoRA distillation (branch `mission/prism2-lora`, R15 rule / R66)
Label-free LoRA on the PRISM2 slide encoder, Tile-EAF Virchow2 tiles -> Full PRISM2 base embedding, trained on ~1,000 HISTAI
training slides (never an evaluation cohort). Prefix as above.
- Slides: `scripts/features/select_histai_lora_slides.py` (WSI-EAF `train` split = `assign_case_splits`, seed 17, 0.70/0.15/0.15,
  case = `<subset>__case_N`; 1,000 slides proportional over the 7 subsets, seed 42) -> `$EAF_WSI_ROOT/scratch/prism2_lora/histai_lora_slides.csv`
  (copy: `configs/registry/prism2/histai_lora_slides.csv`).
- Grids (CPU, 20 s): `make_prism2_coords.py --cache-key prism2_histai_lora --slide-list <csv>`; 11,316,632 tiles
  (median 6,872, max 59,036 per slide). GPU cache: `cache_prism2_virchow2.py --cache-key prism2_histai_lora` (unchanged).
- Training: `scripts/training/distill_prism2_lora.py` (LoRA r8/alpha32/dropout 0.05 on q,k,v,o of the perceiver cross-attention,
  the 6 latent layers and the pooler cross-attention: `src/models/wsi/prism2_lora.py`, 1,269,760 trainable parameters;
  loss 1 - cosine; 10 epochs, lr 1e-4, patience 6, seed 42; epoch 0 = frozen PRISM2 validation cosine).
- Export: `export_prism2_embeddings.py --cache-key <key> --lora-ckpt <best.pt>` -> `caches/wsi_eaf/<key>/prism2lora__virchow2_eaf_src02_keep15`.

## LoRA distillation (branch `mission/prism2-lora`, R15 rule / R66)
Label-free LoRA on the PRISM2 slide encoder, Tile-EAF Virchow2 tiles -> Full PRISM2 base embedding, trained on ~1,000 HISTAI
training slides (never an evaluation cohort). Prefix as above.
- Slides: `scripts/features/select_histai_lora_slides.py` (WSI-EAF `train` split = `assign_case_splits`, seed 17, 0.70/0.15/0.15,
  case = `<subset>__case_N`; 1,000 slides proportional over the 7 subsets, seed 42) -> `$EAF_WSI_ROOT/scratch/prism2_lora/histai_lora_slides.csv`
  (copy: `configs/registry/prism2/histai_lora_slides.csv`).
- Grids (CPU, 20 s): `make_prism2_coords.py --cache-key prism2_histai_lora --slide-list <csv>`; 11,316,632 tiles
  (median 6,872, max 59,036 per slide). GPU cache: `cache_prism2_virchow2.py --cache-key prism2_histai_lora` (unchanged).
- Training: `scripts/training/distill_prism2_lora.py` (LoRA r8/alpha32/dropout 0.05 on q,k,v,o of the perceiver cross-attention,
  the 6 latent layers and the pooler cross-attention: `src/models/wsi/prism2_lora.py`, 1,269,760 trainable parameters;
  loss 1 - cosine; 10 epochs, lr 1e-4, patience 6, seed 42; epoch 0 = frozen PRISM2 validation cosine).
- Export: `export_prism2_embeddings.py --cache-key <key> --lora-ckpt <best.pt>` -> `caches/wsi_eaf/<key>/prism2lora__virchow2_eaf_src02_keep15`.
