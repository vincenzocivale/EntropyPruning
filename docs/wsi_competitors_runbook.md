# WSI competitors runbook: GigaPath-Flash, AHDMIL, LRMIL (+ Flash-EAF chain, AHDMIL+EAF)

Prepared on 2026-10-22. **No GPU process has been started.** Every GPU stage is blocked by two guards and waits for the user's authorisation:
- `COMP_GPU_AUTHORISED=1`;
- the EAF GPU lock (`scripts/ops/wait_gpu_free.py` → `scripts/ops/gpu_job.py`).

The registry entries are `blocked`.

## Sintesi (IT)

**Stato di prontezza**

| Competitor | Stato | Cosa manca |
|---|---|---|
| **GigaPath-Flash** | Pronto | I pesi sono già nella cache HF di hal (snapshot `685a3c8`, scaricati il 2026-10-09), quindi non serve nessuna azione utente. Codice al commit `55431e0` (Apache-2.0). Gira in `eaf_env` in sola lettura. Smoke test su CPU superato con i pesi reali: il tile encoder è un ViT-S da 21.7 M parametri, lo slide encoder è caricato con 0 chiavi mancanti e la LongNet ha 21.5 M parametri. |
| **AHDMIL** | Pronto per C16, NSCLC e BRCA | Codice al commit `2f38354`, più HDMIL al commit `ef3d468` per lo step DMIN. Licenza GPLv3 solo non commerciale, senza file LICENSE: uso solo di ricerca, codice non copiato nel repo EAF. Env `comp_ahdmil`. Smoke test su CPU superato su 32 tile reali di C16: ResNet50 → crop 1.25× → DB-LIPN → DMIN. |
| **LRMIL** | Pronto, bloccato da CONCH v1 | Codice al commit `66ea1c5` (Apache-2.0). Env `comp_lrmil`. Smoke test su CPU superato con un ViT-B/16 random come sostituto. **Bloccante**: i pesi **CONCH v1** (MahmoodLab/CONCH, gated) devono essere richiesti dall'utente. |

**Dataset**
- **TCGA-RCC non c'è.** Su hal ci sono KICH 30/121, KIRC 2/519 e KIRP 62/300 vetrini DX.
- Mancano circa 850 vetrini, pari a ~0.9 TB, da scaricare da GDC (open access).
- NSCLC (1053 vetrini), BRCA IDC/ILC (1017) e C16 (399) sono completi.

**Fatti importanti dai paper**
- GigaPath-Flash **non** valuta TCGA né C16: usa solo PANDA ed EBRAINS, con split custom.
- Applichiamo quindi la *loro* ricetta slide-level (`run_panda_flash.sh`) ai nostri 4 task.
- LRMIL non usa C16. Lo eseguiamo sui 3 task TCGA; C16 è opzionale.

**Ore GPU** (A100 di hal, letture a 200 tile/s)

| Voce | GPU-h |
|---|---|
| Flash | ≈ 75 |
| AHDMIL | ≈ 120 |
| LRMIL | ≈ 180 (≈ 285 con 20 epoche di KD) |
| **Totale protocolli nativi** | **≈ 375** |
| Catena Flash+EAF | ≈ 210 in più |
| AHDMIL+EAF | ≈ 5 in più |

Se le letture restano a 63 tile/s (il valore misurato sotto carico), le fasi limitate dalla lettura costano 3.2× di più.

**Azioni per l'utente**
1. Richiedere l'accesso a CONCH v1 su HF, poi impostare `CONCH_V1_CKPT`.
2. Approvare il download GDC di TCGA-KIRC, KICH e KIRP (~0.9 TB).
3. Autorizzare la GPU e poi lanciare `COMP_GPU_AUTHORISED=1 bash run_competitor.sh <name> <task>`.
4. Le 5 voci sono già state aggiunte in coda a `configs/experiments/registry.toml`, tutte `blocked`, dopo il controllo dell'mtime. Il file non è committato: serve il commit del proprietario.

---

## 0. Layout, environments, guards

| Item | Path / value |
|---|---|
| Upstream clones (research use, pinned) | `/data2/home/vcivale/projects/imaging/competitors/{prov-gigapath@55431e04, AHDMIL@2f383543, HDMIL@ef3d4681, LRMIL@66ea1c5a}` |
| Our glue (all launch scripts) | `/data2/home/vcivale/projects/imaging/competitors/eaf_glue/` (`common/`, `ahdmil/`, `lrmil/`, `gpflash/`, `run_competitor.sh`, `registry_append.toml`) |
| Task tables, tiles, features (big) | `$EAF_WSI_ROOT/caches/competitors/{tasks,tiles,ahdmil_data,lrmil,gpflash}` |
| Results, job records, timing | `$EAF_WSI_ROOT/results/competitors/<name>/<task>/…`, `…/<name>/gpu_jobs/<job>_<ts>/job_record.json` |
| Envs | `comp_ahdmil` (py3.10, torch 2.5.1+cu124, timm 0.9.16, smooth-topk, openslide). `comp_lrmil` (same + `conch` from mahmoodlab/CONCH git). **Flash uses `eaf_env` read-only**: it already has `gigapath` from the same commit `55431e0` and EAF's exact `flash_attn` stand-in (`src/models/wsi/gigapath_longnet.py`). A separate env would duplicate it, and `eaf_env` is not modified. |
| Upstream edits | AHDMIL/HDMIL: only the hard-coded data roots → `os.environ['AHDMIL_DATA']` (`eaf_glue/ahdmil/patch_paths.sh`; diffs saved as `upstream_*.patch`). LRMIL and prov-gigapath: none. |
| Guards | `gpu_run` (in `common/env.sh`) refuses unless `COMP_GPU_AUTHORISED=1`, then `wait_gpu_free.py 30 20000` → `gpu_job.py --name comp_<c>_<job>`. Every GPU script also exits unless `EAF_GPU_LOCK_HELD=1`, which `gpu_job.py` sets. CPU stages run with `nice 19`, 2 threads and `CUDA_VISIBLE_DEVICES=`. `HF_HUB_OFFLINE=1`, so nothing gated can be fetched. |

**One command per competitor.** Stages run in order: `tasks tile feats train timing collect`. Any subset can be given.

```bash
cd /data2/home/vcivale/projects/imaging/competitors/eaf_glue
export COMP_GPU_AUTHORISED=1                      # only after the user authorises GPU use
bash run_competitor.sh gpflash all                # c16 nsclc brca rcc
bash run_competitor.sh ahdmil  all
CONCH_V1_CKPT=/path/to/conch_v1/pytorch_model.bin bash run_competitor.sh lrmil nsclc   # then brca, rcc
```

The CPU-only stages can already run now: `bash run_competitor.sh <c> <task> tasks tile`. `tasks` has been run. `tile` has only been run on one smoke slide.

### 0.1 Shared stages (CPU)
- **`common/build_tasks.py`** (already run) builds 4 tasks from data on hal, keeping only local FFPE `-DX` slides. It writes every native split format and `folds.json`, so the EAF probe can be evaluated paired on identical test sets.

| Task | Slides | Cases | Labels | Notes |
|---|---|---|---|---|
| nsclc | 1053 | 956 | LUAD 541 / LUSC 512 | Paper: 1042 WSI, 945 cases. Same label definition as EAF `tcga_wsi_v1/nsclc_subtype`. |
| brca | 1017 | 956 | IDC 811 / ILC 206 | Labels from TCGA-CDR `histological_type`. Paper: 997 WSI, after DPBAug small-sample exclusion, which is not reproduced; see risks. |
| c16 | 399 | – | 239 normal / 160 tumour | Official train/test split. |
| rcc | 94 | – | KICH 30, KIRC 2, KIRP 62 | **Incomplete.** Paper: 922 WSI (KICH ~121, KIRC ~519, KIRP ~300). |
| g1holdout | 32 | – | – | The unlabelled HISTAI slides of EAF G1 (`configs/registry/efficiency/wsi_efficiency_v1_holdout.csv`), used for timing only. |

  The split formats written for each task:
  - AHDMIL: `ahdmil/<DS>_label.csv` + `splits/10-fold-100%-label/splits_{0..9}.csv`, 10-fold Monte Carlo by case. TCGA is stratified 8:1:1. C16 uses the official test set plus a 9:1 train/val split, seeded with k.
  - LRMIL: `lrmil/lrmil.csv` with `P_ID, subtype, fold_1..5`, 5-fold stratified CV by patient (seed 42), with val = 10% of the non-test patients.
  - Flash: `gpflash/dataset.csv` + `splits/{train,val,test}_{k}.csv`, using the same 10 folds as AHDMIL.

- **`common/00_tile.sh <task>`** runs TRIDENT v0.3.0 on CPU: Otsu segmenter, then 20×/256 px non-overlapping coords. All three competitors use this grid natively. Otsu is used because it is the closest to CLAM thresholding and needs no GPU. The smoke slide (C16 `normal_108`, 2034 tiles) took 23 s on CPU. Full run: ≈ 2500 slides × ~20–40 s ≈ 15–30 CPU-h at 2 workers, with no GPU.

## 1. GigaPath-Flash (label-free efficiency baseline)

**Paper and code**
- Paper: arXiv 2607.18218.
- Code: `prov-gigapath@55431e04`, Apache-2.0.
- Weights: `prov-gigapath/prov-gigapath-flash`, HF gated with automatic approval. They are already in `$HF_HOME`, snapshot `685a3c81` (`pytorch_model.bin` 86.8 MB, `slide_encoder.pth` 86.0 MB). **No user action needed.**

**Native protocol (from the paper)**

| Item | Value |
|---|---|
| Tiles | 20×, 256 px non-overlapping (GigaPath tiling). Tile input is Resize 256 → CenterCrop 224, ImageNet norm. |
| Tile encoder | ViT-S/16 (DINOv2-small, SwiGLU, LayerScale), 22 M parameters, 384-d. Distilled label-free from the frozen GigaPath ViT-g. |
| Slide encoder | LongNet 12L/384d, 16 heads × 24, segments [1024 … 1048576], dilation [1,2,4,8,16]. |
| Slide tasks | **Only PANDA** (QWK 0.947) and **EBRAINS** (balanced accuracy 0.705), on 1 custom split each and 1 run. Downstream training is 5 epochs, last epoch kept, tile baselines use ABMIL. |
| Efficiency | 290 TFLOPs/slide (largest EBRAINS slide, 31,469 tiles) vs GigaPath 14,367 (49.5×) and TITAN 4,290 (14.8×). Measured with FlopCounterMode. **No wall-clock is reported.** Single A100. |

**Our protocol**
- No TCGA or C16 numbers exist in the paper.
- We apply the authors' own released slide-level recipe (`scripts/run_panda_flash.sh`) verbatim:
  - full fine-tune;
  - 5 epochs, `blr 2e-3`, `wd 0.05`, layer decay 0.95, feature layer 11, dropout 0.1, gradient accumulation 32, 1 warm-up epoch, cosine schedule;
  - last-epoch model, fp16.
- It runs on our 4 tasks with the **AHDMIL 10 MC folds**, which makes it paired with AHDMIL.
- Report it as "authors' recipe, our tasks". The FLOP ratio comes from their table, and the wall-clock from our harness.

**Stages**

| Stage | Script | Env | Output |
|---|---|---|---|
| tile embeddings | `gpflash/01_tile_feats.py` (fp16) | eaf_env | `caches/competitors/gpflash/<task>/h5_files/<slide>.h5` (`features` [N,384], `coords` in the 20× frame) |
| fine-tune | `gpflash/02_finetune.sh` → `run_finetune.py` (upstream `finetune/main.py` unchanged, plus EAF's exact attention kernel) | eaf_env | `results/competitors/gpflash/<task>/finetune/**/fold_k/checkpoint.pt`, `summary.csv` |
| timing | `common/timing.py --competitor gpflash` | eaf_env | `timing_*.csv` |

**Estimates (A100 40 GB, hal)**

| Item | Estimate |
|---|---|
| Tile pass | ≈ 46 M tiles at 20×/256 over the 4 tasks (TCGA ≈ 13.2 k tiles per slide, from `docs/gigapath_chain.md`; C16 measured 15.3 k per slide). Read-bound at ≈ 200 tiles/s → **≈ 64 GPU-h**. ViT-S itself runs at > 3000 tiles/s. |
| Fine-tune | ~0.15 s/slide/step → ≈ 2 h per task × 4 = **8 GPU-h** |
| Timing | **3 GPU-h** |
| **Total** | **≈ 75 GPU-h** |
| Disk | ≈ 70 GB (h5, fp32) |

On ekko (4090, 24 GB) the same applies: the LongNet at 15 k tokens in fp16 fits easily.

**Risks**
- The finetune `max_tiles` is 1 M, so it never truncates.
- The default `pat_strat` is off. Our pre-split files are patient-disjoint, so this is fine.
- The slide encoder `create_model` prints the "not found" warning for `pretrained=""` only in the smoke test.

## 2. AHDMIL (supervised oracle, low-res triage → 20×)

**Paper and code**
- Paper: arXiv 2508.05114, extension of HDMIL (CVPR 2025).
- Code: `AHDMIL@2f383543` + `HDMIL@ef3d4681`. The DMIN step-A checkpoints come from HDMIL, as the README says.
- **Licence: README says "GPLv3, non-commercial academic research only", and there is no LICENSE file.** It is cloned for research use only and never vendored into the EAF repo.

**Native protocol**

| Item | Value |
|---|---|
| Tasks | C16 (normal/tumour), TCGA-NSCLC (LUSC=0/LUAD=1), TCGA-BRCA (IDC/ILC), TCGA-RCC (KICH/KIRC/KIRP). |
| Cohort sizes (Table 2) | C16 399 WSI (224/26/129 cases train/val/test); NSCLC 1042 WSI / 945 cases (759/93/93); BRCA 997 / 938 (752/93/93); RCC 922 / 880 (708/86/86). |
| Splits | 10-fold Monte Carlo by case. TCGA 8:1:1. C16 official test set + 9:1 train/val. |
| High resolution | 20× 256 px, CLAM segmentation/tiling, CLAM **ResNet50-ImageNet truncated** (layer3 + avg-pool, 1024-d). Batch 1024. |
| Low resolution | 1.25× 16×16 crops aligned to every 20× tile (ratio 16). The LIPN / DB-LIPN is 2 MobileNetV4-conv-tiny experts. |
| Hyper-parameters | Exact README commands, see `ahdmil/02_train.sh`. DMIN lr 3e-4 (C16/BRCA/RCC) or 3e-5 (NSCLC). Degree 12 (16 for NSCLC). Retention ratio 0.6 (C16/RCC) / 0.7 (NSCLC/BRCA). LIPN_lr = DMIN_lr = 1e-5, num_moe 2. LIPN_ema 0.2 for C16, else 0. attn_ratio 0.4 / 0.1 / 0 / 0. Adam, batch 1. Up to 200 epochs, patience 20 (code). |
| Metrics | Macro-AUC, accuracy, macro-F1, Brier, as mean ± sd over 10 folds. |

Reported results:

| Task | AUC | Acc | F1 |
|---|---|---|---|
| C16 | 91.96 ± 1.29 | 89.92 | 85.23 |
| NSCLC | 96.64 ± 1.93 | 90.72 | 90.70 |
| BRCA | 90.93 ± 5.21 | 88.87 | 71.89 |
| RCC | 99.02 ± 0.61 | 93.78 | 92.61 |

Efficiency (Table 4, s/WSI, RTX 3090 + i9-14900K, model reloaded per WSI, including segmentation + tiling + feature extraction):

| Task | AHDMIL (s/WSI) | DSMIL (s/WSI) | Speed-up |
|---|---|---|---|
| C16 | 19.09 | 23.47 | 1.2× |
| NSCLC | 44.36 | 59.70 | 1.3× |
| BRCA | 27.36 | 36.48 | 1.3× |
| RCC | 26.09 | 55.04 | 2.1× |

Tiling (patch extraction) dominates their time: on NSCLC, 35.5 of 44.4 s.

**Stages**

| Stage | Script | Output |
|---|---|---|
| features + low-res crops | `ahdmil/01_features.py` (ResNet50-trunc at 256 px native, fp32, like CLAM; 1.25× crops read once per slide) | `caches/competitors/ahdmil_data/<DS>/20x/feats/ResNet50_ImageNet/<slide>.pt` [N,1024]; `<DS>/1.25x_img_pt/<slide>.pt` [N,16,16,3]. Label and split files are symlinked. |
| train A + B | `ahdmil/02_train.sh <task>`: HDMIL `run.py --model v4`, then AHDMIL `run.py --model AHDMIL --pretrain_dir <A ckpts>`. Each loops 10 folds × (train, test). | `results/competitors/ahdmil/<task>/work/{hdmil,ahdmil}/experiments/**` (ckpts, `logs/test_metrics.csv`) |
| timing | `common/timing.py --competitor ahdmil` | |
| collect | `common/collect.py` | `results/competitors/summary_{metrics,timing}.csv` |

The timing pipeline runs, per slide: 1.25× read → DB-LIPN → union keep-mask → read + ResNet50 **only on the kept 20× tiles** → DMIN.

**Estimates**

| Item | Estimate |
|---|---|
| Feature pass | 46 M tiles, read-bound → **≈ 64 GPU-h** |
| Training | ≈ 1.2 GPU-h per fold for both steps (feature-level MIL, ~60 MB features per slide) × 10 folds × 4 tasks → **≈ 48 GPU-h** |
| Timing | **≈ 5 GPU-h** |
| **Total** | **≈ 117 GPU-h** |
| Disk | ≈ 190 GB features (fp32) + 35 GB crops |

Fits on the 4090.

**Risks**
- The DPBAug small-WSI exclusion for BRCA is not specified, so we keep 1017 slides. Report this.
- Our segmentation is TRIDENT Otsu, not the CLAM code; the grid is the same.
- The CUDA call `SmoothTop1SVM(...).cuda()` is in `init_model`, so training is GPU-only.
- The README gives `--degree 16` for NSCLC while the text is contradictory; we follow the README.

## 3. LRMIL (supervised oracle, 5×-only inference)

**Paper and code**
- Paper: arXiv 2606.06864, MICCAI 2026.
- Code: `LRMIL@66ea1c5a`, Apache-2.0.

**Native protocol**

| Item | Value |
|---|---|
| Tasks | TCGA-BRCA IDC/ILC, NSCLC, RCC (3-class), BRACS-7 (molecular and survival tasks are out of scope). **No C16.** |
| Resolutions | HR 20×/256 px, LR 5×/256 px. One LR patch covers 16 HR tiles. |
| Encoders | **CONCH v1 ViT-B/16** for both: frozen HR teacher and trainable LR student of the same architecture. KD layers {0,1,11} with MSE. |
| Stage 2 | ABMIL teacher, then student with bag-KD λ 0.5, soft attention-KD λ 0.5 and hard top/bottom-k instance loss λ 0.3, k = 4. |
| Training | Adam 1e-4, early-stop patience 20. Epochs, batch size, temperatures and seeds are not reported. |
| Evaluation | 5-fold CV; accuracy / AUC. |

Reported results (Acc / AUC):

| Task | Acc | AUC |
|---|---|---|
| BRCA | 90.7 | 92.3 |
| NSCLC | 83.2 | 90.6 |
| RCC | 94.2 | 99.0 |

Efficiency is reported only as total inference time "t" (×10⁴ s, whole cohort): 4 / 10 / 11. They claim more than 10× lower time than HR MIL. No FLOPs or hardware are given.

**Repository gaps we had to fill (no upstream edits)**
- `main.py` imports `lrmil.trainer`, but no `lrmil` package exists. `eaf_glue/lrmil/make_shim.sh` builds a package of symlinks to the upstream files.
- The repo ships **no preprocessing**. `lrmil/01_teacher.py` writes the exact files the datasets read:
  - `<wsi>_aggregated.pt` with `teacher_final`, `teacher_layers{0,1,11}`, `coords_20x`, `coords_5x` and `links_5x_to_20x`, all in the 20× pixel frame as `patch_kd_loss` assumes;
  - `level1_images_concat_withcoords.pt`;
  - an optional `images_u8.npy` 5× pixel cache, used through our `lrmil/datasets.py` wrapper.
- `lrmil/03_student_feats.py` writes the per-fold student features.
- **Assumption:** the teacher features are produced through the same `StudentBackbone` forward (256 px input, CONCH mean/std).
- **Upstream leakage bug:** `train_stage1` builds one student *before* the fold loop. Fold k+1 would therefore start from fold-k weights, which have seen fold-(k+1) test patients. `02_train.sh` runs stage 1 **one process per fold**.

**Stages**

| Step | What runs | Output |
|---|---|---|
| teacher | `01_teacher.py --cache-5x` | 20×/256 teacher features + 5× geometry + 5× uint8 cache |
| `02_train.sh <task>` | `stage2_teacher`: HR ABMIL, 5 folds, writes `teacher_meta` | |
| | `stage1`: patch KD, 1 process per fold, `LRMIL_STAGE1_EPOCHS`, default 10 | |
| | `feats`: student features per fold | |
| | `stage2_student` | |
| | `eval` | `results/competitors/lrmil/<task>/inference_fold{k}.csv` |
| timing | `timing.py --competitor lrmil` | 5× grid → read 5× patches → student ViT-B → student MIL. 20× is never read. |

**Estimates (3 TCGA tasks, ~3.1 k slides)**

| Item | Estimate |
|---|---|
| Teacher pass | ≈ 40 M tiles + 5× cache → **≈ 64 GPU-h** (read-bound) |
| Teacher MIL | **≈ 3 GPU-h** |
| Stage-1 KD | ≈ 1 M 5× patches per epoch per fold at ~400 img/s (ViT-B forward+backward) ≈ 0.7 h × 10 epochs × 5 folds × 3 tasks → **≈ 105 GPU-h** (≈ 210 at 20 epochs) |
| Student features | **≈ 3 GPU-h** |
| Student MIL | **≈ 3 GPU-h** |
| Timing | **≈ 2 GPU-h** |
| **Total** | **≈ 180 GPU-h** (≈ 285 at 20 KD epochs) |
| Disk | Teacher aggregates ≈ 480 GB (4 × 768 fp32 per 20× tile; the upstream loss needs fp32), 5× uint8 cache ≈ 760 GB, student features ≈ 60 GB → **≈ 1.3 TB**. /data2 has 64 TB free (90% used). |

Without `--cache-5x`, stage 1 becomes WSI-read-bound: roughly 4× slower, but no cache disk.

**Risks**
- The unreported epochs, temperatures and batch size are our choice and flagged.
- The surprising survival AUC in Table 2 (BRCA 92.0) is not our concern, because survival is out of scope.
- The CONCH v1 gate is the only hard blocker.

## 4. Data mapping and missing items

| Need | On hal | Missing / action |
|---|---|---|
| TCGA-LUAD/LUSC DX svs | 541 + 512 (`sources/gdc/tcga/`) | – |
| TCGA-BRCA DX svs + IDC/ILC labels | 1133 svs; labels from `sources/tcga_cdr/TCGA-CDR-SupplementalTableS1.xlsx` | – |
| TCGA-KICH/KIRC/KIRP DX svs | 30 / 2 / 62 | **~850 slides, ≈ 0.9 TB, GDC open access.** The user must approve the download (EAF's `gdc` env / acquisition plan). Until then RCC is not runnable. |
| CAMELYON16 | 399 tif + official split (`manifests/camelyon16_v1`) | – (LRMIL: not in paper, optional) |
| G1 timing slides | 32 HISTAI holdout slides | – (their `raw_path` may need the DICOM OpenSlide fix used by G1) |
| Weights | Flash: cached. ResNet50 tv_in1k: cached (public). | **CONCH v1 (gated): user requests access at huggingface.co/MahmoodLab/CONCH**, downloads it himself, and sets `CONCH_V1_CKPT`. |

## 5. GigaPath-Flash + EAF chain (new host; replaces full Prov-GigaPath)

**Tiling and caches**
- Flash consumes the same 20×/256 px tiles that the existing GigaPath chain uses: the 2×2 sub-tiles of the TRIDENT 512 px tiles.
- The P0 manifests (`manifest_2x2*.csv`, coords registry) are therefore reusable as they are.
- Only the models and the hard-coded widths change.

**Architecture contract**

| | GigaPath | Flash |
|---|---|---|
| Tile ViT | ViT-g/16, 40 blocks, 24 heads, 1536-d, GELU MLP | ViT-S/16, 12 blocks, 6 heads, 384-d, SwiGLUPacked, LayerScale |
| Tokens | 196 + CLS at 224 px | identical |
| LongNet | 12L/768d, 16 heads × 48 | 12L/384d, **16 heads × 24** |

Segment lengths and dilation ratios are identical ([1024, 5792, 32768, 185363, 1048576], [1, 2, 4, 8, 16]); verified on CPU.

**Required code changes** (in the EAF repo, to be done by whoever owns it; nothing has been edited)

| File | Change |
|---|---|
| `src/models/gigapath_tile.py` | Add `FLASH_TILE_HF`/local-snapshot loader using `gigapath.tile_encoder.create_model(<snapshot>/pytorch_model.bin)` (registers `gigapath_tile_enc_dinov2s`). Add `FLASH_TILE_CONTRACT = {embed_dim 384, n_blocks 12, num_heads 6, num_prefix_tokens 1, n_patches 196, input_size 224, patch_size 16}`. The transform is unchanged. `check_tile_contract(expected=FLASH_TILE_CONTRACT)`: the blocks are timm `Attention` (`qkv/scale/num_heads/head_dim`), so `ThunderBackboneAdapter` works. SwiGLU only changes the MLP and is irrelevant to the attention hooks. |
| Tile-EAF branch layer | GigaPath used src02 of 40 blocks. For 12 blocks, re-run the A4 predictability check over src01–src03 (cheap) before fixing the source block. The keep is 0.15 as in the paper. |
| `src/wsi_pipeline/wsi_models/gigapath_attention.py::load_gigapath_slide_encoder` | Parametrise `model_arch` (`gigapath_slide_enc12l384d`), `in_chans=384` and the local `slide_encoder.pth` (snapshot `685a3c8`). Strict key check: verified 0 missing / 0 unexpected. |
| `src/models/wsi/gigapath_longnet.py` | `check_longnet_contract` currently expects 768/16×48. Add a 384/16×24 variant. `exact_attn_lse`, `longnet_geometry`, `cls_key_multiplicity` and `run_longnet_vit` are generic (they read the geometry from the model). |
| `src/models/wsi/pruned_gigapath.py` | Shapes in docstrings / asserts: input [N,1536] → [N,384], output [768] → [384]. LoRA targets (`q_proj/k_proj/v_proj/out_proj/fc1/fc2`) are the same names. Pruning logic is unchanged: input order is kept, sin-cos positions are added at input. |
| `scripts/features/cache_wsi_teacher_gigapath.py` | Hidden/slide dims 768 → 384. Pass the arch and checkpoint through. `mass_share` is [1,16,N] (16 heads, unchanged). |
| `scripts/training/distill_wsi_gigapath.py` | `_load_forecaster` hard-codes `embed_dim=768` (borrowed from TITAN). It **must** become 384 (new flag `--forecaster-embed-dim`). Inject `--tile-encoder gigapath_flash --wsi-encoder gigapath_flash`, plus new registry ids `*_gpflash`. |
| `docs/gigapath_chain.md` | Add a §8 "Flash variant" with the table above. Full Prov-GigaPath is removed from the roadmap. |

**GPU-h estimate** (§7.3 of `gigapath_chain.md`, rescaled)
- The ViT-S has ≈ 50× fewer FLOPs than the ViT-g, so almost every tile step becomes read-bound.

| Step | GigaPath | Flash |
|---|---|---|
| S1 HISTAI full tile cache, 48.3 M tiles | – | ≈ 67 h read-bound, 43 GB instead of 170 |
| S2 tile forecaster | 46 h | ≈ 5 h |
| S3 tile distillation | 15 h | ≈ 3 h |
| S4 pruned cache | – | ≈ 54 h read-bound |
| S5–S7 WSI teacher / forecaster / distillation | 3 + 4 + 20 h | ≈ 1 + 2 + 8 h (LongNet width halved, heads 24-d) |
| S8 downstream dual caches | – | ≈ 78 h read-bound |
| S9 THUNDER | – | ≈ 1 h |
| **Total** | – | **≈ 210 GPU-h**, disk ≈ 250 GB |

- Fusing S1 + S4 into one read after S3 is not possible, because S4 needs S3. A single dual pass for S8 is already assumed.
- At the measured loaded read rate (63 tiles/s), the read-bound steps take ×3.2, i.e. ≈ 600 h wall.
- The GPU work itself would fit easily on ekko's 4090, and ekko may read faster.

## 6. AHDMIL + EAF (composability variant)

**Question:** does a supervised low-res selector compose with our encoders? The scheme:
1. AHDMIL's trained DB-LIPN (per task, fold) chooses tiles on the 1.25× image.
2. The kept 20×/256 tiles are mapped to the parent TRIDENT 20×/512 tiles of the EAF caches. A parent is kept if ≥ 1 of its 4 children is kept; ≥ 2 is a sensitivity analysis.
3. Two arms:
   - **(i)** Full CONCH v1.5 tile features of the kept tiles → TITAN.
   - **(ii)** Tile-EAF (pruned CONCH v1.5) features of the kept tiles → WSI-EAF.
4. Both are evaluated with EAF's frozen linear probe, on the **same AHDMIL folds** (`folds.json`).

**Accuracy and timing**
- Accuracy is post-hoc on existing tile caches. Only the slide encoder is re-run on the subsets, with no new tile encoding.
- Timing follows the G1 harness: LIPN on 1.25× + read and encode of the kept parents with the EAF tile path + slide encoder.
- The DMIN head is not used: it expects 1024-d ResNet features.

**Requirements**
- AHDMIL checkpoints from §2.
- CONCH v1.5 Full / Tile-EAF tile caches for the task slides. They exist for C16 (Full complete, Tile-EAF 324/399) and for the `tcga_wsi_v1` LUAD/LUSC/BRCA slides.

**Cost:** ≈ 2 GPU-h (TITAN / WSI-EAF on ≈ 2.5 k subsets × 10 folds, short sequences) + ≈ 3 GPU-h timing ≈ **5 GPU-h**.

**Status**
- Not implemented beyond this design. It needs a small script (selection → parent mapping → slide encoder on the subset) in the EAF repo, owned by the EAF code owner.
- Label status: the selection is **supervised**, so it must be labelled as an oracle.

## 7. Reporting the comparison with EAF

**Accuracy**
- Each competitor is reported with its native metric and protocol, mean ± sd over its own folds:
  - AHDMIL and Flash: 10 MC folds;
  - LRMIL: 5-fold CV.
- **Paired EAF numbers:** EAF's frozen embeddings (Full TITAN, EAF final) are probed with the EAF linear-probe recipe on **exactly the same test patients per fold** (`caches/competitors/tasks/<task>/folds.json`, both schemes).
- This gives, per task, a paired table of AUC / balanced accuracy against each competitor on identical slides.
- NSCLC and BRCA EAF embeddings already exist (`tcga_v1`). C16 exists. RCC needs the GDC download + EAF caches.
- The labels used by each method must be stated explicitly: Flash and EAF are label-free encoders with a supervised head; AHDMIL and LRMIL are supervised oracles trained per task.

**Efficiency**
- Use `common/timing.py`, which copies G1's conventions without importing or editing them:
  - weights loaded before timing;
  - 2 warm-up + 5 measured runs per slide, median + IQR;
  - `cuda.synchronize` around each section;
  - `read` mode (tiles streamed by a DataLoader inside the window) and `compute` mode;
  - fp16 autocast = G1 default profile, with `--amp none` for the authors' fp32;
  - coords precomputed as in G1, with `--time-tiling` timing Otsu seg + coords once per slide, reported separately.
- Slides:
  1. **the 32 G1 HISTAI holdout slides**, i.e. the same slides as EAF's G1, for the headline cost comparison;
  2. the fold-0 test slides of each task, for cost on the accuracy slides.
- Outputs per slide: tiles at 20×, tiles actually encoded (AHDMIL kept fraction; LRMIL 5× patch count, 0 at 20×), stage times, total, peak memory.
- Report per-slide end-to-end seconds together with the FLOPs quoted by each paper:
  - Flash 290 TFLOPs at 31 k tiles;
  - AHDMIL Table 4 s/WSI, measured on a different GPU, so quoted only.
- Run on the same GPU as G1 (hal A100, exclusive, after amagi's kernel is gone).

## 8. Smoke tests done (CPU only, `CUDA_VISIBLE_DEVICES=`, nice 19, 2 threads)

| Test | Result |
|---|---|
| `build_tasks.py` | All 4 tasks + G1 holdout written (counts above). |
| `00_tile.sh smoke` | TRIDENT Otsu on CPU, C16 `normal_108`: 2034 tiles, 23 s. |
| `smoke.py --part ahdmil` (32 real tiles) | ResNet50-trunc [32,1024], 1.25× crops [1,32,16,16,3], DB-LIPN scores [1,32,2] (9 kept, random), DMIN logits [1,2]: 5 s. |
| `smoke.py --part lrmil` | Teacher final/layers {0,1,11} [8,768], 5× grid 9 patches with links, student MIL logits. Upstream `main.py --help` parses through the shim. |
| `smoke.py --part gpflash` | Real Flash tile weights → [32,384]. Slide encoder strict load 0/0. LongNet + head logits [1,2]. Tile/slide parameters 21.7 M / 21.5 M: 34 s. |
| `timing.py --dry-run` | Resolves 102 NSCLC fold-0 test slides and the 32 G1 slides. A CUDA run outside the lock is refused. `run_competitor.sh … feats` without authorisation prints `[blocked]` and exits 3. |

## 9. Total GPU budget (hal A100, planning read rate 200 tiles/s)

| Block | GPU-h | Disk |
|---|---|---|
| GigaPath-Flash native (4 tasks) | ≈ 75 | ≈ 70 GB |
| AHDMIL native (4 tasks) | ≈ 117 | ≈ 225 GB |
| LRMIL native (3 TCGA tasks, 10 KD epochs) | ≈ 180 (285 at 20) | ≈ 1.3 TB |
| **Competitors total** | **≈ 375** | ≈ 1.6 TB (+0.9 TB RCC raw) |
| GigaPath-Flash + EAF chain | ≈ 210 | ≈ 250 GB |
| AHDMIL + EAF | ≈ 5 | – |

All three competitors read the same 20×/256 tiles. A single fused extraction pass (ResNet50 + CONCH v1 + Flash ViT-S on each tile batch) would save ≈ 120 read-bound GPU-h. It is not implemented, but it would be easy in `common/`. If reads stay at the loaded 63 tiles/s, multiply the read-bound parts by 3.2: the competitors' total becomes ≈ 800 h.

## 10. Registry

The block `eaf_glue/registry_append.toml` has 5 experiments, all `status = "blocked"`:
- `wsi_competitor_{gigapath_flash,ahdmil,lrmil}_native`;
- `wsi_chain_gigapath_flash_eaf`;
- `wsi_competitor_ahdmil_eaf_compose`.

It was **appended** to `configs/experiments/registry.toml` on 2026-10-22. The file's last modification was 31 h earlier; it was append-only and the TOML parses. It is not committed. Flip each entry to `ready` only when the user authorises GPU use.
