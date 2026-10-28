# WSI inference-acceleration baselines (`wsi_baselines_v1`)

Downstream evaluation only. Nothing here trains, tunes or selects EAF. The question is
whether EAF beats training-free ways of making the CONCH v1.5 + TITAN pipeline cheaper,
and whether it composes with them. Every method is reported as accuracy against
per-slide inference time on all current WSI benchmarks:
- `tcga_wsi_v1` classification
- `tcga_survival_v1`
- `external_v1` (TCGA -> CPTAC)
- `pathobench_panel_v1`
- `pathobench_extension`

Each method runs in two settings: as published, and combined with EAF.

Where things are defined:
- Methods, budgets, seeds and references: `configs/registry/baselines.toml`.
- Experiment declaration: `wsi_baselines_v1` in `configs/experiments/registry.toml`.
- Selectors: `src/wsi_pipeline/tile_selection.py`.
- Exporter: `scripts/features/export_baseline_embeddings.py`.

## Paper comparison set (user decision 2026-10-09)

**Main comparison.** Accuracy against per-slide time, as a frontier on every WSI benchmark above. Each method is
reported in two settings, original and +EAF:

| method | original | +EAF |
|---|---|---|
| Full CONCH v1.5 + TITAN (reference) | `full__none__titan`, also timed with the `full_opt` profile (`full__none__titan@opt`) | `full__tile_wsi__titan` (EAF itself) |
| `eagle` | `k<k>_virchow2__none__meanpool`: CHIEF top-k -> Virchow2 -> mean | `k<k>_virchow2eaf__tile__meanpool`: the same selection and tiles, Virchow2 replaced by its Tile-EAF student (EAGLE's own encoder, added 2026-10-19); also `k<k>__tile_wsi__titan`: CHIEF selector in front of the CONCH Tile-EAF -> WSI-EAF |
| `ttis`, `cluster_k` (Yottixel), `grid`, `random_k` | eaf `none`, readout `titan`: full CONCH tiles -> selector -> TITAN | eaf `tile_wsi`, readout `titan`: Tile-EAF tiles -> selector -> WSI-EAF pruned TITAN |
| `tc_ssa` (TC-SSA, arXiv:2603.01143) — **original only, per-task trained aggregator** | `bl__tc_ssa__slots32__none__mil`: all UNI v1 tiles (256 px @ 20x) -> 32 learned slots (top-2 routing) -> MIL head, trained per fold | — |
| `gigapath_flash` (GigaPath-Flash, arXiv:2607.18218): **original only, its own pipeline** | `bl__gigapath_flash__all__none__longnet`: every 256 px @ 0.5 MPP tile (2x2 split of the TRIDENT tissue tiles) -> ViT-S/16 384-d -> LongNet 12L/384d CLS | — (no Tile-/WSI-EAF exists for its encoders) |

- Selector budgets on the frontier: ratios 0.02, 0.05, 0.10, 0.20, 0.40 (`random_k`, `cluster_k`, `ttis`) and strides
  2, 3, 4 (`grid`); seeds as in `baselines.toml`. With `tile_wsi`, WSI-EAF still prunes its own tokens to 15% of the
  selected tiles, so the two savings compound.
- The exporter supports `tile_wsi` for all four selectors. `ttis` clusters the features of the cache being read: the
  Tile-EAF features under `tile_wsi`. That is what a deployed EAF pipeline would see, and the timing benchmark also
  clusters the features of the arm's own tile encoder. `cluster_k` clusters Yottixel's mean RGB at 5x, read from the
  raw WSI, so it picks the same tiles in both settings.
- **TCGA (user decision 2026-10-09).** On `tcga_wsi_v1`, `tcga_survival_v1` and the TCGA training side of `external_v1`
  only the +EAF settings (`tile_wsi`) of `ttis`, `cluster_k`, `grid` and `random_k` are evaluated, plus EAGLE original
  and Full. Their original settings (eaf `none`) are evaluated on the PathoBench panel/extension datasets that have full
  CONCH v1.5 per-tile caches: BRACS, MUT-HET-RCC, UCLA and Valentino. CPTAC is NOT covered for original settings:
  it is only the test side of `external_v1`, whose heads are trained on TCGA. Reason: the TCGA per-tile full CONCH cache no longer exists
  (3 slides; the `_tmp_titan_baseline` source of the TITAN cache was deleted), and re-extracting it would cost days of
  GPU time plus hundreds of GB on a 91%-full /data2. The Full TITAN and Tile-EAF caches for TCGA are complete (3169
  slides).

**EAF ablations.** `cls_topk` and `rand_tok` (see "EAF ablations" below): the same block and the same 15% keep ratio
as WSI-EAF, training-free, no LoRA, only the scorer replaced. They answer "is the forecaster better than CLS
attention, or than random?". Closest prior art: ToP (KDD'23), MAP (2026), FastV (ECCV'24).

**Excluded from the WSI comparison.**
- ToMe and EViT with the fused token: they need architectural changes to TITAN (new token positions in ALiBi).
- DTC-WSI and the other trained or code-less methods: see "Considered but not evaluated".

**Removed (user decision 2026-10-09):** `lowres`, `panther`, `h0mini`. (`gigapath_flash` was re-added the same day as a
main competitor, original only: see "GigaPath-Flash" below.)

## 1. Settings and naming

| axis | ids | meaning |
|---|---|---|
| method | `random_k`, `grid`, `cluster_k`, `ttis`, `eagle` | how tiles are chosen |
| eaf | `none` | Full CONCH v1.5 tile cache `caches/tile_eaf/<key>/conch_v15`, read by full TITAN (FF arm) |
| | `tile` | Tile-EAF `src02_keep15` cache `conch_v15__pruned_src02_keep15`, read by full TITAN (EF arm) |
| | `tile_wsi` | Tile-EAF cache, read by the frozen WSI-EAF `src01_keep15` TITAN (EE arm, `eaf_final`) |
| readout | `titan` | TITAN, or pruned TITAN, applied to the selected tiles at their true level-0 coords |
| | `meanpool` | Mean of the selected tile embeddings (EAGLE's aggregator). Only with `none` or `tile` |

The representation id is also the cache sub-directory. It is flat:

```
bl__<method>__<knob>__<eaf>__<readout>
```

Knob formats:

| method | knob | example |
|---|---|---|
| `random_k`, `cluster_k`, `ttis` | `r<ratio>_s<seed>` or `k<k>_s<seed>` | `r0.10_s0` |
| `grid` | `g<stride>` | `g2` |
| `cls_topk` / `rand_tok` (EAF ablations) | `r<keep ratio>` / `r<keep ratio>_s<seed>` | `r0.15`, `r0.15_s0` |
| `eagle` | original: `k<k>_virchow2` (eaf `none`, readout `meanpool`); +Virchow2 Tile-EAF: `k<k>_virchow2eaf` (eaf `tile`, readout `meanpool`); +EAF through CONCH: `k<k>`, plus `_z<zoom>` when zoom is not `center` (eaf `tile_wsi`, readout `titan`) | `k25_virchow2`, `k25_virchow2eaf`, `k25` |

Example: `bl__random_k__r0.10_s0__tile__titan`.

Checkpoints and their sha256 are always resolved through `efficiency.resolve_representation_arm`
and `representations.toml`. They are verified before inference.

**TITAN `patch_size_level0`.** Corrected 2026-10-09: it is the per-slide lattice step of the FULL
slide (`patch_geometry.titan_patch_size_lv0`: 512 at 20x, 1024 at 40x, 2048 on Valentino/SURGEN),
computed before tile selection (a thinned selection must not change TITAN's grid unit), the same value the
Full TITAN and WSI-EAF caches use. `--patch-size-level0` forces a fixed value (debug only).

**Linear probe.** Corrected 2026-10-09 to the Patho-Bench default (`LogisticRegression(C=0.5,
class_weight="balanced", max_iter=10000)`, raw embeddings, no scaler); previous C=1+scaler results invalid.

**Selection grid unit.** `grid` always uses the slide's real lattice step instead, whatever `patch_size_level0` the caller passes: the same
per-slide lattice step helper. That is 512 at 20x, 1024 at 40x, and 2048 on Valentino and SURGEN. It is
recorded per slide in `selection.csv`.

**Check against the existing caches.** With `random_k r1.00`, the exporter reproduces both
existing caches (3 UCLA slides, CPU):
- the Full TITAN cache: cosine 1.00000, max abs diff 1e-3, from fp16 autocast;
- the `src01_keep15` WSI-EAF cache: bit-identical.

## 2. Methods (A)

| method | reference | official code (commit) | license | stage saved | how it is reproduced here |
|---|---|---|---|---|---|
| `random_k` | EAGLE's own null control (Neidlinger et al., Nat Commun 2026) | -- | -- | TE+SE | uniform, without replacement, seeded `numpy.random.default_rng(seed)`; 5 seeds |
| `grid` | uniform lattice subsampling (no paper) | -- | -- | TE+SE | keep every s-th lattice row and column, s in {2, 3, 4}. The s x s phase holding the most tissue tiles is kept, so the result is deterministic and TITAN's ALiBi lattice stays regular |
| `cluster_k` | Kalra et al., *Yottixel*, Med Image Anal 65:101757 (2020) | github.com/KimiaLabMayo/yottixel (`7ef1239`) | research-only EULA, patented (Huron) -> re-implemented, not vendored | TE+SE (selects before encoding, from a 5x read) | Port of `get_mosaic` on mean RGB at 5x, see notes below |
| `ttis` | Nguyen, Park, Kwak, *Test-Time Instance Selection*, MICCAI 2026 EMA workshop (arXiv:2608.14759) | github.com/QuIIL/TTIS (`ceb08d3`) | no license file (all rights reserved) -> re-implemented, not vendored | SE only (it needs the features of all tiles) | Port of `h_kmeans` plus the `fps_centroid` view, see notes below |
| `eagle` | Neidlinger et al., *EAGLE*, Nat Commun 17:5740 (2026) | github.com/KatherLab/EAGLE (`8d6af5a`) | GPL-3.0; CHIEF weights request-only, non-commercial; Virchow2 CC-BY-NC-ND-4.0 (gated) | TE+SE | Scores come from B's `eagle_scores@2mpp` side cache (CHIEF attention on `ctranspath@2mpp`); top-k low-res tiles, k in {25, 100, 400}. Two settings only (see "EAGLE: settings and rationale"): **original** `bl__eagle__k<k>_virchow2__none__meanpool` = Virchow2 on the k selected 2 MPP tiles, unweighted mean; **+EAF** `bl__eagle__k<k>__tile_wsi__titan` = zoom-in to every 0.5 MPP tile whose centre lies in a selected footprint (a 448 um tile maps to 1-4 tiles of 256 um, the "2x2" expansion; `--zoom any` keeps every overlapping tile) -> Tile-EAF -> WSI-EAF pruned TITAN |

Notes on `cluster_k` (Yottixel, `yottixel_kimianet/helper_functions.py` at `7ef1239`):

| step | official | here |
|---|---|---|
| tissue | thumbnail (500 px) cleaned by `clean_thumbnail` (L50-73, std < 5 and HSD density < 0.05 -> background), patch kept if `tissue_coverage >= 0.7` (L98-106, L130, L161-162; `--tissue_threshold 0.7`, `run_yottixel.py` L22) | the TRIDENT tissue tiles of the cache (no extra filter) |
| patches | 1000 px at 20x (`patch_size = objective_power/20*1000`, L86-88), grid from (0, 0) over the whole slide (L94-97) | the TRIDENT 512 px at 20x tiles (`lattice_step` = their level-0 footprint) |
| feature | `read_region(level 1, int(objective_power/4/5*250) px)` resized to 250 px = 5x (L137-142, PIL default bicubic), `(rgb / 255).reshape(-1, 3).mean(0)` (L144): mean RGB, 3-d | `baseline_encoders.yottixel_rgb_features`: the tile footprint read from the coarsest pyramid level not coarser than 5x, bicubic to 128 px (= 512 px at 5x), the same mean |
| first k-means | `KMeans(n_clusters=min(9, n), random_state=724)` on the features, sklearn default `n_init` (L164-170; `--kmeans_clusters 9`, `run_yottixel.py` L20) | same (`random_state` = the knob seed, 724 by default) |
| per cluster | `n_selected = max(1, int(n_c * percentage_selected / 100.))` (L178; default 5, `run_yottixel.py` L24-25); `KMeans(n_selected, random_state=724).fit_transform` on `wsi_loc = [h, w]` (L180-184); for each centre the nearest tile by `np.argsort` not yet chosen (L188-197) | same, on level-0 `(y, x)`; percentage = ratio x 100 |

- Check: `tests/test_tile_selection.py::test_cluster_k_equals_official_get_mosaic` runs the official `get_mosaic`
  (extracted with `ast` from a clone named by `$EAF_YOTTIXEL_REPO`, skipped without it; the EULA forbids vendoring)
  against `select_tiles("cluster_k")` on synthetic RGB features: identical mosaics in 12/12 cases (4 percentages x 3
  slides).
- Deviations (unavoidable): the tissue mask and the tile grid are TRIDENT's, because the selected tiles must be the
  cache's 512 px tiles that TITAN reads; so the patch is 256 um instead of 500 um and the 70% coverage filter is
  TRIDENT's tissue segmentation. Level choice is by the actual downsample (Yottixel assumes level 1 = 4x). Slides
  with a single tile, or very sparse grids, fall back to the lattice step as footprint.
- Cost (UCLA, CPU, 40x, ~500-600 tiles): 0.4-0.6 s for the 5x read + mean, plus about 0.1-0.2 s of k-means.

Notes on `ttis`:
- Clustering is `h_kmeans`: k-means on coords into 16 spatial clusters, then k-means on features into at most 16 sub-clusters each. Settings are `n_init=10` and seed 2025.
- Sampling is the `fps_centroid` view: farthest-point sampling of max(1, int(n_c * ratio)) points per sub-cluster, starting from the point nearest to the sub-cluster centroid. This uses the same torch ops as upstream.
- Upstream uses cuML `k-means||`; here it is sklearn `k-means++`.
- The attention and MUSK-prompt views are dropped, because they need a task-trained MIL head.
- Upstream keeps at least one tile per sub-cluster, so the result has at least about 256 tiles: low ratios over-select.

**Verified against official code** (out of tree, on synthetic slides of 200-1500 tiles):
- `ttis`: identical sub-cluster partitions and identical selected indices in 10/10 cases. The official `clustering.h_kmeans` had cuML/cupy shimmed by sklearn/numpy; its `Sampling(["fps_centroid"], r).run` was run unmodified.
- `cluster_k`: identical mosaics against the official `get_mosaic` (8/8 out of tree; 12/12 in `tests/test_tile_selection.py` with `$EAF_YOTTIXEL_REPO`).

Neither repository can be vendored. `tests/test_tile_selection.py` covers the structural properties.

**Pairing and selection timing.**
- Selection runs on level-0 coords, which are identical in the full and the Tile-EAF caches. The exporter checks this for every slide and fails loudly on any mismatch.
- So one `(method, budget, seed)` picks the same tiles under `none`, `tile` and `tile_wsi`.
- Exception: `ttis` clusters the features of the cache being read. That is what a deployed pipeline would see.
- Selecting from an already-encoded cache gives the same embeddings as selecting before encoding, because CONCH encodes each tile independently. The wall-clock saving is measured separately (section C).

### EAGLE score side cache

Written by `scripts/features/cache_lowres_tiles.py` to `caches/tile_eaf/<cache_key>/eagle_scores@2mpp/[<cohort>/]<slide>.npyd`.
The exporter reads these arrays:

| file | shape | content |
|---|---|---|
| `coords` | [M, 2] | level-0 xy of the low-res tile top-left corners |
| `selection_scores` | [M] | per low-res tile score, higher means keep (`--score-key` overrides the name) |
| `metadata.json` | -- | `patch_size_level0` = low-res tile footprint in level-0 px, at top level or inside `spec_json` (else pass `--lowres-size-l0`) |

### Run

```bash
export EAF_WSI_ROOT=...   # conda env eaf_env, repo root
# plan only
python scripts/features/export_baseline_embeddings.py --cache-key ucla_lung_v1 --method random_k \
    --budgets 0.02 0.05 0.10 0.20 0.40 --seeds 0 1 2 3 4 --eaf none --readout titan --dry-run
# meanpool is CPU-only
python scripts/features/export_baseline_embeddings.py --cache-key bracs_v1 --method grid --budgets 2 3 4 \
    --eaf tile --readout meanpool --device cpu
# TITAN readouts on GPU: always through the project GPU lock
python scripts/ops/gpu_job.py --name bl_ttis_cptac --out-dir $EAF_WSI_ROOT/results/gpu_jobs/bl_ttis_cptac -- \
    python scripts/features/export_baseline_embeddings.py --cache-key cptac_v1 --method ttis \
    --budgets 0.05 0.10 0.20 --seeds 2025 --eaf tile_wsi --readout titan --device cuda:0
# cluster_k reads the raw WSI at 5x (seed default 724 = official random_state)
python scripts/features/export_baseline_embeddings.py --cache-key ucla_lung_v1 --method cluster_k \
    --budgets 0.02 0.05 0.10 0.20 0.40 --eaf none --readout titan --wsi-dir <wsi_dir> --device cuda:0
```

Output layout: `caches/wsi_eaf/<cache_key>/<rep>/[<cohort>/]<slide>.npyd`.
- Each record is `eaf.wsi.fm_output.v1`, with `slide_embedding`, the selected `coords` and `auxiliary/selected_idx`.
- Each rep dir also holds `provenance.json` and `selection.csv`.
- `provenance.json` records the method, reference repo/commit/license, all params, input caches, checkpoint sha256, git state and package versions.
- `selection.csv` has the columns `cohort, slide_id, n_tiles, n_selected, n_lowres, n_lowres_selected, lattice_step, status, select_s, readout_s`.
- The run is resume-safe: complete slides are skipped. All budgets and seeds of one call share a single read of each slide, and TTIS clusters are computed once per slide.

Cohort layout follows the tile cache:
- TCGA and CPTAC: per-cohort sub-dirs, as for `titan/`.
- PathoBench datasets: flat.

CPU cost per slide, measured on BRACS slides of 359-4551 tiles:
- `grid` and `random_k`: under 0.1 s.
- `cluster_k`: the 5x read (about 1 s per 1000 tiles) plus k-means, under 1 s on UCLA.
- `ttis`: about 1.5-30 s.

### Evaluators (no frozen toml is edited)

Let `D=$EAF_WSI_ROOT/caches/wsi_eaf` and `REP=bl__...`.

| benchmark | command |
|---|---|
| `tcga_wsi_v1` | `evaluate_tcga_classification.py --representation eaf_keep15 --cache-override-b "*=$D/tcga_v1/$REP"` (B slot = baseline dir; results are labelled `eaf_keep15` -- the override is in the run provenance) |
| `external_v1` | `evaluate_tcga_cptac_external.py --cache-override-eaf TCGA-BRCA=$D/tcga_v1/$REP/TCGA-BRCA --cache-override-eaf CPTAC-BRCA=$D/cptac_v1/$REP/CPTAC-BRCA ...` (one per train/test cohort; `*` cannot span two cache keys) |
| `tcga_survival_v1` | `evaluate_tcga_survival.py --eaf-subdir $REP` (new, minimal CLI override of `[representations].eaf_subdir/eaf_name`; recorded in `run_provenance.json` `cache_roots`) |
| `pathobench_panel_v1` | `evaluate_pathobench_panel.py --cache-override-eaf bracs=$D/bracs_v1/$REP --cache-override-eaf ucla_lung=$D/ucla_lung_v1/$REP ...` (dataset ids from `pathobench_panel.toml`; checked: a smoke dir is picked up, coverage reported) |
| `pathobench_extension` | `evaluate_pathobench_extension.py --group <g> --cache-override-eaf valentino=$D/valentino_v1/$REP ...` |

Every evaluator compares Full TITAN against the overridden directory, using its frozen protocol
unchanged. An evaluator excludes a task when coverage is below its threshold (0.98 for the panel).
So export complete cohorts before evaluating.

Results are indexed under `results/wsi_baselines_v1/accuracy/<benchmark>/<rep>/`. Each entry
points to the run directory the evaluator wrote.

### Known data gaps (as of 2026-10-08)

- **There is no Full CONCH v1.5 tile cache for TCGA.** `caches/tile_eaf/tcga_v1/conch_v15` holds 3 slides; the `titan/` cache was built from a since-deleted `eagle_tcga_v1` tile cache.
  - Consequence: `eaf=none` cannot be exported for `tcga_wsi_v1`, `tcga_survival_v1`, or the TCGA training side of `external_v1` until the full tiles are re-extracted.
  - `tile` and `tile_wsi` work, because the pruned cache is complete.
- **SURGEN has a Full tile cache only.** There is no Tile-EAF cache and no `wsi_eaf/surgen_v1`. (Resolved 2026-10-10/12: `surgen_v1` has Full, EAF and the EAGLE caches, 385 slides, all evaluated.)
- **`valentino_braf_v1`** (pathobench_extension) has no tile cache under that key. (Resolved 2026-10-21: all 12 arms cached for the 136 task slides, evaluated; see `docs/pathobench_panel_v1.md`, Extension: Valentino-BRAF.)
- **TITAN geometry (fixed 2026-10-09).** The Full and EAF TITAN caches used to pass `patch_size_level0=512` everywhere (2x / 4x sparse ALiBi grid on 40x / 80x slides). Every TITAN call now uses the per-slide lattice step and the affected caches are rebuilt in place (pending as of 2026-10-09); `tcga_v1/titan` cannot be rebuilt (no full CONCH tile cache) and still carries the old 512 geometry.

## EAGLE (B)

Code: `src/wsi_pipeline/baseline_encoders.py`, `scripts/features/cache_lowres_tiles.py`, vendored official models in
`third_party/` (CHIEF from KatherLab/EAGLE@8d6af5a, GPL-3.0; CHIEF upstream hms-dbmi/CHIEF@1abed33, AGPL-3.0 /
GPLv3 non-commercial; CTransPath Swin-T from KatherLab/STAMP-Benchmark@4fb4a31, MIT + TransPath GPL-3.0).
Research / non-commercial use only.

- `eagle` (faithful selector): STAMP-Benchmark 2 MPP / 224 px (448 um) grid over the whole slide -> Canny background
  rejection (cv2.Canny 40/100 on greyscale, reject < 2 % edge pixels) -> CTransPath (ImageNet norm, fp16) -> frozen
  CHIEF gated-ABMIL `attention_raw` -> torch.topk k=25 (k=min(k,N)). Then either the original Virchow2 re-encoding
  (below) or, for +EAF, zoom-in to the overlapping 20x/512-px TRIDENT tiles -> Tile-EAF -> WSI-EAF TITAN. Weights (read-only, with
  `SHA256SUMS` + `SOURCE.txt`) in `$EAF_WSI_ROOT/checkpoints/frozen/baselines/`: `ctranspath/ctranspath.pth` (public,
  sha256 7c998680...) and `chief/CHIEF_pretraining.pth` (gated, sha256 6a46d200...); override with
  `EAF_CTRANSPATH_CKPT` / `EAF_CHIEF_CKPT`. Note `chief/CHIEF_CTransPath.pth` is CHIEF's own CTransPath, not EAGLE's.
- Scores: `caches/tile_eaf/<key>/eagle_scores@2mpp/<slide>.npyd` (coords, selection_scores,
  metadata.json: scorer, patch_size_level0). Timing pre-pass: `run_prepass()` (read/filter/encode/score/select).

**Original EAGLE re-encoding** (`k<k>_virchow2`), matched to KatherLab/EAGLE@8d6af5a `eagle/main_feature_extraction.py`:

| step | official | here |
|---|---|---|
| tiles | the top-k 224x224 crops at the selected 2 MPP coords of the STAMP cached slide image, no zoom-in (L344-368) | the same k STAMP-grid tiles read at 2 MPP from the WSI (`baseline_encoders.read_tiles`, pyramid level + bicubic to 224 px), identical to the CTransPath input |
| model | `timm.create_model("hf-hub:paige-ai/Virchow2", mlp_layer=SwiGLUPacked, act_layer=SiLU)` (L54-80) | same, revision pinned `3158645` (`baseline_external.load_tile_encoder("virchow2")`) |
| transform | `create_transform(**resolve_data_config(pretrained_cfg))` (L81-84): Resize 224 bicubic, CenterCrop 224, ImageNet mean/std | same |
| precision | fp16 autocast on CUDA, fp32 on CPU (L379-384) | same |
| token | class token `output[:, 0]`, 1280-d (L385); not the model card's CLS + mean-patch 2560-d concat | same |
| aggregator | unweighted `torch.mean` over the k class tokens (L386) | same (mean returned as fp32) |

Check: on 2 UCLA slides the exported embedding equals an independent re-run of the official recipe on the same tiles
(max abs diff 0.0). Licence: Virchow2 CC-BY-NC-ND-4.0 (gated; research, non-commercial), recorded in `provenance.json`.

Deviations from official EAGLE (documented, deliberate): selection is per slide (EAGLE pools a patient's slides
before top-k); tiles are read per tile from the pyramid and bicubic-resized instead of STAMP's whole-slide resize +
JPEG cache (Canny may flip on borderline tiles).

### EAGLE: settings and rationale (user decision, 2026-10-09)

EAGLE has exactly three settings (the third added by user request 2026-10-19, see "EAGLE + Virchow2 Tile-EAF" below):
**original** (`bl__eagle__k<k>_virchow2__none__meanpool`: CTransPath@2MPP + CHIEF
top-k -> Virchow2 on the selected tiles -> unweighted mean), **Virchow2 Tile-EAF**
(`bl__eagle__k<k>_virchow2eaf__tile__meanpool`) and **+EAF through CONCH** (`bl__eagle__k<k>__tile_wsi__titan`: the same
CHIEF top-k in front of the EAF pipeline -> zoom-in to the 20x TRIDENT tiles -> Tile-EAF `src02_keep15` -> WSI-EAF
`src01_keep15` pruned TITAN). `parse_arm` and the exporter reject every other eagle combination.

- We considered applying EAF inside EAGLE's own models and rejected it.
- CTransPath is a Swin Transformer: windowed attention, no global CLS attention to forecast, and patch merging needs a
  regular token grid, so EAF token pruning does not transfer.
- CTransPath is about 90% of EAGLE's per-slide time (2.01 s of 2.27 s, EAGLE paper Fig. 7), so EAF cannot touch
  EAGLE's bottleneck.
- CHIEF is a gated ABMIL with no token-token attention and negligible cost (0.36 ms); pruning its inputs would change
  the selection itself.
- Virchow2 (ViT-H/14) is EAF-compatible, but it re-encodes only k=25 tiles (about 10% of EAGLE time). It would need a
  new Tile-EAF forecaster plus LoRA distillation on HISTAI (days of GPU) for about 0.2 s/slide of saving.
- Therefore the combined setting tests complementarity: EAGLE's selector reduces how many tiles are encoded, EAF
  reduces the per-tile and slide-encoder cost. CHIEF selection goes in front of the already-trained EAF pipeline,
  with no new training.
- An "EAGLE + full CONCH" arm (eaf `none`/`tile`, CONCH meanpool or TITAN) was dropped because it mixes encoders
  without isolating either effect.
- Main comparison: EAGLE original vs the EAF pipeline on the same accuracy/time frontier.

**EAGLE + Virchow2 Tile-EAF** (`bl__eagle__k<k>_virchow2eaf__tile__meanpool`, user request 2026-10-19). The Virchow2 argument above
(a new forecaster plus LoRA distillation on HISTAI) was paid for this setting: Tile-EAF was trained on Virchow2 with the CONCH v1.5
recipe (source layer 2, 500 tiles per slide, 20 epochs; distillation prune layer 2, keep 15%, LoRA r8, 20 epochs).
- Same selection as the original (CTransPath + CHIEF top-k on the 2 MPP tiles) and the same tiles read from the WSI; only the
  class-token encoder changes: forecaster-guided token pruning at block 2 (keep 15% of the 256 patch tokens) + LoRA.
  Unweighted mean of the k class tokens, as in the original. No TITAN, no WSI-EAF (EAGLE's aggregator is the mean).
- Checkpoints: `checkpoints/frozen/virchow2/tile_eaf/src02_keep15/{best.pt,forecaster.pt,provenance.json}`; sha256 pinned in
  `efficiency.VIRCHOW2_EAF_*` and verified before inference. Forecaster val rho 0.773 / top-10% recall 0.609; distillation best
  val loss 0.0604 (CONCH: 0.0359).
- Preprocessing: the student's THUNDER Virchow2 transform equals EAGLE's timm transform (repr checked at export, tensors
  max abs diff 0.0); the THUNDER full Virchow2 equals EAGLE's bit for bit (cosine 1.000000).
- Caveat: the student was distilled on 20x HISTAI tiles (512 px); EAGLE feeds it 2 MPP tiles (about 5x). On real
  UCLA tiles its class token has cosine 0.86 to the full Virchow2's at 2 MPP and 0.90 at 20x (12 tiles each); the k=25 slide
  embedding has cosine 0.97 to the original's (2 slides, norm ratio 1.00). Exports match the original to cosine 1.00000
  when the original recipe is re-run on CPU (so selection and tile reading are identical).
- Export: `export_baseline_embeddings.py --method eagle --budgets 25 100 400 --eaf tile --readout meanpool --reencoder
  virchow2_eaf --wsi-dir <wsi_dir>` (fp16 autocast on GPU; GPU fp16 vs CPU fp32 cosine 0.99999).
- UNI2-h (the other EAGLE encoder) is not part of this setting: its forecaster reached only rho 0.534 / recall 0.394.

```bash
python scripts/ops/gpu_job.py --name eagle_<key> --out-dir $EAF_WSI_ROOT/results/gpu_jobs/eagle_<key> -- \
  python scripts/features/cache_lowres_tiles.py --cache-key <key> --encoder ctranspath --target-mpp 2 \
   --wsi-dir <wsi_dir> --trident-dir <trident_patches_dir> --scores eagle
# original EAGLE (Virchow2, gated HF) and +EAF
python scripts/ops/gpu_job.py --name eagle_v2_<key> --out-dir $EAF_WSI_ROOT/results/gpu_jobs/eagle_v2_<key> -- \
  python scripts/features/export_baseline_embeddings.py --cache-key <key> --method eagle --budgets 25 \
   --eaf none --readout meanpool --reencoder virchow2 --wsi-dir <wsi_dir> --device cuda:0
python scripts/ops/gpu_job.py --name eagle_eaf_<key> --out-dir $EAF_WSI_ROOT/results/gpu_jobs/eagle_eaf_<key> -- \
  python scripts/features/export_baseline_embeddings.py --cache-key <key> --method eagle --budgets 25 \
   --eaf tile_wsi --readout titan --device cuda:0
# EAGLE + Virchow2 Tile-EAF (same tiles as the original, student class token)
python scripts/ops/gpu_job.py --name eagle_v2eaf_<key> --out-dir $EAF_WSI_ROOT/results/gpu_jobs/eagle_v2eaf_<key> -- \
  python scripts/features/export_baseline_embeddings.py --cache-key <key> --method eagle --budgets 25 100 400 \
   --eaf tile --readout meanpool --reencoder virchow2_eaf --wsi-dir <wsi_dir> --device cuda:0
```

### EAGLE + Virchow2 Tile-EAF: results (2026-10-20/22)

Exported and evaluated on every benchmark (all slides, 0 skipped): panel, Valentino survival, SURGEN, TCGA classification, TCGA survival, TCGA -> CPTAC, Valentino-BRAF
(136 slides), CPTAC extended (1243 slides). Same probe, splits and evaluators as the other arms (baselines go through the EAF slot via `--cache-override-eaf`).
Mean primary metric over the tasks of each benchmark, EAGLE original -> EAGLE + Virchow2 Tile-EAF, per k; delta = V2-EAF minus original. For the first six rows the
bracket is a 95% bootstrap over tasks (5000 draws, seed 0), computed offline from `results/wsi_baselines_v1/frontier/frontier_tasks.csv` (not stored); for BRAF and
CPTAC extended only the mean delta is given.

| benchmark (tasks) | k25 | k100 | k400 |
|---|---|---|---|
| panel (6) | 0.788 -> 0.777, -0.011 [-0.023, +0.003] | 0.796 -> 0.787, -0.010 [-0.020, 0.000] | 0.793 -> 0.787, -0.006 [-0.016, +0.003] |
| TCGA classification (21) | 0.682 -> 0.675, -0.007 [-0.015, +0.002] | 0.689 -> 0.681, -0.008 [-0.015, 0.000] | 0.694 -> 0.691, -0.003 [-0.009, +0.002] |
| TCGA survival (6, PFI) | 0.597 -> 0.592, -0.005 [-0.007, -0.004] | 0.611 -> 0.605, -0.006 [-0.014, +0.003] | 0.617 -> 0.614, -0.003 [-0.011, +0.005] |
| TCGA -> CPTAC (12) | 0.634 -> 0.616, -0.017 [-0.035, -0.002] | 0.638 -> 0.601, -0.036 [-0.068, -0.009] | 0.660 -> 0.627, -0.033 [-0.071, -0.004] |
| SURGEN (4) | 0.750 -> 0.722, -0.028 [-0.055, 0.000] | 0.768 -> 0.743, -0.024 [-0.051, +0.002] | 0.747 -> 0.735, -0.012 [-0.023, -0.003] |
| Valentino survival (2) | 0.538 -> 0.500, -0.038 | 0.561 -> 0.528, -0.033 | 0.559 -> 0.545, -0.015 |
| Valentino-BRAF (5) | 0.746 -> 0.742, -0.004 | 0.762 -> 0.754, -0.008 | 0.741 -> 0.734, -0.007 |
| CPTAC extended (19) | 0.633 -> 0.625, -0.008 | 0.634 -> 0.625, -0.009 | 0.626 -> 0.616, -0.010 |

Reading: the pruned student costs 0.003-0.011 mean metric on the panel, TCGA classification/survival, BRAF and CPTAC extended, and more on TCGA -> CPTAC
(-0.017 .. -0.036, CI below 0 at every k, 8-9 of 12 tasks worse) and on the two small survival/SURGEN groups. EAGLE original is at or above Full on SURGEN,
BRAF and TCGA -> CPTAC (k400) and at or below Full on the panel, TCGA and Valentino survival; almost none of these differences is significant.
EAGLE + V2-EAF stays below Full and EAF on the panel (0.777-0.787 vs 0.820 / 0.814). The distillation resolution mismatch above (20x vs about 5x) is a possible cause of the larger
external loss, not a tested one. No timing was measured for this arm (the timing benchmark still fails on the grid budget, `budget_ratio` with `None`).
EAGLE original vs Full is not an encoder-matched comparison (Virchow2 1280-d mean-pool vs CONCH v1.5 + TITAN 768-d): the original EAGLE embeddings have a larger norm
(about 29 vs 16 on 40 BRAF slides) and the probe is unscaled with a fixed C, so regularisation differs between arms; no control (CONCH mean-pool, scaled probe,
Virchow2 on all tiles) was run.

## Timing & frontier (C)

**Timing.** `scripts/evaluation/run_wsi_efficiency_benchmark.py` times per-slide end-to-end inference on the
32-slide HISTAI efficiency holdout (`configs/registry/efficiency/wsi_efficiency_v1_holdout.csv`).

- Arms: `full__<eaf>__<readout>` (FF=`full__none__titan`, EF=`full__tile__titan`, EE=`full__tile_wsi__titan`) and
  `bl__<method>__<knob>__<eaf>__<readout>`; optional `@default`/`@opt` profile suffix; `full_opt` = `full__none__titan@opt`.
- Stages timed: selector (pre-pass for eagle and cluster_k, with their own WSI read; coordinate selection for
  random_k/grid; feature selection after full encoding for ttis) -> CONCH v1.5 (or Tile-EAF src02_keep15) on the tiles actually encoded ->
  TITAN / WSI-EAF src01_keep15 pruned TITAN / mean-pool.
- `bl__eagle__k<k>_virchow2__none__meanpool` (original EAGLE): pre-pass (STAMP read + Canny + CTransPath + CHIEF +
  top-k) -> Virchow2 on the k selected 2 MPP tiles already in memory from the pre-pass (no re-read, no zoom-in) ->
  mean. `n_tiles` stays the 20x tile count; `n_tiles_encoded` = k.
- `bl__eagle__k<k>_virchow2eaf__tile__meanpool` (EAGLE + Virchow2 Tile-EAF): the same pre-pass and in-memory 2 MPP tiles,
  encoded by the Virchow2 Tile-EAF student (`ModelBank.tile_encoder`, kind `virchow2eaf`; the tile pruning hook as for the
  CONCH Tile-EAF arms) -> mean. Not timed yet.
- `bl__cluster_k__r<ratio>_s724__<eaf>__titan` (Yottixel): pre-pass (`efficiency.cluster_k_prepass`: open the WSI,
  mean RGB at 5x of every TRIDENT tile, mosaic k-means) -> encoding of the selected tiles only. Like eagle, the WSI
  open + 5x read is reported in `selector_read_seconds`, excluded in `compute` mode and included in `read` mode.
- Profiles, applied to every arm: `default` (production precision, fp16 autocast) and `opt` (optimized dense
  baseline: bf16, forced fused SDPA flash/mem-efficient, merged LoRA, `torch.compile` of the tile encoder).
- Modes: `compute` (tiles pre-read in memory) and `read` (WSI reading inside the timed window).
- Protocol: weights preloaded, warmup + compile on the first slide, per-slide median of `--measured-runs` repeats.
- Outputs: `$EAF_WSI_ROOT/results/wsi_baselines_v1/timing/<run>/` (`per_slide_metrics.csv`, `timing_runs.csv`,
  `summary.csv`, `latency_by_tiles.csv`, `environment.json`, `provenance.json`).
- Real runs need an idle GPU via `scripts/ops/gpu_job.py`; `--smoke` allows a shared GPU and labels output SMOKE.

**Frontier.** `scripts/evaluation/make_baseline_frontier.py` scans complete evaluator runs under
`results/wsi_evaluation/{tcga_classification,tcga_survival,tcga_cptac_external,pathobench_panel,pathobench_extension}`,
joins timing, and writes `results/wsi_baselines_v1/frontier/{frontier.csv,pareto.csv,frontier_<benchmark>.png,README.md}`:
method, knob, eaf, readout, median s/slide (compute/read x default/opt), speedup vs full and vs full_opt, mean primary
metric (AUROC / macro-AUROC / Uno C) over tasks with 95% task-bootstrap CI and paired delta vs full. Plot: colour =
method; dashed = original, dash-dot = +Tile-EAF, solid = +Tile-EAF+WSI-EAF; Pareto front in black.

```bash
python scripts/ops/gpu_job.py --name eff_<run> --out-dir $EAF_WSI_ROOT/results/gpu_jobs/eff_<run> -- \
  python scripts/evaluation/run_wsi_efficiency_benchmark.py --run-name <run> --arms FF EF EE <bl__ arms...> --profiles default opt
python scripts/evaluation/make_baseline_frontier.py
```

## EAF ablations (`cls_topk`, `rand_tok`)

**Why.** WSI-EAF prunes TITAN's own tokens with a trained forecaster. Reviewers will ask whether a training-free
score at the same point does as well. These ablations answer that; they are not WSI competitors.
- **Closest prior art.** Use this list to place EAF's novelty claim (literature review, 2026-10-09):
  - ToP (KDD'23) distils final-layer token rankings into early-layer pruning in BERT. It fine-tunes the backbone
    with task labels.
  - MAP (arXiv 2608.06411, concurrent) trains a lightweight predictor of middle-layer LLM attention to prune visual
    tokens early.
  - DynamicViT (NeurIPS'21) uses learned predictors with distillation, trained end to end.
  - LearnPruner (ICLR'26) replaces CLS-attention importance with a learned module and argues that CLS attention is
    unreliable.
  - FastV (ECCV'24) is training-free: it prunes from layer K by layer-K attention.
  - Related work only: token merging and fusion (ToMe, ICLR'23; EViT's fused token, ICLR'22).
- **What EAF should claim instead.** EAF should not claim "predict late attention to prune early" in general. Its
  defensible claims are:
  - a separate forecaster on a frozen foundation model, trained label-free with final CLS attention as target;
  - a two-stage tile-to-slide hierarchy;
  - long, variable-length bags with 2D ALiBi;
  - general-purpose frozen embeddings evaluated on many tasks.
- **Key ablation.** The WSI-EAF forecaster must beat `cls_topk`: the same block, the same 15% budget, raw CLS
  attention. If `cls_topk` matches EAF, the forecaster adds nothing.

**Setup.** Code: `src/models/wsi/token_baselines.py`. Tests: `tests/test_token_baselines.py`.
- Frozen vanilla TITAN weights.
- Blocks 0..l run dense. Pruning happens once, on block l's output. Blocks l+1..5 and the readout run on the kept
  set. CLS is never pruned. Both reuse WSI-EAF's pruned-blocks forward, so the ALiBi bias is re-sliced exactly.
- l is read from the frozen WSI-EAF `src01_keep15` checkpoint, never hardcoded. Its `prune_layer` is unset, so the
  value is the forecaster's `titan_hidden_layer`, which is 1. Helper: `wsi_eaf_prune_geometry`.
- Budget: `max(1, round(0.15 * n_patches))` tiles, computed per slide, with WSI-EAF's rounding. EViT itself uses
  `ceil`, which differs by at most one token.
- Inputs: eaf `tile` (the Tile-EAF pruned CONCH cache that WSI-EAF reads) or `none` (full CONCH, where that cache
  exists). Readout: `titan` only.
- Representation ids: `bl__cls_topk__r0.15__<eaf>__titan` and `bl__rand_tok__r0.15_s<seed>__<eaf>__titan`.
- Timing arms use the same ids. Every tile is encoded, and the scorer runs inside the timed TITAN call.
- **No LoRA (user decision, 2026-10-09).** The ablations are training-free. WSI-EAF keeps its own LoRA, as frozen.

**Readout finding (CLS vs pooler).** In the cached TITAN code (`MahmoodLab/TITAN@dac6773`, `vision_transformer.py`,
`attentional_pool="parallel"`), the slide embedding is **not** the CLS token:
- `encode_slide_from_patch_features` calls `vision_encoder(..., no_proj=True)`.
- That returns `attn_pool_contrastive`: a 1-query, 8-head `nn.MultiheadAttention` over the final LayerNorm-ed
  tokens, CLS included, with no ALiBi.
- The 128-query `attn_pool` output is computed and then discarded.
- The CLS token is a trained global token from iBOT pre-training. The WSI-EAF forecaster's target is its
  final-layer attention row (`titan_attention.py`, `global_token_index=0`).
- `cls_topk` keeps CLS-row attention at block l: the published EViT/FastV score and the same query as EAF's target,
  so the ablation stays like-for-like.
- **Open question:** should the forecaster target be the readout query's attention (`attn_pool_contrastive`)
  rather than the CLS row?

| id | operation at block l | reference (commit, licence) |
|---|---|---|
| `cls_topk` | top-k by the block's own CLS attention row: softmax over all keys with the ALiBi bias, then averaged over heads, as in EViT's `attn[:, :, 0, 1:].mean(1)`. q/k come from a forward hook on `blocks[l].attn.qkv`, so nothing is recomputed | youweiliang/evit `5ca95a7`, Apache-2.0 |
| `rand_tok` | uniform random subset: `torch.rand` with a `torch.Generator` seeded per slide, then top-k | -- |

Placement: upstream EViT/FastV score inside block l. Here the pruning is applied to block l's output, using that
block's own attention, so that blocks 0..l are exactly as dense as in WSI-EAF. The only difference is that block l's
MLP runs on all tokens.

**Checks** (`tests/test_token_baselines.py`, a tiny TITAN built from TITAN's own cached `vision_transformer.py`,
CPU): keep=1.0 equals vanilla; the kept count equals `round(0.15 n)`; `rand_tok` is seeded; timing arm ids parse,
and the scorer is timed inside `wsi_latency_seconds`.

On real TITAN (UCLA S63, 584 tiles, CPU): keep=1.0 against vanilla differs by 2e-6 single-threaded, and up to 1e-2
(cosine 0.99998) with 8 threads, because pruning reorders tokens and multithreaded CPU attention is not
order-invariant in float32. CPU smoke at keep 0.15, eaf `tile`, cosine to vanilla TITAN on the same tiles / to the
cached WSI-EAF `src01_keep15` embedding / median CPU s (vanilla s):

| slide (tiles) | cls_topk | rand_tok s0 | WSI-EAF vs vanilla |
|---|---|---|---|
| TCGA-22-5478 (2848; vanilla 2.1 s) | .975 / .963 / 1.3 | .989 / .974 / 1.8 | .984 |
| TCGA-33-4538 (9055; vanilla 23.7 s) | .968 / .965 / 12.6 | .983 / .968 / 16.2 | .978 |

Embedding fidelity is not downstream accuracy. Still, at this budget raw CLS-attention top-k is *less* faithful to
vanilla TITAN than a random subset. A likely cause is CLS attention concentrating on a few tokens; this needs
checking. CPU timings are noisy, and GPU timing goes through the efficiency benchmark.

```bash
python scripts/features/export_baseline_embeddings.py --cache-key ucla_lung_v1 --method cls_topk --budgets 0.15 \
    --eaf tile --readout titan --device cpu --limit 3 --out-root <scratch>      # smoke
python scripts/ops/gpu_job.py --name tok_cls_cptac --out-dir $EAF_WSI_ROOT/results/gpu_jobs/tok_cls_cptac -- \
    python scripts/features/export_baseline_embeddings.py --cache-key cptac_v1 --method cls_topk --budgets 0.15 \
    --eaf tile --readout titan --device cuda:0
# rand_tok: --seeds 0 1 2 ; timing: --arms bl__cls_topk__r0.15__tile__titan bl__rand_tok__r0.15_s0__tile__titan
```

Each record's metadata carries `wsi_tokens_kept`. `provenance.json` records the prune block and the source
checkpoint with its sha256.

## TC-SSA (original only, per-task trained aggregator)

Code: official model vendored verbatim in `third_party/tc_ssa/` (github.com/OzzyChen97/TC-SSA @ `fbadc98`, MIT;
`SOURCE.txt` has file sha256s); recipe and wiring in `src/wsi_pipeline/tc_ssa.py`; runner
`scripts/evaluation/evaluate_tc_ssa.py`.

- **Model** (`moe_compressor.py` L56-176, `wsi_classifier.py` L28-81): linear gate D->K, softmax, top-2 (`top_k=2`),
  Gaussian logit noise 0.1 in training, slot = routing-weighted mean of its patches (`delta=1e-9`), per-slot expert
  MLP D->512->D (GELU, dropout 0.25, LayerNorm, residual), mean over slots, classifier LN -> 512 -> GELU -> dropout 0.3
  -> classes. Aux loss = switch (K sum P_i f_i) + 0.5 entropy + 1e-4 z-loss. K = 32 (README "Model Configuration").
- **Recipe** (README "MIL Classification" command + `tools/train.py` defaults L97-161, loop L166-260, L433-594): one
  slide per step, grad accumulation 8, AdamW lr 1e-4 wd 1e-5, CE + 0.1 aux, ReduceLROnPlateau on validation AUC
  (factor 0.5, patience 5, min 1e-6), early stopping patience 15 on validation AUC, max 100 epochs, best-validation-AUC
  checkpoint, fp16 AMP on CUDA (docstring example `--use_amp`). No feature normalisation (`src/data/dataset.py`).
- **Features = the official MIL ones (UNI v1, user decision 2026-10-09).** The arXiv text only says "CONCH" (VQA) and
  an encoder ablation "with the UNI encoder"; the code pins the MIL features: README L157-172 (UNI baseline rows =
  ABMILX Table 1/2) and L188 ("UNI (MIL/PANDA)", 1024-d), `tools/eval.py` L12 and `tools/preprocess/prepare_data.py`
  L6 read `CPathPatchFeature/<ds>/uni/pt_files` (Dearcat/CPathPatchFeature = the ABMILX features). ABMILX
  (arXiv:2506.02408 App. B.2; DearCaat/E2E-WSI-ABMILX @ `cb0fd82`): CLAM tissue patching, non-overlapping 256x256 at
  20x (App. B.2 "Two-Stage Framework"), `CLAM/models/builder.py` L48-55 = UNI **v1**
  (`MahmoodLab/UNI`, ViT-L/16, 307M, Mass-100K; not UNI2-h): `timm vit_large_patch16_224, init_values=1e-5,
  num_classes=0, dynamic_img_size=True` -> pooled CLS after the final norm, 1024-d; transform
  (`utils/transform_utils.py` L3-12, `constants.py` L1-2/L17-21, `extract_features_fp.py` L76): `Resize(224)`
  (bilinear), `ToTensor`, ImageNet mean/std. Ours (`baseline_external._uni_model`, weights `MahmoodLab/UNI@b55a5ec`,
  local HF cache): identical model/transform; grid = exact 2x2 split of our TRIDENT 512 px @ 20x tissue tiles (256
  px @ 0.5 MPP, the same tissue mask as every other arm, read at level 0 + bicubic to 256 px, as for GigaPath-Flash),
  fp16 cache `caches/tile_eaf/<key>/uni@0.5mpp` built by `scripts/features/cache_lowres_tiles.py --encoder uni
  --target-mpp 0.5`. Residual difference: TRIDENT vs CLAM tissue segmentation.
- **Deviations (documented in each run's `tc_ssa_provenance.json`).**
  - The official script validates (scheduler, early stopping, checkpoint) on the csv it reports, i.e. on test. Here the
    validation set is an inner case-grouped stratified 20% of each fold's train samples (`StratifiedGroupKFold(5)`,
    fold 0, seed = panel `classification_seed` 42); the test fold is predicted once with the best model, as in
    `tools/train_panda.py`.
  - Case-level tasks: the bag of a case is the concatenation of its slides' tiles (the panel mean-pools slide
    embeddings for the linear-probe arms).
- **Protocol.** Exactly `pathobench_panel_v1`: official folds, samples, pooled out-of-fold primary metrics,
  case-clustered paired bootstrap against `full` in the same run, same result schema. Implemented as a per-rep head
  hook (`pathobench_panel.REP_FITTERS`), so only the head of `bl__tc_ssa__slots32__none__mil` changes. Results land
  in `results/wsi_evaluation/pathobench_panel/pathobench_panel_v1/<ts>__full_vs_bl__tc_ssa__slots32__none__mil/` and
  `make_baseline_frontier.py` picks them up (readout `mil`, marker `^`).
- **Scope.** BRACS (2 tasks), MUT-HET-RCC (3), UCLA (1). Valentino's panel tasks are excluded by the frozen eligibility
  rule (minority < 10 cases), its other tasks are survival. Not evaluated: TCGA benchmarks and `external_v1` (trains on
  TCGA, no TCGA per-tile cache), survival (no survival head), SURGEN (not in the original-arm dataset list).
- **Timing.** `efficiency` arm `bl__tc_ssa__slots32__none__mil`: UNI v1 encoding of every native tile (2x2 split of
  the 20x tiles, `NATIVE_GRID_METHODS`, own transform) + the TC-SSA forward of a randomly initialised model of the
  official size, `input_dim` 1024 (cost does not depend on the weights).

```bash
# UNI tile caches (one GPU job each; wsi dir = datasets.toml raw_path). ~2.45 KB/tile (fp16 1024-d + attention).
W=$EAF_WSI_ROOT/datasets/downstream/wsi_level
for k in ucla_lung_v1:wsi bracs_v1:histoimage.na.icar.cnr.it/BRACS_WSI mut_het_rcc_v1:wsi; do
  python scripts/ops/gpu_job.py --name tcssa_uni_${k%%:*} --out-dir $EAF_WSI_ROOT/results/gpu_jobs/tcssa_uni_${k%%:*} -- \
    python scripts/features/cache_lowres_tiles.py --cache-key ${k%%:*} --encoder uni --target-mpp 0.5 \
      --wsi-dir $W/${k%%:*}/${k#*:} --trident-dir $W/${k%%:*}/artifacts/trident/20x_512px_0px_overlap/patches || break
done
python scripts/evaluation/evaluate_tc_ssa.py --dry-run
python scripts/ops/gpu_job.py --name tcssa --out-dir $EAF_WSI_ROOT/results/gpu_jobs/tcssa -- \
    python scripts/evaluation/evaluate_tc_ssa.py --device cuda:0
```

## GigaPath-Flash (original only, own pipeline)

**Why.** A lighter whole-slide foundation model is the obvious alternative to "make CONCH v1.5 + TITAN cheaper".
GigaPath-Flash runs in its own original pipeline (not filtered by CONCH/TITAN compatibility) and sits on the same
accuracy vs per-slide-time frontier. "+EAF" is not applicable: there is no trained Tile-EAF / WSI-EAF for its encoders.

Code: `src/wsi_pipeline/baseline_external.py` (`load_tile_encoder("gigapath_flash")`, `load_slide_encoder`,
`slide_embed_fn`, `split_2x2`). It calls the official `gigapath` package: prov-gigapath @ `55431e0`, installed into
eaf_env with `python -m pip install --no-deps "git+https://github.com/prov-gigapath/prov-gigapath@55431e04ff853a08f752a0ba42e6e9c48e60c776" fairscale`.
Weights: HF `prov-gigapath/prov-gigapath-flash` rev `685a3c8` (`pytorch_model.bin` tile, `slide_encoder.pth` slide), Apache-2.0,
model card "research use only", gated with auto-approval (accept the terms on HF, then `HF_TOKEN`). Weights load from the
pinned revision in the HF cache; the official `hf_hub:` path is not used because it force-downloads into `~/.cache/slide_encoder.pth`,
which collides with Prov-GigaPath's file of the same name.

Checked against the official code (`gigapath/` at `55431e0`) and the model card (rev `685a3c8`):

| step | official | here |
|---|---|---|
| magnification | 0.5 MPP (`demo/1_slide_mpp_check.py` L12-14, `run_gigapath.ipynb`) | 0.5 MPP = 20x |
| tiles | 256 px (`pipeline.py` L55 `tile_size=256`; `slide_encoder.py` L87 `tile_size=256`) over the official foreground tiler | **exact 2x2 split** of the TRIDENT 512 px @ 20x tissue tiles (`split_2x2`): same tissue mask as every other arm; read at level 0 and bicubic-resized to 256 px like the CONCH caches |
| transform | Resize 256 bicubic, CenterCrop 224, ImageNet mean/std (`pipeline.py` L106-115; model card L105-112) | same |
| tile encoder | `gigapath_tile_enc_dinov2s`: ViT-S/16, 384-d, 12 layers, 6 heads, SwiGLU, LayerScale, CLS (`tile_encoder.py` L26-52), `create_model` (L55-95) | same function on the pinned file |
| precision | fp16 autocast for tiles and slide (`pipeline.py` L158, L186) | same on CUDA (timing `opt` profile: bf16) |
| slide encoder | `create_model(..., "gigapath_slide_enc12l384d", 384)` (model card L128-130; `slide_encoder.py` L274-279), LongNet 12L/384d/16 heads, `flash_attention=True` (`torchscale/model/LongNetConfig.py` L91-104) | same |
| positions | `pos = floor(coord / 256)`, x * 1000 + y (`slide_encoder.py` L167-180) | coords in **20x pixels** = level-0 x 256 / sub-tile level-0 size |
| readout | `global_pool=False` default -> final LayerNorm, CLS (`slide_encoder.py` L90, L215-221); `pipeline.py` `run_inference_with_slide_encoder` returns `last_layer_embed` (L187-189) | last-layer CLS, 384-d |

Deviations (documented, deliberate):
- **Coordinates.** The official tiler writes level-0 coordinates (`preprocessing/data/create_tiles_dataset.py` L313-317), and they
  go to the slide encoder unchanged. On 20x-scanned slides that is the same as 20x pixels. On 40x slides level-0 coordinates
  would make adjacent 256 px tiles 2 positions apart, so we pass 20x pixels (adjacent tiles = adjacent positions, the
  `tile_size=256` design).
- **Tiling.** We use TRIDENT's tissue mask (2x2 sub-tiles) instead of the official foreground/occupancy tiler, so all arms see
  the same tissue. A sub-tile may be mostly background where the official tiler would drop it.
- **Attention kernel.** LongNet's dilated attention needs `flash_attn_func`. eaf_env has no `flash_attn` package (2.8.3 exists
  only in the user-site Python 3.9). Without it, `baseline_external.attention_kernel()` installs an exact torch softmax + logsumexp
  stand-in (same outputs; unit-tested against SDPA). The kernel used is recorded in provenance. Timings with the stand-in are
  slower than with flash_attn, which disadvantages GigaPath-Flash on time: install flash_attn into eaf_env before the
  final timing run.
- Loading builds the official 1000x1000 sin-cos `pos_embed` buffer (about 8.7 GB peak host RAM at load time).

Outputs:
- Tile cache `caches/tile_eaf/<key>/gigapath_flash@0.5mpp/` (TileCacheSpec `gigapath_flash`, 256 px @ 0.5 MPP, built by
  `cache_many_slides`). `_coords/<slide>.npyd` holds the 2x2 sub-tile coords and the sub-tile `patch_size_level0`.
- Slide embeddings `caches/wsi_eaf/<key>/bl__gigapath_flash__all__none__longnet/` (`fm_output.v1`, `provenance.json`,
  `selection.csv`; `n_selected` = every native tile).
- Timing arm `bl__gigapath_flash__all__none__longnet`: the native-grid tiles (own transform, own pre-read), then ViT-S, then
  LongNet. `n_tiles` stays the 20x tile count; `n_tiles_encoded` = 4x. If the weights are missing or gated, the arm is a
  `skipped:` row.

```bash
python scripts/ops/gpu_job.py --name gpf_<key> --out-dir $EAF_WSI_ROOT/results/gpu_jobs/gpf_<key> -- \
  python scripts/features/cache_lowres_tiles.py --cache-key <key> --encoder gigapath_flash --target-mpp 0.5 \
   --wsi-dir <wsi_dir> --trident-dir <trident_patches_dir>
python scripts/ops/gpu_job.py --name gpf_emb_<key> --out-dir $EAF_WSI_ROOT/results/gpu_jobs/gpf_emb_<key> -- \
  python scripts/features/export_baseline_embeddings.py --cache-key <key> --method gigapath_flash --eaf none \
   --readout longnet --device cuda:0
# timing: add bl__gigapath_flash__all__none__longnet to --arms of run_wsi_efficiency_benchmark.py
```

Evaluate through the same `--cache-override-*` flags as every `bl__` directory. The evaluators compare against Full TITAN,
and the embedding dimension (384) differs, which is fine for linear probes.

## Considered but not evaluated

| method | reference | why not evaluated |
|---|---|---|
| DTC-WSI | Rahman et al., MIDL 2026, PMLR 315:3846-3865, https://proceedings.mlr.press/v315/rahman26b.html | No official code. It learns a per-task importance MLP on the MIL input, in front of an ABMIL head, which falls outside the frozen-encoder + light-head protocol. It was validated only down to 40% retention |
| SLIM / SLICEChat | Bozkurt, Erdem et al., NeurIPS 2025 GenAI4Health workshop; arXiv:2609.24894 | Closest idea (token pruning inside a slide encoder on frozen CONCH v1.5 features), but trained end-to-end for slide VQA. No general slide-embedding weights |
| TAP-Path | arXiv:2609.04071 | In-tile-encoder block and token pruning on Virchow2, with a task head. No code; only FLOPs are reported |
| PathCTM | Ge et al., ICML 2026 (arXiv:2605.19491) | Low-to-high magnification search with per-task training. No weights |
| SASHA | NeurIPS 2025 (arXiv:2507.05077) | Deep-RL sampler trained per task |
| ZoomMIL | Thandiackal et al., ECCV 2022 | Differentiable top-K zoom, trained per task |
| RLogist | AAAI 2023 (arXiv:2212.01737) | RL observation path, trained per task |
| ADMIL | arXiv:2608.22066 | Distils ABMIL attention into a per-task PriorNet. No code |
| XMAG | arXiv:2509.23097 | A new distilled 5x encoder, not TITAN-compatible. No weights |
| LitePath | arXiv:2602.14010 | A distilled small FM plus a task-specific patch selector. No code |
| ToMe | Bolya et al., ICLR 2023 | Token merging needs architectural changes to TITAN: merged tokens get new positions in the 2D ALiBi bias, plus proportional attention in every later block and the pooler |
| EViT (fused token) | Liang et al., ICLR 2022 | The fused inattentive token needs a new coordinate and a new ALiBi bias row in TITAN. EViT's CLS-attention selection is kept as the `cls_topk` ablation |
| FOCI | Jung et al., arXiv:2605.12575 (2026) | A selection-headroom readout for a frozen MIL, not an acceleration method. A ~130K-parameter selector is trained per MIL backbone on the classifier's own outputs and scores the features of all tiles, so the tile encoder is not saved. No code, and several loss weights and the temperature are not in the paper text. As a per-task original-only arm it would cover only the 6 BRACS / MUT-HET-RCC / UCLA tasks, like TC-SSA. Excluded by the user 2026-10-19 |
| InfoDPP-PAC | Mittal et al., arXiv:2608.23574 (2026) | Patch selection by Gaussian-process relevance plus a log-det (DPP) diversity term, with an adaptive stopping rule. No code and no downstream evaluation (selection quality on 202 HISTAI GI slides only). It needs every tile encoded first and a teacher built from training-split prototypes |
