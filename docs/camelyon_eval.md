# CAMELYON16/17 evaluation (`wsi_eval_camelyon_conch15_titan`)

Paper role: slide-task coverage (gap P1) and Fig. 7 (tumour-region retention, lesion-size stratification).
The data and download are described in `docs/datasets/camelyon.md`. Registry entries: `wsi_eval_camelyon_conch15_titan`
(variants `c16_metastasis`, `c17_slide`, `c16_to_c17_binary`, `tumour_retention`) and `wsi_baselines_v1` (arms).

## Pipeline (`scripts/runs/camelyon_eval_driver.sh`, detached, resumable)

```bash
cd /data2/home/vcivale/projects/imaging/EAF; export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI
nohup setsid nice -n 19 bash scripts/runs/camelyon_eval_driver.sh > $EAF_WSI_ROOT/logs/camelyon_eval/driver.out 2>&1 < /dev/null &
cat $EAF_WSI_ROOT/logs/camelyon_eval/STATUS.txt; tail -f $EAF_WSI_ROOT/logs/camelyon_eval/driver.log   # monitor
pkill -s $(cat $EAF_WSI_ROOT/logs/camelyon_eval/driver.pid)                                          # stop
# restart = same launch command (stages with a marker in logs/camelyon_eval/done/ are skipped; caches resume per slide)
# KEYS="camelyon16" or STEPS="gpu" restrict a run
```

Order: CAMELYON16 (399 slides) first. CAMELYON17 (500 labelled slides, patients 000-099) starts only once
`logs/downloads/camelyon/DONE` exists. For each dataset:
1. CPU: `scripts/data/build_camelyon_manifests.py` -> `manifests/camelyon1{6,7}_v1/{slides,labels,annotation_strata,trident_custom_list}.csv`.
2. CPU: TRIDENT GrandQC segmentation (`trident_seg_cpu_fp32.py`, 2 shards x 1 worker) and coords (`wsi_preprocess.py`,
   20x / 512 px / 0 overlap, 4 workers) -> `datasets/.../camelyon1{6,7}_v1/artifacts/trident/`.
3. GPU, one `gpu_job.py` per stage, queued behind `cptac_v1_ext_gpu_chain.sh` and the project lock:
   Full CONCH v1.5 (`caches/tile_eaf/<key>/conch_v15`), Tile-EAF (`conch_v15__pruned_src02_keep15`), Full TITAN (`caches/wsi_eaf/<key>/titan`),
   WSI-EAF (`src01_keep15`), WSI-EAF kept tiles (`src01_keep15__selection`, `scripts/features/export_wsi_eaf_selection.py`),
   EF diagnostic (`bl__random_k__r1.00_s0__tile__titan` = Tile-EAF + Full TITAN), EAGLE scores (`eagle_scores@2mpp`), EAGLE original
   (`k{25,100,400}_virchow2`), EAGLE + Virchow2 Tile-EAF, EAGLE + CONCH EAF (`k*__tile_wsi__titan`), random_k 0.05/0.15/0.40,
   grid 2/3/4, cluster_k 0.05/0.15/0.40 (each with eaf none and tile_wsi), cls_topk r0.15, rand_tok r0.15 s0. TTIS is skipped (CPU cost).
4. CPU: `scripts/evaluation/evaluate_camelyon.py` and `scripts/analysis/camelyon_tumour_retention.py`.

CPU budget: nice 19, OMP/MKL/OPENBLAS/NUMEXPR = 4, at most 8 preprocessing workers, data loaders with 4 workers.

## Decisions

- **Geometry**: the current working-tree per-slide geometry, as in the CPTAC_ext rebuild (2026-10-20).
  - TRIDENT tiles are 20x / 512 px. CAMELYON slides are at 0.226-0.25 um/px, which falls in the 40x bucket, so each tile is 1024 px at level 0, resized to 512 px (0.5 MPP).
  - TITAN uses the per-slide lattice step for `patch_size_lv0` (1024). `--patch-size-level0` is never passed.
  - Slides at 0.226 um/px see about 7% less field of view than nominal (like OV in CPTAC).
- **Tile caches**: two standard passes. `cache_tile_dual.py` is untracked and was written for GigaPath; it is not validated for CONCH.
- **Tasks** (labels are used only by the heads):
  - `c16_metastasis`: official split.
  - `c17_slide`: patient-grouped stratified 5-fold CV over seeds 42-46, binary and 4-class.
  - `c16_to_c17_binary`: train on C16, test on C17.
- **Lesion strata**: each stratum (macro / micro / ITC) is scored against all negatives, on the same scores.
- **Metrics**: primary metric AUROC (macro-AUROC OvR for 4-class).
  - Head: Patho-Bench linear probe.
  - Delta vs Full: patient-clustered bootstrap, 2000 replicates, seed 42.
  - Non-inferiority: passes when the lower CI bound is above -0.02 (sensitivity -0.01), per `docs/paper_plan.md`.
- **Retention**: tumour area per tile is computed from the XML polygons (Tumor minus Exclusion) on the Full tile grid.
  - Reported as retention and enrichment over the kept budget, at any overlap and at >=50% tumour.
  - The 20 non-exhaustive C16 slides are excluded.
  - EAGLE `tile_wsi` selections are the selector's zoomed 20x tiles, before WSI-EAF's own 15% pruning.
- `configs/registry/datasets.toml`: the notes of `camelyon16` and `camelyon17` were updated, and availability left unchanged.

## Results

Results are written to `$EAF_WSI_ROOT/results/wsi_eaf/evaluation/wsi_eval_camelyon_conch15_titan/<variant>/seed_42/`:
`delta_vs_full.csv`, `summary_primary.csv`, `predictions.csv.gz`, `retention_*.csv`. Pending (pipeline launched 2026-10-21).
