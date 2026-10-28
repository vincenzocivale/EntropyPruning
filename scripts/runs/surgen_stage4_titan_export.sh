#!/usr/bin/env bash
# SURGEN stages 4-5: wait for the Tile-EAF pruned cache, then Full TITAN cache and WSI-EAF export (sequential, nice 19).
# SURGEN needs patch_size_level0=2048 for both (TRIDENT lattice step; see results/audits/surgen_patch_geometry).
set -eo pipefail
source /data2/home/vcivale/miniconda3/etc/profile.d/conda.sh; conda activate eaf_env
set -u
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI PYTHONPATH=/data2/home/vcivale/projects/imaging/EAF
cd /data2/home/vcivale/projects/imaging/EAF
P=$EAF_WSI_ROOT/logs/surgen_v1_precompute
S3=$(ls -t $P/stage3_eaf_tile_*.log | head -1); gone=0
echo "[$(date -Is)] waiting for STAGE3_EAF_TILE_DONE"
while ! grep -q STAGE3_EAF_TILE_DONE $P/stage3_eaf_tile_*.log 2>/dev/null; do
  if pgrep -f "scripts/eaf.py cache tile" >/dev/null; then gone=0; else gone=$((gone+1)); fi
  [ $gone -ge 10 ] && { echo "stage3 not running and not done: abort"; exit 1; }
  sleep 60
done
echo "[$(date -Is)] starting Full TITAN cache"
nice -n 19 python scripts/features/cache_wsi_teacher.py --tile-cache-dir $EAF_WSI_ROOT/caches/tile_eaf/surgen_v1/conch_v15 \
  --output-dir $EAF_WSI_ROOT/caches/wsi_eaf/surgen_v1/titan --model titan --storage-dtype float16 --patch-size-level0 2048
echo "[$(date -Is)] starting WSI-EAF export"
nice -n 19 python scripts/features/export_wsi_eaf_embeddings.py --dataset-key surgen_v1 --variant eaf_final --cohorts '' --device cuda:0 --patch-size-level0 2048
echo "STAGE45_DONE [$(date -Is)]"
