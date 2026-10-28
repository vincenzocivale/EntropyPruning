#!/usr/bin/env bash
# SURGEN stage 3: Tile-EAF pruned (src02_keep15) tile cache. Only this GPU stage; stops at STAGE3_EAF_TILE_DONE.
set -eo pipefail
source /data2/home/vcivale/miniconda3/etc/profile.d/conda.sh; conda activate eaf_env
set -u
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI PYTHONPATH=/data2/home/vcivale/projects/imaging/EAF
cd /data2/home/vcivale/projects/imaging/EAF
P=$EAF_WSI_ROOT/logs/surgen_v1_precompute
echo "[$(date -Is)] starting Tile-EAF pruned tile cache"
python scripts/eaf.py cache tile --data-root $EAF_WSI_ROOT --slides $P/slides.csv --coords-registry $P/coords_registry.csv \
  --output-dir $EAF_WSI_ROOT/caches/tile_eaf/surgen_v1/conch_v15__pruned_src02_keep15 \
  --pruned-adapter-ckpt $EAF_WSI_ROOT/checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt \
  --prune-layer 2 --keep-ratio 0.15 --input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 \
  --storage-dtype float16 --dataset surgen_v1 --num-workers 8
echo "STAGE3_EAF_TILE_DONE [$(date -Is)]"
