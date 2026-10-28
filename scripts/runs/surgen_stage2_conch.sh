#!/usr/bin/env bash
set -eo pipefail
source /data2/home/vcivale/miniconda3/etc/profile.d/conda.sh; conda activate eaf_env
set -u
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI PYTHONPATH=/data2/home/vcivale/projects/imaging/EAF
cd /data2/home/vcivale/projects/imaging/EAF
P=$EAF_WSI_ROOT/logs/surgen_v1_precompute; W=$EAF_WSI_ROOT/datasets/downstream/wsi_level/surgen_v1
M=$EAF_WSI_ROOT/manifests/pathobench_readiness_v1/surgen/surgen_trident_custom_list.csv
S1=$(ls -t $P/stage1_seg_coords_*.log | head -1)
echo "[$(date -Is)] waiting for STAGE1_DONE in $S1"
while ! grep -q STAGE1_DONE "$S1"; do
  pgrep -f "scripts/features/wsi_preprocess.py" >/dev/null || { echo "stage1 ended without STAGE1_DONE: abort"; exit 1; }
  sleep 30
done
echo "[$(date -Is)] stage1 done, building slides/coords registry"
python scripts/runs/_precompute_helpers.py build-slides --manifest $M --wsi-dir $W/wsi/SR386_WSIs --out $P/slides.csv
python scripts/runs/_precompute_helpers.py build-coords-registry --job-dir $W/artifacts/trident --slides $P/slides.csv --out $P/coords_registry.csv --allow-missing ''
echo "[$(date -Is)] starting FULL CONCH tile cache (only this GPU stage)"
python scripts/eaf.py cache tile --data-root $EAF_WSI_ROOT --slides $P/slides.csv --coords-registry $P/coords_registry.csv \
  --output-dir $EAF_WSI_ROOT/caches/tile_eaf/surgen_v1/conch_v15 --encoder conch_v15 --early-layer 2 --input-mag 20 \
  --patch-size 512 --stride 512 --input-mpp 0.5 --storage-dtype float16 --dataset surgen_v1 --num-workers 8
echo "STAGE2_CONCH_DONE [$(date -Is)]"
