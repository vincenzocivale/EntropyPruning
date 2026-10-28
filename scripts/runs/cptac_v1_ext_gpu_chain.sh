#!/usr/bin/env bash
# CPTAC extended DICOM cohorts (cache key cptac_v1_ext): the four arms, one gpu_job per stage (exclusive lock), sequential, resumable.
# Prerequisites (CPU): scripts/features/stage_cptac_ext_dicom.py, TRIDENT seg+coords (scripts/features/trident_seg_cpu_fp32.py + wsi_preprocess.py),
# scripts/evaluation/audit_cptac_ext_geometry.py; optional CPU pre-pass of the EAGLE 2 MPP grid (cache_lowres_tiles.eagle_grid).
# Run:  LOG=<log dir> nohup setsid bash scripts/runs/cptac_v1_ext_gpu_chain.sh &   (RETRY not used: a read-only poll waits for the lock)
#   (a) Full: CONCH v1.5 tiles -> TITAN      (b) EAF: Tile-EAF src02_keep15 -> WSI-EAF src01_keep15
#   (c) EAGLE original (CTransPath@2MPP + CHIEF -> Virchow2 k=25/100/400)   (d) EAGLE + Virchow2 Tile-EAF
# STEPS="conch tile titan weaf lowres v2 v2eaf" selects stages (default: all, in this order). Stops at the first failing stage.
set -uo pipefail
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI THUNDER_BASE_DATA_FOLDER=/data2/home/vcivale/projects/imaging/data/thunder-tiles
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); PY=${PY:-/data2/home/vcivale/miniconda3/envs/eaf_env/bin/python}
W=$EAF_WSI_ROOT/datasets/downstream/wsi_level/cptac_v1_ext; M=$EAF_WSI_ROOT/manifests/cptac_v1_ext; JOBS=$EAF_WSI_ROOT/results/gpu_jobs
LOG=${LOG:-$EAF_WSI_ROOT/logs/wsi_baselines_v1/cptac_ext_$(date +%Y%m%dT%H%M%S)}; mkdir -p "$LOG"
export PYTHONPATH=$REPO/scripts/ops/openslide_dicom_fix:$REPO   # DICOM YBR_ICT colour fix in every process
WAITPY=$REPO/scripts/ops/wait_gpu_free.py; KEY=cptac_v1_ext; EXPECTED=${EXPECTED:-1243}
T=$EAF_WSI_ROOT/caches/tile_eaf/$KEY; WS=$EAF_WSI_ROOT/caches/wsi_eaf/$KEY
CKPT=$EAF_WSI_ROOT/checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt
SHA=f5144983030a28a94dc3638ad3d6096c3a97a80a7c24eaf7a2504c534065b13b
TS=$(date +%Y%m%dT%H%M%S)
HELP=($PY $REPO/scripts/runs/_precompute_helpers.py)
say() { echo "[$(date -Is)] $*" | tee -a $LOG/gpu_chain.log; }
cd $REPO
gpu() { # gpu <name> <cmd...> : one lock-guarded job; polite retry while the lock/GPU is busy (rc=3)
  local name=$1; shift; local try=0 rc
  while :; do $PY $WAITPY 10 6000; try=$((try+1)); say "GPU $name (try $try)"
    $PY scripts/ops/gpu_job.py --name cptac_ext_$name --min-free-mib 6000 --out-dir $JOBS/cptac_ext_${name}_${TS}_t$try -- "$@" >> $LOG/gpu_$name.log 2>&1
    rc=$?; [ $rc -eq 3 ] || break; say "BUSY $name: lock/GPU unavailable, retry in 20 s"; sleep 20; done
  say "GPU $name END rc=$rc"; return $rc; }
run_step() { local s=$1; [[ " ${STEPS:-conch tile titan weaf lowres v2 v2eaf} " == *" $s "* ]]; }
fail() { say "STOP: $*"; exit 1; }

say "PRE: registries + checkpoint sha"
"${HELP[@]}" build-coords-registry --job-dir $W/artifacts/trident --slides $M/slides.csv --out $M/coords_registry.csv --allow-missing '' >> $LOG/pre.log 2>&1 || fail "coords registry incomplete (see pre.log)"
[ "$(($(wc -l < $M/coords_registry.csv)-1))" -eq "$EXPECTED" ] || fail "coords registry != $EXPECTED"
"${HELP[@]}" verify-sha256 --path $CKPT --expected $SHA >> $LOG/pre.log 2>&1 || fail "Tile-EAF checkpoint sha256"

if run_step conch; then
  gpu conch $PY scripts/eaf.py cache tile --data-root $EAF_WSI_ROOT --slides $M/slides.csv --coords-registry $M/coords_registry.csv \
    --output-dir $T/conch_v15 --encoder conch_v15 --early-layer 2 --input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 \
    --storage-dtype float16 --dataset $KEY --num-workers 4 || fail conch
  "${HELP[@]}" check-cache-manifest --manifest $T/conch_v15/manifest.csv --expected $EXPECTED --validate-kind tile_eaf --repo-root $REPO >> $LOG/gpu_conch.log 2>&1 || fail "conch cache incomplete"
fi
if run_step tile; then
  gpu tile $PY scripts/eaf.py cache tile --data-root $EAF_WSI_ROOT --slides $M/slides.csv --coords-registry $M/coords_registry.csv \
    --output-dir $T/conch_v15__pruned_src02_keep15 --pruned-adapter-ckpt $CKPT --prune-layer 2 --keep-ratio 0.15 \
    --input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 --storage-dtype float16 --dataset $KEY --num-workers 4 || fail tile
  "${HELP[@]}" check-cache-manifest --manifest $T/conch_v15__pruned_src02_keep15/manifest.csv --expected $EXPECTED --validate-kind tile_eaf --repo-root $REPO >> $LOG/gpu_tile.log 2>&1 || fail "tile-eaf cache incomplete"
fi
if run_step titan; then
  gpu titan $PY scripts/features/cache_wsi_teacher.py --tile-cache-dir $T/conch_v15 --output-dir $WS/titan --model titan --storage-dtype float16 || say "titan rc!=0 (per-slide errors are judged by the manifest check)"
  "${HELP[@]}" check-cache-manifest --manifest $WS/titan/manifest.csv --expected $EXPECTED >> $LOG/gpu_titan.log 2>&1 || fail "titan cache incomplete (see gpu_titan.log)"
fi
if run_step weaf; then
  gpu weaf $PY scripts/features/export_wsi_eaf_embeddings.py --dataset-key $KEY --variant eaf_final --cohorts '' --device cuda:0 || fail weaf
fi
if run_step lowres; then
  gpu lowres $PY scripts/features/cache_lowres_tiles.py --cache-key $KEY --encoder ctranspath --target-mpp 2 --wsi-dir $W/wsi_stage \
    --trident-dir $W/artifacts/trident/20x_512px_0px_overlap/patches --scores eagle --num-workers 4 --read-threads 4 --device cuda:0 || fail lowres
fi
if run_step v2; then
  gpu v2 $PY scripts/features/export_baseline_embeddings.py --cache-key $KEY --method eagle --budgets 25 100 400 --eaf none --readout meanpool \
    --reencoder virchow2 --wsi-dir $W/wsi_stage --device cuda:0 || fail v2
fi
if run_step v2eaf; then
  gpu v2eaf $PY scripts/features/export_baseline_embeddings.py --cache-key $KEY --method eagle --budgets 25 100 400 --eaf tile --readout meanpool \
    --reencoder virchow2_eaf --wsi-dir $W/wsi_stage --device cuda:0 || fail v2eaf
fi
say "GPU CHAIN DONE"
