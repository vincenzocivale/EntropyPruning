#!/usr/bin/env bash
# CAMELYON16 -> CAMELYON17 detached pipeline: CPU preprocessing, queued GPU caches/arms (gpu_job.py lock), CPU evaluation.
# Registry: wsi_eval_camelyon_conch15_titan (evaluation variants) + wsi_baselines_v1 (arms). Docs: docs/camelyon_eval.md
# Launch:  nohup setsid bash scripts/runs/camelyon_eval_driver.sh > $EAF_WSI_ROOT/logs/camelyon_eval/driver.out 2>&1 < /dev/null &
# Resume: launch again (every stage is resumable / skipped when its DONE marker exists). Stop: kill the pid in driver.pid
#   (pkill -s <pid> stops the whole session incl. the running stage). KEYS="camelyon16" / STEPS="..." restrict the run.
# CPU budget: nice 19, 4 BLAS threads; TRIDENT seg 2 shards x 1 worker (x4 torch threads) = 8; coords 4 workers; loaders 4.
set -uo pipefail
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI THUNDER_BASE_DATA_FOLDER=/data2/home/vcivale/projects/imaging/data/thunder-tiles
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
renice -n 19 $$ >/dev/null 2>&1 || true
REPO=/data2/home/vcivale/projects/imaging/EAF; PY=/data2/home/vcivale/miniconda3/envs/eaf_env/bin/python
TRIDENT_REPO=/data2/home/vcivale/repos/TRIDENT
export PYTHONPATH=$REPO
L=$EAF_WSI_ROOT/logs/camelyon_eval; mkdir -p $L/done; JOBS=$EAF_WSI_ROOT/results/gpu_jobs
CKPT=$EAF_WSI_ROOT/checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt
SHA=f5144983030a28a94dc3638ad3d6096c3a97a80a7c24eaf7a2504c534065b13b
DL=$EAF_WSI_ROOT/logs/downloads/camelyon
echo $$ > $L/driver.pid
cd $REPO
say() { echo "[$(date -Is)] $*" | tee -a $L/driver.log; }
status() { echo "$(date -Is) | $*" > $L/STATUS.txt; say "STATUS $*"; }
fail() { status "FAILED: $*"; exit 1; }
done_() { touch $L/done/$1; }
is_done() { [ -e $L/done/$1 ]; }
want() { [[ " ${STEPS:-all} " == *" all "* || " ${STEPS:-} " == *" $1 "* ]]; }
nn() { nice -n 19 "$@"; }

gpu() { # gpu <name> <cmd...>: wait for the other session's CPTAC chain + the project lock, one gpu_job per stage
  local name=$1; shift; local try=0 rc
  is_done gpu_$name && { say "skip $name (done)"; return 0; }
  while pgrep -f cptac_v1_ext_gpu_chain.sh >/dev/null; do status "GPU $name: queued behind cptac_v1_ext_gpu_chain"; sleep 300; done
  while :; do nn $PY scripts/ops/wait_gpu_free.py 10 6000; try=$((try+1)); status "GPU $name running (try $try)"
    nn $PY scripts/ops/gpu_job.py --name cam_$name --min-free-mib 6000 --out-dir $JOBS/cam_${name}_$(date +%Y%m%dT%H%M%S)_t$try -- "$@" >> $L/gpu_$name.log 2>&1
    rc=$?; [ $rc -eq 3 ] || break; say "BUSY $name, retry in 60 s"; sleep 60; done
  say "GPU $name END rc=$rc"; [ $rc -eq 0 ] && done_ gpu_$name; return $rc; }

run_key() {
  local DS=$1 EXP=$2 EXTRA=$3; local KEY=${DS}_v1
  local RAW=$EAF_WSI_ROOT/datasets/downstream/wsi_level/$KEY/raw; local M=$EAF_WSI_ROOT/manifests/$KEY
  local J=$EAF_WSI_ROOT/datasets/downstream/wsi_level/$KEY/artifacts/trident; local P=$J/20x_512px_0px_overlap/patches
  local T=$EAF_WSI_ROOT/caches/tile_eaf/$KEY; local WS=$EAF_WSI_ROOT/caches/wsi_eaf/$KEY; local s=${DS}
  local TMPD=/tmp/eafcam_${DS#camelyon}; mkdir -p $M $J $TMPD
  # ---- CPU 1: manifests + labels/folds/strata
  if ! is_done ${s}_manifest; then status "$s: manifests"
    nn $PY scripts/data/build_camelyon_manifests.py --dataset $DS --out $M --expected $EXP $EXTRA >> $L/${s}_manifest.log 2>&1 || fail "$s manifest"
    done_ ${s}_manifest; fi
  # ---- CPU 2: TRIDENT GrandQC segmentation on CPU (fp32 wrapper), 2 shards x 1 worker
  if ! is_done ${s}_seg; then status "$s: TRIDENT segmentation (2 CPU shards)"
    mkdir -p $L/${s}_shards; tail -n +2 $M/trident_custom_list.csv | split -n r/2 -d - $L/${s}_shards/body_
    local pids=()
    rm -f $L/${s}_shards/body_*.csv; for b in $L/${s}_shards/body_[0-9][0-9]; do
      { echo wsi; cat $b; } > $b.csv
      ( cd $TRIDENT_REPO && TMPDIR=$TMPD nn $PY $REPO/scripts/features/trident_seg_cpu_fp32.py --trident-repo $TRIDENT_REPO -- \
          --wsi_dir $RAW/images --job_dir $J --gpus -1 --task seg --segmenter grandqc --max_workers 1 \
          --custom_list_of_wsis $b.csv --clear_dead_locks ) > $L/${s}_seg_$(basename $b).log 2>&1 &
      pids+=($!); done
    local rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
    [ $rc -eq 0 ] || fail "$s seg (see ${s}_seg_*.log)"
    local nc=$(ls $J/contours_geojson 2>/dev/null | wc -l); say "$s contours: $nc / $EXP"
    [ "$nc" -ge "$EXP" ] || fail "$s seg incomplete ($nc/$EXP)"; done_ ${s}_seg; fi
  # ---- CPU 3: patch coordinates 20x / 512 px / no overlap (level-0 footprint per slide = 1024 at 40x)
  if ! is_done ${s}_coords; then status "$s: TRIDENT coords"
    nn $PY scripts/features/wsi_preprocess.py --trident-repo $TRIDENT_REPO --wsi-dir $RAW/images --job-dir $J --stages coords \
      --gpus -1 --mag 20 --patch-size 512 --overlap 0 --max-workers 4 --custom-list-of-wsis $M/trident_custom_list.csv \
      --temp-dir $TMPD --clear-dead-locks >> $L/${s}_coords.log 2>&1 || fail "$s coords"
    nn $PY scripts/runs/_precompute_helpers.py build-coords-registry --job-dir $J --slides $M/slides.csv --out $M/coords_registry.csv --allow-missing '' >> $L/${s}_coords.log 2>&1 || fail "$s coords registry"
    [ "$(($(wc -l < $M/coords_registry.csv)-1))" -eq "$EXP" ] || fail "$s coords registry != $EXP"
    done_ ${s}_coords; fi
  nn $PY scripts/runs/_precompute_helpers.py verify-sha256 --path $CKPT --expected $SHA >> $L/pre.log 2>&1 || fail "Tile-EAF sha256"
  # ---- GPU (queued): Full + Tile-EAF tile caches, Full TITAN, WSI-EAF, WSI-EAF kept tiles, EF, EAGLE, selectors
  if want gpu; then
  gpu ${s}_conch $PY scripts/eaf.py cache tile --data-root $EAF_WSI_ROOT --slides $M/slides.csv --coords-registry $M/coords_registry.csv \
    --output-dir $T/conch_v15 --encoder conch_v15 --early-layer 2 --input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 \
    --storage-dtype float16 --dataset $KEY --num-workers 4 || fail "$s conch"
  gpu ${s}_tile $PY scripts/eaf.py cache tile --data-root $EAF_WSI_ROOT --slides $M/slides.csv --coords-registry $M/coords_registry.csv \
    --output-dir $T/conch_v15__pruned_src02_keep15 --pruned-adapter-ckpt $CKPT --prune-layer 2 --keep-ratio 0.15 \
    --input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 --storage-dtype float16 --dataset $KEY --num-workers 4 || fail "$s tile"
  for c in conch_v15 conch_v15__pruned_src02_keep15; do
    nn $PY scripts/runs/_precompute_helpers.py check-cache-manifest --manifest $T/$c/manifest.csv --expected $EXP --validate-kind tile_eaf --repo-root $REPO >> $L/checks.log 2>&1 || fail "$s $c incomplete"; done
  # per-slide patch_size_lv0 (working-tree default; NO --patch-size-level0)
  gpu ${s}_titan $PY scripts/features/cache_wsi_teacher.py --tile-cache-dir $T/conch_v15 --output-dir $WS/titan --model titan --storage-dtype float16 || say "$s titan rc!=0 (manifest check decides)"
  nn $PY scripts/runs/_precompute_helpers.py check-cache-manifest --manifest $WS/titan/manifest.csv --expected $EXP >> $L/checks.log 2>&1 || fail "$s titan incomplete"
  gpu ${s}_weaf $PY scripts/features/export_wsi_eaf_embeddings.py --dataset-key $KEY --variant eaf_final --cohorts '' --device cuda:0 || fail "$s weaf"
  gpu ${s}_weafsel $PY scripts/features/export_wsi_eaf_selection.py --dataset-key $KEY --device cuda:0 || say "$s weafsel failed (retention only)"
  BL="$PY scripts/features/export_baseline_embeddings.py --cache-key $KEY --device cuda:0"
  gpu ${s}_ef $BL --method random_k --budgets 1.00 --seeds 0 --eaf tile --readout titan || say "$s EF failed"
  gpu ${s}_lowres $PY scripts/features/cache_lowres_tiles.py --cache-key $KEY --encoder ctranspath --target-mpp 2 --wsi-dir $RAW/images \
    --trident-dir $P --scores eagle --num-workers 4 --read-threads 4 --device cuda:0 || fail "$s lowres"
  gpu ${s}_v2 $BL --method eagle --budgets 25 100 400 --eaf none --readout meanpool --reencoder virchow2 --wsi-dir $RAW/images || say "$s eagle v2 failed"
  gpu ${s}_v2eaf $BL --method eagle --budgets 25 100 400 --eaf tile --readout meanpool --reencoder virchow2_eaf --wsi-dir $RAW/images || say "$s eagle v2eaf failed"
  gpu ${s}_eagleeaf $BL --method eagle --budgets 25 100 400 --eaf tile_wsi --readout titan || say "$s eagle tile_wsi failed"
  for e in none tile_wsi; do
    gpu ${s}_rk_$e $BL --method random_k --budgets 0.05 0.15 0.40 --seeds 0 --eaf $e --readout titan || say "$s random_k $e failed"
    gpu ${s}_grid_$e $BL --method grid --budgets 2 3 4 --eaf $e --readout titan || say "$s grid $e failed"
    gpu ${s}_ck_$e $BL --method cluster_k --budgets 0.05 0.15 0.40 --eaf $e --readout titan --wsi-dir $RAW/images || say "$s cluster_k $e failed"
  done
  gpu ${s}_clstopk $BL --method cls_topk --budgets 0.15 --eaf tile --readout titan || say "$s cls_topk failed"
  gpu ${s}_randtok $BL --method rand_tok --budgets 0.15 --seeds 0 --eaf tile --readout titan || say "$s rand_tok failed"
  fi
  # ---- CPU: evaluation of every complete arm
  status "$s: evaluation"
  if [ $DS = camelyon16 ]; then nn $PY scripts/evaluation/evaluate_camelyon.py --variant-id c16_metastasis >> $L/eval_c16.log 2>&1 || say "eval c16 failed"
  else nn $PY scripts/evaluation/evaluate_camelyon.py --variant-id c17_slide >> $L/eval_c17.log 2>&1 || say "eval c17 failed"
       nn $PY scripts/evaluation/evaluate_camelyon.py --variant-id c16_to_c17_binary >> $L/eval_c16_to_c17.log 2>&1 || say "eval c16->c17 failed"; fi
  nn $PY scripts/analysis/camelyon_tumour_retention.py >> $L/retention.log 2>&1 || say "retention failed"
  done_ ${s}_eval
}

say "DRIVER START pid $$ STEPS=${STEPS:-all} KEYS=${KEYS:-camelyon16 camelyon17}"
[[ " ${KEYS:-camelyon16 camelyon17} " == *" camelyon16 "* ]] && run_key camelyon16 399 ""
if [[ " ${KEYS:-camelyon16 camelyon17} " == *" camelyon17 "* ]]; then
  while [ ! -e $DL/DONE ]; do [ -e $DL/FAILED ] && fail "CAMELYON17 download FAILED marker"; status "c17: waiting for download DONE"; sleep 600; done
  run_key camelyon17 500 "--labelled-only"
fi
status "ALL DONE"
