#!/usr/bin/env bash
# Resumable, unattended, sequential precompute queue for the 4 Patho-Bench
# core_v1 datasets: UCLA Lung (112) -> Valentino (178) -> BRACS (547) ->
# MUT-HET-RCC (1307).
#
# Per dataset: RAW -> TRIDENT seg/tessellation -> Full-CONCH cache ->
# Tile-EAF src02_keep15 cache -> Full-TITAN cache.
#
# Explicitly NOT done here: PathoBench downstream evaluation, any training,
# WSI-EAF materialization (WSI-EAF stays computed live at eval time from the
# Tile-EAF cache + eaf_final checkpoint -- see docs/wsi_artifact_layout.md).
#
# Never touches: scripts/evaluation/run_benchmark.py,
# scripts/evaluation/evaluate_wsi_downstream.py, pathobench evaluator code,
# experiment registry evaluation entries, frozen checkpoints, external_v1
# results/caches. Waits for the concurrent external_v1 job to finish before
# doing any GPU work, purely via a read-only pgrep-based poll loop.
set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
export EAF_WSI_ROOT="${EAF_WSI_ROOT:-/data2/home/vcivale/data/WSI}"
REPO_ROOT="/data2/home/vcivale/projects/imaging/EAF"
TRIDENT_REPO="/data2/home/vcivale/repos/TRIDENT"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT"

# wsi_preprocess.py shells out to TRIDENT via a bare `python` on PATH, so the
# eaf_env conda environment must actually be activated (not just invoked by
# absolute path) or that subprocess inherits base conda's PATH and fails with
# ModuleNotFoundError: openslide.
CONDA_SH="/data2/home/vcivale/miniconda3/etc/profile.d/conda.sh"
if [ -f "$CONDA_SH" ]; then
  set +u  # conda's own activation scripts reference unbound vars under set -u
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate eaf_env
  set -u
fi

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${RUN_DIR:-$EAF_WSI_ROOT/logs/pathobench_core_precompute/$TIMESTAMP}"
MASTER_LOG="$RUN_DIR/master.log"
STATUS_TSV="$RUN_DIR/status.tsv"
mkdir -p "$RUN_DIR"

# Conservative, host-checked worker cap (see LAUNCH GATE report for the
# nproc/free/load-average numbers this was picked against). Matches the
# value used by past successful production runs (eagle_phase_c TRIDENT
# logs: --max_workers 16), well under the ~320-core host capacity.
TRIDENT_MAX_WORKERS="${TRIDENT_MAX_WORKERS:-16}"
CACHE_NUM_WORKERS="${CACHE_NUM_WORKERS:-8}"
# Minimum free GPU memory (MiB) required before starting/continuing a GPU
# stage. external_v1 (a separate, unrelated debugging job) shares this GPU
# and can use up to ~38GiB of the 39.4GiB card, so this only blocks us when
# it is genuinely mid-run.
GPU_MIN_FREE_MIB="${GPU_MIN_FREE_MIB:-4096}"

NICE_CMD=(nice -n 10)
if command -v ionice >/dev/null 2>&1; then
  IONICE_CMD=(ionice -c2 -n7)
else
  IONICE_CMD=()
fi
LOWPRI=("${NICE_CMD[@]}" "${IONICE_CMD[@]}")

# Must use the eaf_env interpreter (has openslide, torch, etc.) -- the bare
# `python` on PATH under nohup resolves to base miniconda and lacks these.
PYTHON="${PYTHON:-/data2/home/vcivale/miniconda3/envs/eaf_env/bin/python}"
if [ ! -x "$PYTHON" ]; then
  echo "FATAL: eaf_env python not found at $PYTHON" >&2
  exit 1
fi

EXPECTED_TILE_EAF_SHA256="f5144983030a28a94dc3638ad3d6096c3a97a80a7c24eaf7a2504c534065b13b"
TILE_EAF_CKPT="$EAF_WSI_ROOT/checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt"

HELPER=("$PYTHON" "$REPO_ROOT/scripts/runs/_precompute_helpers.py")

# dataset entries: cache_key|short_name|expected_count|manifest_csv
#
# Valentino expected=177, not the raw manifest's 178: slide 0004-029.tif is
# explicitly excluded. It has only trace/sparse tissue fragments (visible on
# its thumbnail) that neither segmenter detects as usable tissue: HEST and
# GrandQC both return an empty geodataframe at their default confidence
# threshold (0.5), and lowering it (GrandQC down to 0.05, HEST to 0.1) does
# not recover clean tissue -- HEST at 0.1 instead produces a single degenerate
# polygon spanning almost the entire slide (background misclassified as
# low-confidence tissue), which would corrupt the tile cache with near-100%
# background patches. Verified 2026-09-27 (see
# scratch/segmenter_ab_test/valentino_0004029*.log for the full trail).
DATASETS=(
  "ucla_lung_v1|ucla_lung|112|ucla_lung_112_custom_list_of_wsis.csv"
  "valentino_v1|valentino|177|valentino_178_custom_list_of_wsis.csv"
  "bracs_v1|bracs|547|bracs_wsi_547_custom_list_of_wsis.csv"
  "mut_het_rcc_v1|mut_het_rcc|1307|mut_het_rcc_1307_custom_list_of_wsis.csv"
)

# ---------------------------------------------------------------------------
# Logging / status helpers
# ---------------------------------------------------------------------------
log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"
}

status_init() {
  echo -e "dataset\tstage\tstatus\tstart_time\tend_time" > "$STATUS_TSV"
}

status_set() {
  # status_set <dataset> <stage> <status> [start_time] [end_time]
  local ds="$1" stage="$2" st="$3" start="${4:-}" end="${5:-}"
  local tmp
  tmp="$(mktemp)"
  awk -F'\t' -v ds="$ds" -v stage="$stage" -v st="$st" -v start="$start" -v end="$end" '
    BEGIN { OFS = "\t"; done = 0 }
    NR == 1 { print; next }
    $1 == ds && $2 == stage { print ds, stage, st, (start != "" ? start : $4), (end != "" ? end : $5); done = 1; next }
    { print }
    END { if (!done) print ds, stage, st, start, end }
  ' "$STATUS_TSV" > "$tmp"
  mv "$tmp" "$STATUS_TSV"
}

run_stage_log() {
  # path to per-dataset per-stage log file
  local ds="$1" stage="$2"
  local dir="$RUN_DIR/$ds"
  mkdir -p "$dir"
  echo "$dir/${stage}.log"
}

# ---------------------------------------------------------------------------
# External_v1 wait (read-only process identity check; no PID assumptions)
# ---------------------------------------------------------------------------
external_v1_running() {
  pgrep -f "run_benchmark\.py.*external_v1" >/dev/null 2>&1 && return 0
  pgrep -f "evaluate_wsi_downstream\.py.*wsi_eval_downstream_conch15_titan.*eaf_final" >/dev/null 2>&1 && return 0
  return 1
}

wait_for_external_v1() {
  if [ "${FORCE_START:-0}" = "1" ]; then
    log "FORCE_START=1 set by operator -- skipping external_v1 wait gate (running concurrently, accepted risk)"
    log "STARTING_PATHOBENCH_QUEUE"
    return 0
  fi
  local logged=0
  while external_v1_running; do
    if [ "$logged" -eq 0 ]; then
      log "WAITING_FOR_EXTERNAL_V1"
      logged=1
    fi
    sleep 60
  done
  if [ "$logged" -eq 1 ]; then
    log "EXTERNAL_V1_FINISHED"
  fi
  log "STARTING_PATHOBENCH_QUEUE"
}

# ---------------------------------------------------------------------------
# Lightweight resource guard (no heavy monitoring infra: /proc/loadavg + free)
# ---------------------------------------------------------------------------
resource_ok() {
  local nproc_n load1 mem_total_kb mem_avail_kb avail_pct
  nproc_n="$(nproc)"
  load1="$(awk '{print $1}' /proc/loadavg)"
  mem_total_kb="$(awk '/MemTotal/{print $2}' /proc/meminfo)"
  mem_avail_kb="$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
  avail_pct="$(awk -v a="$mem_avail_kb" -v t="$mem_total_kb" 'BEGIN{printf "%.1f", (a/t)*100}')"
  # load > nproc treated as high pressure; available RAM < 10% of total treated as high pressure
  local load_high mem_low
  load_high="$(awk -v l="$load1" -v n="$nproc_n" 'BEGIN{print (l > n) ? 1 : 0}')"
  mem_low="$(awk -v p="$avail_pct" 'BEGIN{print (p < 10.0) ? 1 : 0}')"
  local gpu_free_mib gpu_low
  gpu_free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)"
  if [ -z "${gpu_free_mib:-}" ]; then
    gpu_low=0
  else
    gpu_low="$(awk -v f="$gpu_free_mib" -v t="$GPU_MIN_FREE_MIB" 'BEGIN{print (f < t) ? 1 : 0}')"
  fi
  echo "load1=$load1 nproc=$nproc_n mem_avail_pct=${avail_pct}% gpu_free_mib=${gpu_free_mib:-unknown}" >> "$MASTER_LOG"
  if [ "$load_high" -eq 1 ] || [ "$mem_low" -eq 1 ] || [ "$gpu_low" -eq 1 ]; then
    return 1
  fi
  return 0
}

wait_for_resources() {
  local logged=0
  while ! resource_ok; do
    if [ "$logged" -eq 0 ]; then
      log "WAITING_FOR_RESOURCES"
      logged=1
    fi
    sleep 60
  done
  # external_v1 restarts in bursts between eval tasks; re-check it explicitly
  # too so a GPU stage doesn't start right as it resumes.
  wait_for_external_v1_quiet
}

# Same gate as wait_for_external_v1 but without the STARTING_PATHOBENCH_QUEUE
# log line -- used mid-dataset, not just once at queue start.
wait_for_external_v1_quiet() {
  if [ "${FORCE_START:-0}" = "1" ]; then
    return 0
  fi
  local logged=0
  while external_v1_running; do
    if [ "$logged" -eq 0 ]; then
      log "WAITING_FOR_EXTERNAL_V1"
      logged=1
    fi
    sleep 60
  done
  if [ "$logged" -eq 1 ]; then
    log "EXTERNAL_V1_FINISHED"
  fi
}

# Retry a GPU stage command a bounded number of times if it fails specifically
# with a CUDA OOM signature (external_v1 shares the same GPU and restarts in
# bursts) -- any other failure is NOT retried and propagates immediately so
# real bugs still fail fast.
MAX_OOM_RETRIES="${MAX_OOM_RETRIES:-20}"
run_gpu_stage_with_oom_retry() {
  # run_gpu_stage_with_oom_retry <logfile> -- <command...>
  local logf="$1"; shift
  [ "$1" = "--" ] && shift
  local attempt=0 rc
  while true; do
    attempt=$((attempt + 1))
    set +e
    "$@" >>"$logf" 2>&1
    rc=$?
    set -e
    if [ "$rc" -eq 0 ]; then
      return 0
    fi
    if [ "$attempt" -le "$MAX_OOM_RETRIES" ] && grep -qi "CUDA out of memory\|CUDA error" "$logf"; then
      log "OOM/CUDA error detected (attempt $attempt/$MAX_OOM_RETRIES) -- waiting for GPU headroom and retrying: $logf"
      wait_for_resources
      continue
    fi
    return "$rc"
  done
}

# ---------------------------------------------------------------------------
# Stage implementations
# ---------------------------------------------------------------------------

stage_preprocess() {
  local cache_key="$1" ds="$2" expected="$3" manifest_name="$4"
  local start end rc
  local manifest_csv="$EAF_WSI_ROOT/manifests/${cache_key}/${manifest_name}"
  # Each raw cohort has its own on-disk subpath (manifest 'wsi' columns are
  # relative to these, not to the dataset root -- TRIDENT requires an exact
  # match rather than doing a full recursive rename-agnostic search).
  local wsi_dir
  case "$cache_key" in
    bracs_v1)
      wsi_dir="$EAF_WSI_ROOT/datasets/downstream/wsi_level/bracs_v1/histoimage.na.icar.cnr.it/BRACS_WSI"
      ;;
    mut_het_rcc_v1)
      wsi_dir="$EAF_WSI_ROOT/datasets/downstream/wsi_level/mut_het_rcc_v1/wsi"
      ;;
    ucla_lung_v1)
      wsi_dir="$EAF_WSI_ROOT/datasets/downstream/wsi_level/ucla_lung_v1/wsi"
      ;;
    valentino_v1)
      wsi_dir="$EAF_WSI_ROOT/datasets/downstream/wsi_level/valentino_v1/wsi/VALENTINO"
      ;;
    *)
      log "FATAL: no known raw wsi_dir mapping for cache_key=$cache_key"
      return 1
      ;;
  esac
  # GrandQC (UNet++/EfficientNet-B0 @ target_mag=1) is ~60-100x faster than
  # HEST (DeepLabV3-ResNet50 @ target_mag=10) with equally good visual
  # contour quality, verified on a 5-slide BRACS A/B test 2026-09-26. Used
  # for datasets not yet started; ucla_lung/valentino keep HEST since they
  # were already processed/in-progress with it before this was discovered,
  # and mixing segmenters within an already-partially-done dataset would be
  # a silent inconsistency.
  local segmenter
  case "$cache_key" in
    bracs_v1|mut_het_rcc_v1) segmenter="grandqc" ;;
    *) segmenter="hest" ;;
  esac
  # Slides verified to have no cleanly-recoverable tissue (see per-dataset
  # comments for the review trail) -- excluded from expected_count too, so
  # this is a documented exception, not a silently dropped failure.
  local allow_missing_coords=""
  case "$cache_key" in
    valentino_v1) allow_missing_coords="0004-029" ;;
  esac
  local job_dir="$EAF_WSI_ROOT/datasets/downstream/wsi_level/${cache_key}/artifacts/trident"
  local slides_csv="$RUN_DIR/$ds/slides.csv"
  local coords_csv="$RUN_DIR/$ds/coords_registry.csv"
  local logf; logf="$(run_stage_log "$ds" "01_preprocess")"

  if [ -f "$slides_csv" ] && [ -f "$coords_csv" ]; then
    local n
    n="$(($(wc -l < "$coords_csv") - 1))"
    if [ "$n" -eq "$expected" ]; then
      log "[SKIP] $ds / 01_preprocess already complete (coords_registry has $n/$expected slides)"
      status_set "$ds" "01_preprocess" "SKIPPED"
      return 0
    fi
  fi

  wait_for_resources
  log "[RUN] $ds / 01_preprocess"
  start="$(date -Iseconds)"
  status_set "$ds" "01_preprocess" "RUNNING" "$start"

  set +e
  run_gpu_stage_with_oom_retry "$logf" -- \
    "${LOWPRI[@]}" "$PYTHON" scripts/features/wsi_preprocess.py \
    --trident-repo "$TRIDENT_REPO" \
    --wsi-dir "$wsi_dir" \
    --job-dir "$job_dir" \
    --stages seg \
    --custom-list-of-wsis "$manifest_csv" \
    --segmenter "$segmenter" \
    --mag 20 \
    --patch-size 512 \
    --overlap 0 \
    --max-workers "$TRIDENT_MAX_WORKERS" \
    --clear-dead-locks \
    --dead-lock-max-age-hours 1
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    log "[FAILED] $ds / 01_preprocess (seg) exit=$rc see $logf"
    status_set "$ds" "01_preprocess" "FAILED" "$start" "$(date -Iseconds)"
    return 1
  fi

  # GrandQC's low-mag color-based UNet++ occasionally misses real but very
  # pale/faint H&E tissue that HEST (higher mag, different backbone) picks up
  # fine -- verified 2026-09-27 on BRACS_1404 (large, clearly real tissue,
  # just very low stain contrast). Auto-retry exactly those slides with HEST
  # before giving up on them, instead of treating every GrandQC miss as a
  # manual one-off exclusion.
  if [ "$segmenter" = "grandqc" ]; then
    local retry_csv="$RUN_DIR/$ds/grandqc_empty_retry.csv"
    set +e
    "${HELPER[@]}" find-empty-geodataframe-slides --job-dir "$job_dir" --wsi-dir "$wsi_dir" --out "$retry_csv" --reset-state >>"$logf" 2>&1
    set -e
    local n_retry
    n_retry="$(($(wc -l < "$retry_csv" 2>/dev/null || echo 1) - 1))"
    if [ "$n_retry" -gt 0 ]; then
      log "[RUN] $ds / 01_preprocess (HEST fallback retry for $n_retry GrandQC empty-geodataframe slide(s))"
      set +e
      run_gpu_stage_with_oom_retry "$logf" -- \
        "${LOWPRI[@]}" "$PYTHON" scripts/features/wsi_preprocess.py \
        --trident-repo "$TRIDENT_REPO" \
        --wsi-dir "$wsi_dir" \
        --job-dir "$job_dir" \
        --stages seg \
        --custom-list-of-wsis "$retry_csv" \
        --segmenter hest \
        --mag 20 \
        --patch-size 512 \
        --overlap 0 \
        --max-workers "$TRIDENT_MAX_WORKERS" \
        --clear-dead-locks \
        --dead-lock-max-age-hours 1
      rc=$?
      set -e
      if [ "$rc" -ne 0 ]; then
        log "[FAILED] $ds / 01_preprocess (HEST fallback retry) exit=$rc see $logf"
        status_set "$ds" "01_preprocess" "FAILED" "$start" "$(date -Iseconds)"
        return 1
      fi
    fi
  fi

  set +e
  run_gpu_stage_with_oom_retry "$logf" -- \
    "${LOWPRI[@]}" "$PYTHON" scripts/features/wsi_preprocess.py \
    --trident-repo "$TRIDENT_REPO" \
    --wsi-dir "$wsi_dir" \
    --job-dir "$job_dir" \
    --stages coords \
    --custom-list-of-wsis "$manifest_csv" \
    --segmenter "$segmenter" \
    --mag 20 \
    --patch-size 512 \
    --overlap 0 \
    --max-workers "$TRIDENT_MAX_WORKERS" \
    --clear-dead-locks \
    --dead-lock-max-age-hours 1
  rc=$?
  set -e
  end="$(date -Iseconds)"
  if [ "$rc" -ne 0 ]; then
    log "[FAILED] $ds / 01_preprocess (coords) exit=$rc see $logf"
    status_set "$ds" "01_preprocess" "FAILED" "$start" "$end"
    return 1
  fi

  # Build slides.csv / coords_registry.csv from the TRIDENT output and
  # validate full expected coverage before continuing.
  set +e
  "${HELPER[@]}" build-slides --manifest "$manifest_csv" --wsi-dir "$wsi_dir" --out "$slides_csv" >>"$logf" 2>&1
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    log "[FAILED] $ds / 01_preprocess (build-slides) exit=$rc see $logf"
    status_set "$ds" "01_preprocess" "FAILED" "$start" "$(date -Iseconds)"
    return 1
  fi

  set +e
  "${HELPER[@]}" build-coords-registry --job-dir "$job_dir" --slides "$slides_csv" --out "$coords_csv" --allow-missing "$allow_missing_coords" >>"$logf" 2>&1
  rc=$?
  set -e
  end="$(date -Iseconds)"
  if [ "$rc" -ne 0 ]; then
    log "[FAILED] $ds / 01_preprocess (coords coverage incomplete) exit=$rc see $logf for missing slide IDs"
    status_set "$ds" "01_preprocess" "FAILED" "$start" "$end"
    return 1
  fi

  local n
  n="$(($(wc -l < "$coords_csv") - 1))"
  if [ "$n" -ne "$expected" ]; then
    log "[FAILED] $ds / 01_preprocess coverage $n/$expected -- see $logf"
    status_set "$ds" "01_preprocess" "FAILED" "$start" "$end"
    return 1
  fi

  log "[DONE] $ds / 01_preprocess ($n/$expected slides)"
  status_set "$ds" "01_preprocess" "DONE" "$start" "$end"
  return 0
}

cache_is_complete() {
  # cache_is_complete <manifest.csv> <expected> [allow_error_slides]
  local manifest="$1" expected="$2" allow_error_slides="${3:-}"
  [ -f "$manifest" ] || return 1
  "${HELPER[@]}" check-cache-manifest --manifest "$manifest" --expected "$expected" \
    --allow-error-slides "$allow_error_slides" >/dev/null 2>&1
}

stage_full_conch() {
  local cache_key="$1" ds="$2" expected="$3"
  local start end rc
  local slides_csv="$RUN_DIR/$ds/slides.csv"
  local coords_csv="$RUN_DIR/$ds/coords_registry.csv"
  local out_dir="$EAF_WSI_ROOT/caches/tile_eaf/${cache_key}/conch_v15"
  local logf; logf="$(run_stage_log "$ds" "02_full_conch")"

  if cache_is_complete "$out_dir/manifest.csv" "$expected"; then
    log "[SKIP] $ds / 02_full_conch already complete ($out_dir/manifest.csv)"
    status_set "$ds" "02_full_conch" "SKIPPED"
    return 0
  fi

  wait_for_resources
  log "[RUN] $ds / 02_full_conch"
  start="$(date -Iseconds)"
  status_set "$ds" "02_full_conch" "RUNNING" "$start"

  set +e
  run_gpu_stage_with_oom_retry "$logf" -- \
    "${LOWPRI[@]}" "$PYTHON" scripts/eaf.py cache tile \
    --data-root "$EAF_WSI_ROOT" \
    --slides "$slides_csv" \
    --coords-registry "$coords_csv" \
    --output-dir "$out_dir" \
    --encoder conch_v15 \
    --early-layer 2 \
    --input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 \
    --storage-dtype float16 \
    --dataset "$cache_key" \
    --num-workers "$CACHE_NUM_WORKERS"
  rc=$?
  set -e
  end="$(date -Iseconds)"
  if [ "$rc" -ne 0 ]; then
    log "[FAILED] $ds / 02_full_conch exit=$rc see $logf"
    status_set "$ds" "02_full_conch" "FAILED" "$start" "$end"
    return 1
  fi

  set +e
  "${HELPER[@]}" check-cache-manifest --manifest "$out_dir/manifest.csv" --expected "$expected" \
    --validate-kind tile_eaf --repo-root "$REPO_ROOT" >>"$logf" 2>&1
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    log "[FAILED] $ds / 02_full_conch validation exit=$rc see $logf"
    status_set "$ds" "02_full_conch" "FAILED" "$start" "$(date -Iseconds)"
    return 1
  fi

  log "[DONE] $ds / 02_full_conch"
  status_set "$ds" "02_full_conch" "DONE" "$start" "$end"
  return 0
}

stage_tile_eaf() {
  local cache_key="$1" ds="$2" expected="$3"
  local start end rc
  local slides_csv="$RUN_DIR/$ds/slides.csv"
  local coords_csv="$RUN_DIR/$ds/coords_registry.csv"
  local out_dir="$EAF_WSI_ROOT/caches/tile_eaf/${cache_key}/conch_v15__pruned_src02_keep15"
  local logf; logf="$(run_stage_log "$ds" "03_tile_eaf")"

  if cache_is_complete "$out_dir/manifest.csv" "$expected"; then
    log "[SKIP] $ds / 03_tile_eaf already complete ($out_dir/manifest.csv)"
    status_set "$ds" "03_tile_eaf" "SKIPPED"
    return 0
  fi

  wait_for_resources
  log "[RUN] $ds / 03_tile_eaf (verifying frozen checkpoint sha256 first)"
  start="$(date -Iseconds)"
  status_set "$ds" "03_tile_eaf" "RUNNING" "$start"

  set +e
  "${HELPER[@]}" verify-sha256 --path "$TILE_EAF_CKPT" --expected "$EXPECTED_TILE_EAF_SHA256" >>"$logf" 2>&1
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    log "[FAILED] $ds / 03_tile_eaf checkpoint sha256 mismatch -- HARD STOP, see $logf"
    status_set "$ds" "03_tile_eaf" "FAILED" "$start" "$(date -Iseconds)"
    return 1
  fi

  set +e
  run_gpu_stage_with_oom_retry "$logf" -- \
    "${LOWPRI[@]}" "$PYTHON" scripts/eaf.py cache tile \
    --data-root "$EAF_WSI_ROOT" \
    --slides "$slides_csv" \
    --coords-registry "$coords_csv" \
    --output-dir "$out_dir" \
    --pruned-adapter-ckpt "$TILE_EAF_CKPT" \
    --prune-layer 2 \
    --keep-ratio 0.15 \
    --input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 \
    --storage-dtype float16 \
    --dataset "$cache_key" \
    --num-workers "$CACHE_NUM_WORKERS"
  rc=$?
  set -e
  end="$(date -Iseconds)"
  if [ "$rc" -ne 0 ]; then
    log "[FAILED] $ds / 03_tile_eaf exit=$rc see $logf"
    status_set "$ds" "03_tile_eaf" "FAILED" "$start" "$end"
    return 1
  fi

  set +e
  "${HELPER[@]}" check-cache-manifest --manifest "$out_dir/manifest.csv" --expected "$expected" \
    --validate-kind tile_eaf --repo-root "$REPO_ROOT" >>"$logf" 2>&1
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    log "[FAILED] $ds / 03_tile_eaf validation exit=$rc see $logf"
    status_set "$ds" "03_tile_eaf" "FAILED" "$start" "$(date -Iseconds)"
    return 1
  fi

  log "[DONE] $ds / 03_tile_eaf"
  status_set "$ds" "03_tile_eaf" "DONE" "$start" "$end"
  return 0
}

stage_full_titan() {
  local cache_key="$1" ds="$2" expected="$3"
  local start end rc
  local conch_dir="$EAF_WSI_ROOT/caches/tile_eaf/${cache_key}/conch_v15"
  local out_dir="$EAF_WSI_ROOT/caches/wsi_eaf/${cache_key}/titan"
  local logf; logf="$(run_stage_log "$ds" "04_full_titan")"

  # Slides with exactly 1 tile crash TITAN's own (third-party, MahmoodLab)
  # ALiBi grid computation (vision_transformer.py get_alibi: bg_mask indexing
  # assumes a non-degenerate 2D grid) -- not our code, not safe to patch in
  # the HF cache. Verified 2026-09-27 with full traceback reproduction.
  local allow_titan_errors=""
  case "$cache_key" in
    valentino_v1) allow_titan_errors="0004-020" ;;
  esac

  if cache_is_complete "$out_dir/manifest.csv" "$expected" "$allow_titan_errors"; then
    log "[SKIP] $ds / 04_full_titan already complete ($out_dir/manifest.csv)"
    status_set "$ds" "04_full_titan" "SKIPPED"
    return 0
  fi

  wait_for_resources
  log "[RUN] $ds / 04_full_titan"
  start="$(date -Iseconds)"
  status_set "$ds" "04_full_titan" "RUNNING" "$start"

  set +e
  run_gpu_stage_with_oom_retry "$logf" -- \
    "${LOWPRI[@]}" "$PYTHON" scripts/features/cache_wsi_teacher.py \
    --tile-cache-dir "$conch_dir" \
    --output-dir "$out_dir" \
    --model titan \
    --storage-dtype float16 \
    --patch-size-level0 512
  rc=$?
  set -e
  end="$(date -Iseconds)"
  # cache_wsi_teacher.py exits 1 on ANY per-slide error, including ones on
  # the documented allow-list above -- so don't hard-fail on rc alone here;
  # let check-cache-manifest (which knows the allow-list) be the sole judge,
  # as long as a manifest was actually written at all (a true crash with no
  # manifest is still a hard failure, not a resource retry candidate).
  if [ "$rc" -ne 0 ] && [ ! -f "$out_dir/manifest.csv" ]; then
    log "[FAILED] $ds / 04_full_titan exit=$rc (no manifest written) see $logf"
    status_set "$ds" "04_full_titan" "FAILED" "$start" "$end"
    return 1
  fi

  set +e
  "${HELPER[@]}" check-cache-manifest --manifest "$out_dir/manifest.csv" --expected "$expected" \
    --allow-error-slides "$allow_titan_errors" >>"$logf" 2>&1
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    log "[FAILED] $ds / 04_full_titan validation exit=$rc see $logf"
    status_set "$ds" "04_full_titan" "FAILED" "$start" "$(date -Iseconds)"
    return 1
  fi

  log "[DONE] $ds / 04_full_titan"
  status_set "$ds" "04_full_titan" "DONE" "$start" "$end"
  return 0
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
  status_init
  for entry in "${DATASETS[@]}"; do
    IFS='|' read -r cache_key ds expected manifest_name <<< "$entry"
    for stage in 01_preprocess 02_full_conch 03_tile_eaf 04_full_titan; do
      status_set "$ds" "$stage" "WAITING"
    done
  done

  wait_for_external_v1

  for entry in "${DATASETS[@]}"; do
    IFS='|' read -r cache_key ds expected manifest_name <<< "$entry"
    log "=== Dataset $ds ($cache_key, expected=$expected) ==="

    if ! stage_preprocess "$cache_key" "$ds" "$expected" "$manifest_name"; then
      log "QUEUE STOPPED: $ds / 01_preprocess failed"
      exit 1
    fi
    if ! stage_full_conch "$cache_key" "$ds" "$expected"; then
      log "QUEUE STOPPED: $ds / 02_full_conch failed"
      exit 1
    fi
    if ! stage_tile_eaf "$cache_key" "$ds" "$expected"; then
      log "QUEUE STOPPED: $ds / 03_tile_eaf failed"
      exit 1
    fi
    if ! stage_full_titan "$cache_key" "$ds" "$expected"; then
      log "QUEUE STOPPED: $ds / 04_full_titan failed"
      exit 1
    fi
    log "=== Dataset $ds complete ==="
  done

  log "ALL DATASETS COMPLETE"
}

main "$@"
