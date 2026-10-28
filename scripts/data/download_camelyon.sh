#!/usr/bin/env bash
# Resumable, idempotent CAMELYON16 + CAMELYON17 download from the AWS Open Data
# registry (s3://camelyon-dataset, anonymous, CC0). See docs/datasets/camelyon.md.
#
# Layout (each raw/ dir is a 1:1 mirror of the bucket prefix, so the official
# checksums.md5 can be verified in place with `md5sum -c`):
#   $EAF_WSI_ROOT/datasets/downstream/wsi_level/camelyon16_v1/raw/  <- s3://camelyon-dataset/CAMELYON16/
#   $EAF_WSI_ROOT/datasets/downstream/wsi_level/camelyon17_v1/raw/  <- s3://camelyon-dataset/CAMELYON17/
# Logs / pid / phase markers: $EAF_WSI_ROOT/logs/downloads/camelyon/
#
# Phases (small files first): 1 = everything except images/ (annotations, masks,
# labels, checksums, evaluation), 2 = CAMELYON16 images, 3 = CAMELYON17 images.
# Safe to re-run at any time: `aws s3 sync` skips files whose size+mtime match.
#
# Launch detached (no tmux/screen on hal):
#   nohup setsid bash scripts/data/download_camelyon.sh \
#     > $EAF_WSI_ROOT/logs/downloads/camelyon/launcher.out 2>&1 < /dev/null &
# Monitor: bash scripts/data/camelyon_download_status.sh
#
# Env knobs: CAMELYON_MAX_CONCURRENCY (default 8 concurrent S3 requests, one sync
# at a time), CAMELYON_MAX_BANDWIDTH (e.g. "200MB/s"; default unlimited),
# CAMELYON_PHASES (default "1 2 3"), CAMELYON_MAX_PASSES (default 6).
set -uo pipefail

ROOT="${EAF_WSI_ROOT:-/data2/home/vcivale/data/WSI}"
BUCKET="s3://camelyon-dataset"
DST16="$ROOT/datasets/downstream/wsi_level/camelyon16_v1/raw"
DST17="$ROOT/datasets/downstream/wsi_level/camelyon17_v1/raw"
LOGDIR="$ROOT/logs/downloads/camelyon"
CONC="${CAMELYON_MAX_CONCURRENCY:-8}"
BW="${CAMELYON_MAX_BANDWIDTH:-}"
PHASES="${CAMELYON_PHASES:-1 2 3}"
MAX_PASSES="${CAMELYON_MAX_PASSES:-6}"
AWS="${AWS_BIN:-$(command -v aws)}"

mkdir -p "$DST16" "$DST17" "$LOGDIR"

# Single-instance guard.
exec 9>"$LOGDIR/download.lock"
if ! flock -n 9; then
  echo "another download_camelyon.sh holds $LOGDIR/download.lock; exiting" >&2
  exit 3
fi
echo $$ > "$LOGDIR/download.pid"
rm -f "$LOGDIR/DONE" "$LOGDIR/FAILED"

# Dedicated AWS config: never touches ~/.aws/config (shared with other jobs).
AWS_CFG="$LOGDIR/aws_config"
{
  echo "[default]"
  echo "region = us-west-2"
  echo "s3 ="
  echo "  max_concurrent_requests = $CONC"
  echo "  max_queue_size = 1000"
  echo "  multipart_chunksize = 64MB"
  [ -n "$BW" ] && echo "  max_bandwidth = $BW"
} > "$AWS_CFG"
export AWS_CONFIG_FILE="$AWS_CFG"
export AWS_SHARED_CREDENTIALS_FILE=/dev/null

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOGDIR/download.log"; }

# Snapshot of the remote listing (expected sizes for the status script).
if [ ! -s "$LOGDIR/s3_listing.txt" ]; then
  "$AWS" s3 ls --no-sign-request --recursive "$BUCKET/" > "$LOGDIR/s3_listing.txt.tmp" \
    && mv "$LOGDIR/s3_listing.txt.tmp" "$LOGDIR/s3_listing.txt"
fi

sync_until_clean() {  # name src dst [extra sync args...]
  local name="$1" src="$2" dst="$3"; shift 3
  local pass rc
  for pass in $(seq 1 "$MAX_PASSES"); do
    echo "$name pass=$pass" > "$LOGDIR/phase"
    log "START $name pass=$pass $src -> $dst $*"
    "$AWS" s3 sync --no-sign-request --no-progress "$src" "$dst" "$@" \
      >> "$LOGDIR/sync_${name}.log" 2>&1
    rc=$?
    log "END   $name pass=$pass rc=$rc"
    [ "$rc" -eq 0 ] && return 0
    sleep $((60 * pass))
  done
  return 1
}

status=0
for ph in $PHASES; do
  case "$ph" in
    1) sync_until_clean small_c16 "$BUCKET/CAMELYON16/" "$DST16/" --exclude "images/*" || status=1
       sync_until_clean small_c17 "$BUCKET/CAMELYON17/" "$DST17/" --exclude "images/*" || status=1 ;;
    2) sync_until_clean images_c16 "$BUCKET/CAMELYON16/images/" "$DST16/images/" || status=1 ;;
    3) sync_until_clean images_c17 "$BUCKET/CAMELYON17/images/" "$DST17/images/" || status=1 ;;
    *) log "unknown phase $ph" ;;
  esac
done

if [ "$status" -eq 0 ]; then
  echo "finished" > "$LOGDIR/phase"; date -u +%FT%TZ > "$LOGDIR/DONE"
  log "ALL PHASES COMPLETE (run camelyon_download_status.sh --md5 all to verify)"
else
  echo "failed" > "$LOGDIR/phase"; date -u +%FT%TZ > "$LOGDIR/FAILED"
  log "SOME PHASES FAILED after $MAX_PASSES passes; re-run this script to resume"
fi
rm -f "$LOGDIR/download.pid"
exit "$status"
