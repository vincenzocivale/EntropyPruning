#!/usr/bin/env bash
# Status / integrity check for the CAMELYON16/17 download (scripts/data/download_camelyon.sh).
#
# Usage:
#   bash scripts/data/camelyon_download_status.sh                 # progress summary
#   bash scripts/data/camelyon_download_status.sh --rate 60       # + throughput sampled over 60 s
#   bash scripts/data/camelyon_download_status.sh --md5 all       # md5sum -c against official checksums.md5
#   bash scripts/data/camelyon_download_status.sh --md5 c16 --md5-filter '^annotations/' --jobs 4
#
# --md5 {c16|c17|all}   verify present files against <raw>/checksums.md5; missing files
#                       are reported as MISSING (not failures). Results are written to
#                       $EAF_WSI_ROOT/logs/downloads/camelyon/md5_<ds>_<timestamp>.txt
# --md5-filter REGEX    restrict the md5 check to paths matching REGEX (relative to raw/)
# --jobs N              parallel md5sum processes (default 4; I/O-bound)
set -uo pipefail

ROOT="${EAF_WSI_ROOT:-/data2/home/vcivale/data/WSI}"
WL="$ROOT/datasets/downstream/wsi_level"
LOGDIR="$ROOT/logs/downloads/camelyon"
LISTING="$LOGDIR/s3_listing.txt"
RATE=0; MD5=""; FILTER="."; JOBS=4
while [ $# -gt 0 ]; do
  case "$1" in
    --rate) RATE="$2"; shift 2 ;;
    --md5) MD5="$2"; shift 2 ;;
    --md5-filter) FILTER="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done

raw_dir() { case "$1" in c16) echo "$WL/camelyon16_v1/raw" ;; c17) echo "$WL/camelyon17_v1/raw" ;; esac; }
prefix()  { case "$1" in c16) echo "CAMELYON16/" ;; c17) echo "CAMELYON17/" ;; esac; }

local_bytes() { du -sb "$WL/camelyon16_v1/raw" "$WL/camelyon17_v1/raw" 2>/dev/null | awk '{s+=$1} END{print s+0}'; }

summary() {  # ds
  local ds="$1" dir pfx; dir="$(raw_dir "$ds")"; pfx="$(prefix "$ds")"
  [ -s "$LISTING" ] || { echo "no listing at $LISTING"; return; }
  ( cd "$dir" 2>/dev/null && find . -type f -printf '%P\t%s\n' ) > "${TMPDIR:-/tmp}/camelyon_local_$$_$ds.tsv"
  awk -v pfx="$pfx" -v ds="$ds" '
    FILENAME==ARGV[1] {
      key=$4; for(i=5;i<=NF;i++) key=key" "$i
      if (index(key,pfx)!=1 || key ~ /\/$/) next
      rel=substr(key,length(pfx)+1); ex[rel]=$3
      grp = (rel ~ /^images\//) ? "images" : "small"
      eb[grp]+=$3; ef[grp]++; next }
    { split($0,a,"\t"); rel=a[1]; sz=a[2]
      if (rel in ex) { grp=(rel ~ /^images\//)?"images":"small"
        if (sz==ex[rel]) { db[grp]+=sz; df[grp]++ } else { pb+=sz; pf++ } }
      else { pb+=sz; pf++ } }
    END {
      for (g in eb) printf "  %-4s %-7s files %5d/%-5d  bytes %9.2f/%9.2f GB  (%5.1f%%)\n", ds, g, df[g], ef[g], db[g]/1e9, eb[g]/1e9, (eb[g]>0?100*db[g]/eb[g]:100)
      printf "  %-4s partial/in-flight/extra files: %d (%.2f GB)\n", ds, pf, pb/1e9 }' \
    "$LISTING" "${TMPDIR:-/tmp}/camelyon_local_$$_$ds.tsv"
  rm -f "${TMPDIR:-/tmp}/camelyon_local_$$_$ds.tsv"
}

md5check() {  # ds
  local ds="$1" dir out work; dir="$(raw_dir "$ds")"
  out="$LOGDIR/md5_${ds}_$(date -u +%Y%m%dT%H%M%SZ).txt"
  [ -s "$dir/checksums.md5" ] || { echo "$ds: no checksums.md5 yet"; return 1; }
  work="$(mktemp -d "${TMPDIR:-/tmp}/camelyon_md5.XXXXXX")"
  # Normalise "<hash> *<path>" lines, keep those matching the filter.
  sed 's/\r$//' "$dir/checksums.md5" | awk '{f=$2; sub(/^\*/,"",f); print $1"  "f}' \
    | awk -v re="$FILTER" '{f=substr($0,35); if (f ~ re) print}' > "$work/all.md5"
  ( cd "$dir" || exit 1
    : > "$work/present.md5"
    while IFS= read -r line; do
      f="${line:34}"
      if [ -f "$f" ]; then echo "$line" >> "$work/present.md5"; else echo "MISSING $f"; fi
    done < "$work/all.md5"
    split -n "l/$JOBS" "$work/present.md5" "$work/chunk_"
    for c in "$work"/chunk_*; do [ -s "$c" ] && md5sum -c "$c" 2>/dev/null & done; wait
  ) | sed -E 's/^(.*): OK$/OK \1/; s/^(.*): FAILED.*$/FAIL \1/' | sort > "$out"
  rm -rf "$work"
  echo "$ds md5: OK=$(grep -c '^OK ' "$out") FAIL=$(grep -c '^FAIL ' "$out") MISSING=$(grep -c '^MISSING ' "$out")  -> $out"
  grep '^FAIL ' "$out" | head -20
}

if [ -n "$MD5" ]; then
  case "$MD5" in all) md5check c16; md5check c17 ;; c16|c17) md5check "$MD5" ;; *) echo "bad --md5"; exit 2 ;; esac
  exit 0
fi

echo "== CAMELYON download status  $(date -u +%FT%TZ)"
pid="$(cat "$LOGDIR/download.pid" 2>/dev/null || true)"
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
  echo "  process: ALIVE pid=$pid  (phase: $(cat "$LOGDIR/phase" 2>/dev/null))"
  ps -o pid,etime,cmd --ppid "$pid" 2>/dev/null | sed 's/^/    /' | cut -c1-200
else
  echo "  process: NOT RUNNING  (phase: $(cat "$LOGDIR/phase" 2>/dev/null || echo n/a); DONE=$( [ -f "$LOGDIR/DONE" ] && cat "$LOGDIR/DONE" || echo no ); FAILED=$( [ -f "$LOGDIR/FAILED" ] && cat "$LOGDIR/FAILED" || echo no ))"
fi
summary c16
summary c17
if [ "$RATE" -gt 0 ] 2>/dev/null; then
  b0=$(local_bytes); sleep "$RATE"; b1=$(local_bytes)
  awk -v b0="$b0" -v b1="$b1" -v t="$RATE" -v L="$LISTING" 'BEGIN{
    r=(b1-b0)/t; while((getline l < L)>0){split(l,a," "); if(a[4] ~ /^CAMELYON1[67]\//) e+=a[3]}
    rem=e-b1; printf "  throughput: %.1f MB/s over %ds; remaining %.2f TB; ETA %s\n", r/1e6, t, rem/1e12, (r>0? sprintf("%.1f h", rem/r/3600) : "n/a") }'
fi
echo "  last log lines ($LOGDIR/download.log):"
tail -n 4 "$LOGDIR/download.log" 2>/dev/null | sed 's/^/    /'
