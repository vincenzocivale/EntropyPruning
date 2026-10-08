#!/bin/bash
set -uo pipefail
cd /data2/home/vcivale/projects/imaging/EAF
PY=/data2/home/vcivale/miniconda3/envs/eaf_env/bin/python
LOG=scripts/runs/phase3a_dispatch_all.log

echo "=== DRIVER START $(date -Iseconds) ===" >> "$LOG"

for rep in full_tile__full_wsi eaf_final; do
  for ev in strict_linear_probe eagle_fig2_mlp; do
    echo "--- BEGIN rep=$rep evaluator=$ev $(date -Iseconds) ---" >> "$LOG"
    "$PY" scripts/evaluation/run_benchmark.py --benchmark external_v1 \
      --representation "$rep" --evaluator "$ev" --execute >> "$LOG" 2>&1
    rc=$?
    echo "--- END rep=$rep evaluator=$ev rc=$rc $(date -Iseconds) ---" >> "$LOG"
  done
done

echo "=== DRIVER DONE $(date -Iseconds) ===" >> "$LOG"
