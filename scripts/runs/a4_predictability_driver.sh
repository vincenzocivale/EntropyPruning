#!/bin/bash
# A4 (roadmap 1.2): tile attention predictability, src00-03, CONCH v1.5 + Virchow2/UNI2-h (register diagnostics).
# Inference only on frozen HISTAI validation tiles. Usage: nohup setsid bash scripts/runs/a4_predictability_driver.sh &

cd /data2/home/vcivale/projects/imaging/EAF
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate eaf_env
set -u
C=/data2/home/vcivale/data/WSI/checkpoints/tile_eaf
M=/data2/home/vcivale/data/WSI/datasets/pretraining/histai_eaf_wsi_v1/manifests/conch_v15_complete_v1/slides.csv
LOG=logs/a4_predictability; mkdir -p $LOG
COMMON="--experiment-id tile_attention_predictability_v1 --manifest $M --data-root /data2/home/vcivale/data/WSI --layers 0 1 2 3 --num-workers 8 --host hal"
run() { v=$1; shift; echo "[$(date "+%F %T")] START $v" >> $LOG/driver.log
  nice -n 19 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    python -u scripts/analysis/tile_attention_predictability.py $COMMON --variant-id $v "$@" > $LOG/$v.log 2>&1
  echo "[$(date "+%F %T")] END $v rc=$?" >> $LOG/driver.log; }
run conch15 --model-name titan \
  --forecaster 0=$C/conch_v15/conch_v15_src00/best_conch_v15_src00.pt \
  --forecaster 1=$C/forecaster/tile_source_ablation_conch15/src01/seed_42/best.pt \
  --forecaster 2=$C/conch_v15/conch_v15_src02/best_conch_v15_src02.pt \
  --forecaster 3=$C/forecaster/tile_source_ablation_conch15/src03/seed_42/best.pt
run virchow2 --model-name virchow2 --register-diagnostics --forecaster 2=$C/forecaster/tile_forecaster_virchow2/src02/seed_42/best.pt
run uni2h --model-name uni2h --register-diagnostics --forecaster 2=$C/forecaster/tile_forecaster_uni2h/src02/seed_42/best.pt
echo "[$(date "+%F %T")] A4_DONE" >> $LOG/driver.log
