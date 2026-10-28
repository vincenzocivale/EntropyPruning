#!/bin/bash
# A4 WSI part (roadmap 1.2): TITAN attention predictability on the WSI-EAF forecaster validation split.
cd /data2/home/vcivale/projects/imaging/EAF
source ~/miniconda3/etc/profile.d/conda.sh
conda activate eaf_env
set -u
C=/data2/home/vcivale/data/WSI/checkpoints/wsi_eaf/forecaster/wsi_source_ablation_conch15_titan
LOG=logs/a4_predictability; mkdir -p $LOG
echo "[$(date "+%F %T")] START wsi" >> $LOG/driver.log
nice -n 19 env EAF_WSI_ROOT=/data2/home/vcivale/data/WSI OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -u scripts/analysis/wsi_attention_predictability.py --experiment-id wsi_attention_predictability_v1 \
  --variant-id conch15_titan --forecaster 0=$C/src00/seed_42/best.pt --forecaster 1=$C/src01/seed_42/best.pt \
  > $LOG/wsi.log 2>&1
echo "[$(date "+%F %T")] END wsi rc=$?" >> $LOG/driver.log
