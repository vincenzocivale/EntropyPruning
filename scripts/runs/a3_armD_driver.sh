#!/bin/bash
# A3 arm D: WSI-EAF recipe (src01_keep15, LoRA r8, 10 epochs) with the cls_topk selector instead of the forecaster.
cd /data2/home/vcivale/projects/imaging/EAF
source ~/miniconda3/etc/profile.d/conda.sh
conda activate eaf_env
set -u
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI WANDB_MODE=offline PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=$EAF_WSI_ROOT
LOG=logs/a3_armD; mkdir -p $LOG
echo "[$(date "+%F %T")] START train" >> $LOG/driver.log
nice -n 19 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -u scripts/training/distill_wsi_titan.py \
  --experiment-id wsi_factorial_armD_conch15_titan --variant-id clstopk_src01_keep15 --selector cls_topk \
  --tile-input-root $W/caches/tile_eaf/histai_core_v1/conch_v15__pruned_src02_keep15 \
  --teacher-wsi-root $W/caches/wsi_eaf/histai_core_v1/conch_v15__titan \
  --forecaster-checkpoint $W/checkpoints/wsi_eaf/forecaster/wsi_source_ablation_conch15_titan/src01/seed_42/best.pt \
  --keep-ratio 0.15 --exclude-cohort HISTAI-mixed HISTAI-skin-b2 --train-fraction 0.7 --validation-fraction 0.15 \
  --split-seed 17 --patch-size-level0 512 --lora-r 8 --lora-alpha 32 --lora-dropout 0.05 --epochs 10 --lr 1e-4 \
  --weight-decay 1e-4 --cosine-weight 1.0 --mse-weight 1.0 --pairwise-weight 0.25 --slides-per-step 16 \
  --num-workers 4 --amp-dtype bf16 --seed 42 --early-stopping-patience 6 --resume > $LOG/train.log 2>&1
echo "[$(date "+%F %T")] END train rc=$?" >> $LOG/driver.log
