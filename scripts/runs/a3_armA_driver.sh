#!/bin/bash
# A3 arm A (WSI-EAF factorial): Tile-EAF src02_keep15 tiles -> vanilla TITAN, all tiles (bl__random_k__r1.00_s0__tile__titan).
# Export (GPU, inference only) on every slide-level benchmark, then the frozen evaluators via the EAF override slot.
cd /data2/home/vcivale/projects/imaging/EAF
source ~/miniconda3/etc/profile.d/conda.sh
conda activate eaf_env
set -u
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N="nice -n 19 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
D=$EAF_WSI_ROOT/caches/wsi_eaf; REP=bl__random_k__r1.00_s0__tile__titan
LOG=logs/a3_armA; mkdir -p $LOG
say() { echo "[$(date "+%F %T")] $*" >> $LOG/driver.log; }
step() { name=$1; shift; say "START $name"; $N python -u "$@" > $LOG/$name.log 2>&1; rc=$?; say "END $name rc=$rc"; return $rc; }
done_ok() { grep -q "END $1 rc=0" $LOG/driver.log 2>/dev/null; }  # resume: skip completed steps
for k in tcga_v1 cptac_v1 cptac_v1_ext surgen_v1 valentino_v1 valentino_braf_v1 bracs_v1 mut_het_rcc_v1 ucla_lung_v1; do
  done_ok export_$k && continue
  step export_$k scripts/features/export_baseline_embeddings.py --cache-key $k --method random_k --budgets 1.00 --seeds 0 \
    --eaf tile --readout titan --device cuda:0 || say "FAILED export $k (continuing; its evaluation is skipped)"
done
done_ok eval_tcga_cls || step eval_tcga_cls scripts/evaluation/evaluate_tcga_classification.py --representation eaf_keep15 --seeds 42 43 44 45 46 \
  --n-bootstrap 2000 --cache-override-b "*=$D/tcga_v1/$REP"
EXT=""; for c in BRCA COAD LUAD READ; do EXT="$EXT --cache-override-eaf TCGA-$c=$D/tcga_v1/$REP/TCGA-$c"; done
for c in BRCA COAD LUAD; do EXT="$EXT --cache-override-eaf CPTAC-$c=$D/cptac_v1/$REP/CPTAC-$c"; done
done_ok eval_external || step eval_external scripts/evaluation/evaluate_tcga_cptac_external.py --representation eaf_keep15 --classifiers mlp logreg \
  --seeds 42 43 44 45 46 --n-bootstrap 2000 --device cpu --tcga-label-source cptac_harmonized --label-equivalence-ok true $EXT
done_ok eval_tcga_surv || step eval_tcga_surv scripts/evaluation/evaluate_tcga_survival.py --eaf-subdir $REP \
  --metrics-validated-report $EAF_WSI_ROOT/results/audits/tcga_survival/metric_validation_v2.json
done_ok eval_panel || step eval_panel scripts/evaluation/evaluate_pathobench_panel.py --tasks bracs/slidelevel_coarse bracs/slidelevel_fine \
  mut_het_rcc/BAP1_mutation mut_het_rcc/PBRM1_mutation mut_het_rcc/SETD2_mutation ucla_lung/progression_regression \
  valentino/valentino_msi valentino/valentino_molecular_subtype --cache-override-eaf bracs=$D/bracs_v1/$REP \
  --cache-override-eaf mut_het_rcc=$D/mut_het_rcc_v1/$REP --cache-override-eaf ucla_lung=$D/ucla_lung_v1/$REP \
  --cache-override-eaf valentino=$D/valentino_v1/$REP
done_ok eval_valentino_surv || step eval_valentino_surv scripts/evaluation/evaluate_pathobench_extension.py --group valentino_surv --cache-override-eaf valentino=$D/valentino_v1/$REP
done_ok eval_surgen || step eval_surgen scripts/evaluation/evaluate_pathobench_extension.py --group surgen --cache-override-eaf surgen_sr386=$D/surgen_v1/$REP
done_ok export_valentino_braf_v1 && ! done_ok eval_braf && step eval_braf scripts/evaluation/evaluate_pathobench_extension.py --group valentino_braf --cache-override-eaf valentino_braf=$D/valentino_braf_v1/$REP
X=""; for c in ccrcc gbm hnsc ov pda ucec; do X="$X --cache-override-eaf cptac_$c=$D/cptac_v1_ext/$REP"; done
done_ok eval_cptac_ext || step eval_cptac_ext scripts/evaluation/evaluate_pathobench_extension.py --group cptac_ext $X
say A3_ARMA_DONE
