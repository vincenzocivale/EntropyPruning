#!/usr/bin/env bash
# Pruning-critical tasks driver (protocol: EAF_paper/results_critical_tasks/PROTOCOL.md). CPU ONLY.
# Mirrors scripts/runs/camelyon_eval_driver.sh conventions (nice 19, 4 BLAS threads, done markers, STATUS.txt).
# Datasets: TCGA CRC (LVI / venous / PNI; tcga_v1 caches) and BRACS (atypia, DCIS; bracs_v1 caches, read-only).
# All arms used by the CAMELYON driver already exist in caches/wsi_eaf/bracs_v1 and the needed TCGA arms in tcga_v1,
# so NO GPU stage is required. A GPU stage for a new dataset (e.g. SLN-Breast) would reuse run_key() of
# camelyon_eval_driver.sh after a dataset-specific manifest builder exists; not prepared (raw data absent, see report).
# Launch:  nohup setsid bash scripts/runs/critical_tasks_driver.sh > $EAF_WSI_ROOT/logs/critical_tasks/driver.out 2>&1 < /dev/null &
# Dry run: DRY=1 bash scripts/runs/critical_tasks_driver.sh   (eligibility only, writes eligibility.csv)
set -uo pipefail
export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
renice -n 19 $$ >/dev/null 2>&1 || true
REPO=/data2/home/vcivale/projects/imaging/EAF; PY=/data2/home/vcivale/miniconda3/envs/eaf_env/bin/python
L=$EAF_WSI_ROOT/logs/critical_tasks; O=$EAF_WSI_ROOT/results/analysis/critical_tasks; mkdir -p $L/done $O
cd $REPO; export PYTHONPATH=$REPO
say() { echo "[$(date -Is)] $*" | tee -a $L/driver.log; }
status() { echo "$(date -Is) | $*" > $L/STATUS.txt; say "STATUS $*"; }
# inputs present?
for f in $O/gdc_clinical_raw/SHA256SUMS $EAF_WSI_ROOT/datasets/downstream/wsi_level/bracs_v1/histoimage.na.icar.cnr.it/BRACS.xlsx; do
  [ -e $f ] || { status "FAILED: missing $f"; exit 1; }; done
(cd $O/gdc_clinical_raw && sha256sum -c --quiet SHA256SUMS) || { status "FAILED: clinical sha256"; exit 1; }
if [ "${DRY:-0}" = 1 ]; then status "dry run"; nice -n 19 $PY scripts/analysis/eaf_critical_tasks.py --dry-run | tee -a $L/driver.log; exit 0; fi
if [ ! -e $L/done/eval ]; then status "evaluation (CPU)"
  nice -n 19 $PY scripts/analysis/eaf_critical_tasks.py >> $L/eval.log 2>&1 || { status "FAILED eval"; exit 1; }
  touch $L/done/eval; fi
status "ALL DONE"
