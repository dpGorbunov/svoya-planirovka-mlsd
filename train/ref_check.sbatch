#!/usr/bin/env bash
#SBATCH --job-name=mlsd-ref
#SBATCH --partition=cpu
#SBATCH --qos=general-short
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Эталон: разметка теста как идеальный ответ проходит те же общие шаги (OCR, масштаб, отказ) и метрики диздока.
# Показывает, сколько отказов и ошибок масштаба дают сами общие шаги, без ошибок модели.
# usage (из ~/mlsd): JOB=<имя> sbatch train/ref_check.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
JOB=${JOB:-pik_split_cc5k}; V=$HOME/venvs/mlsd-r2s; M=$HOME/mlsd; T=$M/runs/$JOB/test; L=$M/data/labels-v3
DATA=$SLURM_CACHE_DIR/mlsd-coco-v1; mkdir -p "$DATA"; rsync -a "$M/data/coco/" "$DATA/"
export WORKERS=12 OMP_NUM_THREADS=1
"$V/bin/python" train/label_as_pred.py "$L" "$T/test-codes.txt" "$T/ref-raw"
"$V/bin/python" train/postprocess.py "$T/ref-raw" "$DATA" test "$L" "$T/ref-pp"
"$V/bin/python" train/doc_metrics.py "$L" "$T/ref-pp" "$T/test-codes.txt" data/layouts.json --out "$T/ref-doc.json" | head -8
