#!/usr/bin/env bash
#SBATCH --job-name=mlsd-valall
#SBATCH --partition=gpu
#SBATCH --qos=general-short
#SBATCH --gres=gpu:h200:1
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --array=0-1
#SBATCH --requeue
#SBATCH --output=logs/%x-%A_%a.out
# Оценка чекпойнтов на val после обучения, две карты параллельно. Оценка одной эпохи на 818 чертежах занимает около
# 5 минут, поэтому эпохи по расписанию: до снижения lr каждая четвёртая, после - каждая вторая и последняя.
# Задача массива N берёт каждую вторую эпоху из расписания. Только предсказание и bench (eNNNN.json); val.log,
# лучшая эпоха и удаление чекпойнтов - в val_finalize.py. usage (из ~/mlsd): JOB=<имя> sbatch train/val_all.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
JOB=${JOB:-pik_split_cc5k}; EPOCHS=${EPOCHS:-60}; LR_DROP=${LR_DROP:-40}; V=$HOME/venvs/mlsd-r2s; M=$HOME/mlsd; RUN=$M/runs/$JOB; CK=$RUN/$JOB; VAL=$RUN/val
DATA=$SLURM_CACHE_DIR/mlsd-coco-v1; mkdir -p "$DATA"; rsync -a "$M/data/coco/" "$DATA/"
n=0
for ck in $(ls "$CK"/checkpoint0*.pth 2>/dev/null | sort); do
  e=$(basename "$ck" .pth); e=$((10#${e#checkpoint})); E=$(printf %04d $e)
  if [ "$e" -lt "$LR_DROP" ]; then [ $((e % 4)) -eq 0 ] || continue; else [ $((e % 2)) -eq 0 ] || [ "$e" -eq $((EPOCHS - 1)) ] || continue; fi
  n=$((n + 1)); [ $((n % 2)) -eq "$SLURM_ARRAY_TASK_ID" ] || continue
  [ -f "$VAL/e$E.json" ] && continue
  P=$SLURM_JOB_SCRATCH/preds-e$e; t0=$(date +%s)
  srun "$V/bin/python" -W ignore train/predict.py --root "$M/raster2seq" --coco "$DATA" --labels "$M/data/labels-v3" \
    --checkpoint "$ck" --split val --out "$P" --batch 128 > "$VAL/predict-e$E.log" 2>&1
  "$V/bin/python" train/bench.py "$M/data/labels-v3" "$P" "$VAL/val-codes.txt" --out "$VAL/e$E.json.tmp" > /dev/null
  mv "$VAL/e$E.json.tmp" "$VAL/e$E.json"; rm -rf "$P"
  echo "$(date '+%F %T') e$e $(( $(date +%s) - t0 ))s"
done
