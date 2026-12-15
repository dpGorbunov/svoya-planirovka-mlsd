#!/bin/bash
# Помощник дооценки: второй процесс на той же карте, что задача val_all.sbatch (карта при оценке загружена на четверть).
# То же расписание эпох и та же чётность, но с конца; эпоху, которую уже начал кто-то другой, пропускает.
# usage (из ~/mlsd, шагом внутри задания): srun --jobid=<задача> --overlap -n1 bash train/val_help.sh <JOB> <coco> <чётность>
set -uo pipefail
JOB=$1; DATA=$2; PAR=$3; EPOCHS=${EPOCHS:-60}; LR_DROP=${LR_DROP:-40}
V=$HOME/venvs/mlsd-r2s; M=$HOME/mlsd; RUN=$M/runs/$JOB; CK=$RUN/$JOB; VAL=$RUN/val
sched=(); n=0
for ck in $(ls "$CK"/checkpoint0*.pth 2>/dev/null | sort); do
  e=$(basename "$ck" .pth); e=$((10#${e#checkpoint}))
  if [ "$e" -lt "$LR_DROP" ]; then [ $((e % 4)) -eq 0 ] || continue; else [ $((e % 2)) -eq 0 ] || [ "$e" -eq $((EPOCHS - 1)) ] || continue; fi
  n=$((n + 1)); [ $((n % 2)) -eq "$PAR" ] && sched+=("$e")
done
for ((i = ${#sched[@]} - 1; i >= 0; i--)); do
  e=${sched[$i]}; E=$(printf %04d "$e")
  [ -f "$VAL/e$E.json" ] || [ -f "$VAL/predict-e$E.log" ] && continue
  P=${SLURM_JOB_SCRATCH:-/tmp}/help-preds-e$e; t0=$(date +%s)
  "$V/bin/python" -W ignore "$M/train/predict.py" --root "$M/raster2seq" --coco "$DATA" --labels "$M/data/labels-v3" \
    --checkpoint "$CK/checkpoint$E.pth" --split val --out "$P" --batch 128 > "$VAL/predict-e$E.log" 2>&1 || continue
  "$V/bin/python" "$M/train/bench.py" "$M/data/labels-v3" "$P" "$VAL/val-codes.txt" --out "$VAL/e$E.json.tmp" > /dev/null
  [ -f "$VAL/e$E.json" ] || mv "$VAL/e$E.json.tmp" "$VAL/e$E.json"; rm -rf "$P" "$VAL/e$E.json.tmp"
  echo "$(date '+%F %T') help e$e $(( $(date +%s) - t0 ))s"
done
