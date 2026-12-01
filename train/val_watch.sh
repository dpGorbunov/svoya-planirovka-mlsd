#!/bin/bash
# Валидация после каждой эпохи (фоном внутри задания обучения, на первой видимой карте):
# новый checkpointNNNN.pth -> предсказания на val (обычные веса, без EMA) -> bench.py -> строка в
# runs/<JOB>/val/val.log и полный отчёт eNNNN.json. Лучший по счёту чекпойнт остаётся, остальные удаляются после оценки
# (последний для продолжения обучения - отдельный checkpoint.pth). Выходит, когда в env.log есть "train done"
# и все чекпойнты оценены. usage: bash val_watch.sh <JOB> <coco dir>
set -uo pipefail
JOB=$1; DATA=$2; V=$HOME/venvs/mlsd-r2s; M=$HOME/mlsd
RUN=$M/runs/$JOB; CK=$RUN/$JOB; VAL=$RUN/val; mkdir -p "$VAL"
"$V/bin/python" -c "import json; print('\n'.join(i['code'] for i in json.load(open('$DATA/annotations/val.json'))['images']))" > "$VAL/val-codes.txt"
pending() { for c in $(ls "$CK"/checkpoint0*.pth 2>/dev/null | sort); do e=$(basename "$c" .pth); e=$((10#${e#checkpoint})); [ -f "$VAL/e$(printf %04d $e).json" ] || echo "$c"; done; }
while true; do
  for ck in $(pending); do
    e=$(basename "$ck" .pth); e=$((10#${e#checkpoint})); E=$(printf %04d $e)
    P=${SLURM_JOB_SCRATCH:-/tmp}/preds-$JOB-e$e
    t0=$(date +%s)
    "$V/bin/python" -W ignore "$M/train/predict.py" --root "$M/raster2seq" --coco "$DATA" --labels "$M/data/labels-v3" \
      --checkpoint "$ck" --split val --out "$P" --batch 128 > "$VAL/predict-e$E.log" 2>&1 || { echo "predict failed e$e"; continue; }
    "$V/bin/python" "$M/train/bench.py" "$M/data/labels-v3" "$P" "$VAL/val-codes.txt" --out "$VAL/e$E.json" > /dev/null
    verdict=$("$V/bin/python" "$M/train/val_line.py" "$VAL/e$E.json" "$e" "$VAL/val.log" "$VAL/best.json")
    echo "$(date '+%F %T') e$e $verdict $(( $(date +%s) - t0 ))s"
    rm -rf "$P"
    case "$verdict" in
      keep*) prev=${verdict#keep}; prev=${prev// /}; [ -n "$prev" ] && rm -f "$CK/checkpoint$(printf %04d "$prev").pth" ;;
      drop) rm -f "$ck" ;;
    esac
  done
  if grep -q "train done" "$RUN/env.log" 2>/dev/null && [ -z "$(pending)" ]; then
    echo "$(date '+%F %T') val done, best $(cat "$VAL/best.json")"; break
  fi
  sleep 30
done
