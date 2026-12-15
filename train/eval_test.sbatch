#!/usr/bin/env bash
#SBATCH --job-name=mlsd-test
#SBATCH --partition=gpu
#SBATCH --qos=general-short
#SBATCH --gres=gpu:h200:1
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# Итоговая оценка. Тест используется один раз: лучшая по валидации эпоха (best.json) -> предсказания на test ->
# стенды bench.py и bench_v2.py на ответе модели; общие шаги (postprocess.py: петля, масштаб по
# числам, отказ) -> метрики диздока (doc_metrics.py) со срезами. Бейзлайн на правилах - те же шаги на val и test.
# Все отчёты и предсказания (JSON, без картинок) - в runs/<JOB>/test/. usage (из ~/mlsd): JOB=<имя> sbatch train/eval_test.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
JOB=${JOB:-pik_split_cc5k}; V=$HOME/venvs/mlsd-r2s; M=$HOME/mlsd; RUN=$M/runs/$JOB; T=$RUN/test; L=$M/data/labels-v3
mkdir -p "$T"
DATA=$SLURM_CACHE_DIR/mlsd-coco-v1; mkdir -p "$DATA"; rsync -a "$M/data/coco/" "$DATA/"
"$V/bin/python" -c "import rapidocr_onnxruntime" 2>/dev/null || "$V/bin/pip" install -q rapidocr-onnxruntime
for part in val test; do
  "$V/bin/python" -c "import json; print('\n'.join(i['code'] for i in json.load(open('$DATA/annotations/$part.json'))['images']))" > "$T/$part-codes.txt"
done
BEST=$("$V/bin/python" -c "import json; print(json.load(open('$RUN/val/best.json'))['epoch'])")
echo "== $(date '+%F %T') лучшая эпоха по val: $BEST" | tee -a "$T/eval.log"
export WORKERS=14 OMP_NUM_THREADS=2
# модель на тесте
[ "$(ls "$T/model-raw" 2>/dev/null | wc -l)" -ge "$(wc -l < "$T/test-codes.txt")" ] || srun "$V/bin/python" -W ignore train/predict.py --root "$M/raster2seq" --coco "$DATA" --labels "$L" \
  --checkpoint "$RUN/$JOB/checkpoint$(printf %04d "$BEST").pth" --split test --out "$T/model-raw" --batch 128 >> "$T/eval.log" 2>&1
"$V/bin/python" train/bench.py "$L" "$T/model-raw" "$T/test-codes.txt" --out "$T/model-bench_v1.json" > /dev/null
"$V/bin/python" train/postprocess.py "$T/model-raw" "$DATA" test "$L" "$T/model-pp" >> "$T/eval.log"
"$V/bin/python" train/bench_v2.py "$L" "$T/model-pp" "$T/test-codes.txt" --out "$T/model-bench_v2.json" > /dev/null
"$V/bin/python" train/doc_metrics.py "$L" "$T/model-pp" "$T/test-codes.txt" data/layouts.json --out "$T/model-doc.json" > /dev/null
# бейзлайн на val и test
for part in val test; do
  "$V/bin/python" train/rules_baseline.py "$DATA" "$L" "$part" "$T/base-$part-raw" >> "$T/eval.log"
  "$V/bin/python" train/postprocess.py "$T/base-$part-raw" "$DATA" "$part" "$L" "$T/base-$part-pp" >> "$T/eval.log"
  "$V/bin/python" train/doc_metrics.py "$L" "$T/base-$part-pp" "$T/$part-codes.txt" data/layouts.json --out "$T/base-$part-doc.json" > /dev/null
done
echo "== $(date '+%F %T') eval done" | tee -a "$T/eval.log"
