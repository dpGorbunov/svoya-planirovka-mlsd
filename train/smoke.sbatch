#!/usr/bin/env bash
#SBATCH --job-name=mlsd-smoke
#SBATCH --partition=gpu
#SBATCH --qos=general-debug
#SBATCH --gres=gpu:h200:1
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# Проверка до долгого запуска на маленьком наборе (64 обучающих, 16 валидационных чертежей): эпоха 1, затем продолжение
# с чекпойнта до эпохи 2; фоновая валидация оценивает обе эпохи и пишет val.log. usage (из ~/mlsd): sbatch train/smoke.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
V=$HOME/venvs/mlsd-r2s; M=$HOME/mlsd
"$V/bin/python" - <<'PY'
import json, os
from pathlib import Path
src, dst = Path.home() / "mlsd/data/coco", Path.home() / "mlsd/data/coco-mini"
(dst / "annotations").mkdir(parents=True, exist_ok=True)
for part, n in (("train", 64), ("val", 16)):
    a = json.load(open(src / "annotations" / f"{part}.json"))
    ims = a["images"][:n]; ids = {i["id"] for i in ims}
    a["images"], a["annotations"] = ims, [x for x in a["annotations"] if x["image_id"] in ids]
    (dst / part).mkdir(exist_ok=True)
    for i in ims:
        t = dst / part / i["file_name"]
        if not t.exists():
            os.symlink(src / part / i["file_name"], t)
    json.dump(a, open(dst / "annotations" / f"{part}.json", "w"))
print("mini ok")
PY
rm -rf "$M/runs/smoke"
JOB=smoke NGPU=1 BATCH=16 EPOCHS=1 COCO_SRC=$M/data/coco-mini bash train/train.sbatch
JOB=smoke NGPU=1 BATCH=16 EPOCHS=2 COCO_SRC=$M/data/coco-mini bash train/train.sbatch
ls "$M/runs/smoke/smoke/"; grep -c "Epoch: \[1\]" "$M/runs/smoke/train.out"; cat "$M/runs/smoke/val/val.log" "$M/runs/smoke/val/watch.log"; echo SMOKE-DONE
