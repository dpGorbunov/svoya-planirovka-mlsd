#!/usr/bin/env bash
#SBATCH --job-name=mlsd-train
#SBATCH --partition=gpu
#SBATCH --qos=general-normal
#SBATCH --gres=gpu:h200:2
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
# Обучение Raster2Seq на делении из диздока. Гиперпараметры: батч 32 всего (BATCH на карту x NGPU), lr 4e-4,
# сетка 32, коэффициенты потерь. Старт - публичные веса авторов (cubicasa5k). Чекпойнт каждую эпоху в HOME, атомарно;
# после вытеснения задание стартует заново и продолжает с последнего чекпойнта. Валидация каждой эпохи - фоном (val_watch.sh).
# usage (из ~/mlsd): JOB=<имя> NGPU=2 BATCH=16 EPOCHS=60 LR_DROP=40 sbatch train/train.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
JOB=${JOB:-pik_split_cc5k}; NGPU=${NGPU:-2}; BATCH=${BATCH:-16}; LR=${LR:-4e-4}; EPOCHS=${EPOCHS:-60}; LR_DROP=${LR_DROP:-40}
V=$HOME/venvs/mlsd-r2s; M=$HOME/mlsd; RUN=$M/runs/$JOB; mkdir -p "$RUN/val"
COCO_SRC=${COCO_SRC:-$M/data/coco}; DATA=$SLURM_CACHE_DIR/mlsd-$(basename "$COCO_SRC")-v1; mkdir -p "$DATA"; rsync -a "$COCO_SRC/" "$DATA/"
LRB=$("$V/bin/python" -c "print($LR/10)")
{
  echo "== $(date '+%F %T') job $SLURM_JOB_ID node $(hostname) restart ${SLURM_RESTART_COUNT:-0}"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  "$V/bin/python" -c "import torch, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda)"
  sha256sum weights/cubicasa5k-model.pth train/raster2seq.patch train/cluster_patch.py
  echo "job $JOB gpus $NGPU batch/gpu $BATCH lr $LR lr_backbone $LRB epochs $EPOCHS lr_drop $LR_DROP data $COCO_SRC"
} >> "$RUN/env.log"
sed -i '/train done/d' "$RUN/env.log"
bash train/val_watch.sh "$JOB" "$DATA" >> "$RUN/val/watch.log" 2>&1 &
WATCH=$!
# Код авторов загружает --start_from_checkpoint после --resume и затирает им восстановленные веса,
# поэтому публичные веса передаются только при запуске с нуля.
if [ -f "$RUN/$JOB/checkpoint.pth" ]; then START=(--resume "$RUN/$JOB/checkpoint.pth"); else START=(--start_from_checkpoint "$M/weights/cubicasa5k-model.pth"); fi
export WANDB_MODE=disabled WANDB_SILENT=true OMP_NUM_THREADS=4
cd raster2seq
srun "$V/bin/python" -m torch.distributed.run --nproc_per_node="$NGPU" --master_port=$((20000 + RANDOM % 20000)) main_ddp.py \
  --dataset_name=pik --dataset_root="$DATA" --semantic_classes=19 --job_name="$JOB" --batch_size "$BATCH" --num_workers 8 \
  --input_channels=3 --output_dir "$RUN" --poly2seq --seq_len 512 --num_bins 32 --ckpt_every_epoch=1 --eval_every_epoch=1000 \
  --label_smoothing 0.1 --epochs "$EPOCHS" --lr_drop "$LR_DROP" --cls_loss_coef 5 --coords_loss_coef 20 --room_cls_loss_coef 1 \
  --ema4eval --disable_poly_refine --dec_attn_concat_src --per_token_sem_loss --jointly_train --converter_version v3 --use_anchor \
  --image_size 512 --lr "$LR" --lr_backbone "$LRB" "${START[@]}" >> "$RUN/train.out" 2>&1
echo "$(date '+%F %T') train done" >> "$RUN/env.log"
wait "$WATCH" || true  # валидацию могли остановить вручную; её код завершения на итог обучения не влияет
