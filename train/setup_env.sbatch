#!/usr/bin/env bash
#SBATCH --job-name=mlsd-env
#SBATCH --partition=cpu
#SBATCH --qos=general-short
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# Окружение обучения Raster2Seq (ДЗ 3 MLSD): torch 2.6 + CUDA 12.4 из pip и зависимости кода авторов.
# CUDA-операцию MultiScaleDeformableAttention собирает следующее задание - build_ops_cluster.sbatch.
# usage (из ~/mlsd): sbatch train/setup_env.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
V=$HOME/venvs/mlsd-r2s
# на нодах нет ensurepip: venv без pip, pip ставим в него pip-ом соседнего окружения (pip >= 22.3 умеет --python)
[ -x "$V/bin/pip" ] || { rm -rf "$V"; python3 -m venv --without-pip "$V"; "$HOME/venvs/pcb-ml/bin/python" -m pip --python "$V/bin/python" install -q pip; }
P=$V/bin/pip
$P install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
$P install -q "numpy<2" "matplotlib<3.9" opencv-python-headless scikit-image shapely scipy pycocotools imageio wandb plotly \
  fvcore iopath omegaconf termcolor tabulate yacs cloudpickle tqdm pillow huggingface_hub setuptools wheel ninja \
  descartes webcolors drawsvg cairosvg plyfile svgpathtools svgwrite timm fairscale rapidocr-onnxruntime
"$V/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
