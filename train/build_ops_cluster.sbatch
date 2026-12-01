#!/usr/bin/env bash
#SBATCH --job-name=mlsd-ops
#SBATCH --partition=cpu
#SBATCH --qos=general-short
#SBATCH --time=00:40:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
# CUDA-операция MultiScaleDeformableAttention под H200 (sm_90). На нодах нет CUDA toolkit, а pip-пакет nvcc 12.4 содержит
# только ptxas, поэтому компилятор nvcc 12.4 и заголовки cudart ставим micromamba-й (conda без прав администратора)
# в ~/venvs/cuda124; заголовки cuBLAS/cuSPARSE/cuSOLVER берём из pip-пакетов nvidia в venv с torch.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
V=$HOME/venvs/mlsd-r2s; C=$HOME/venvs/cuda124; MM=$HOME/venvs/bin/micromamba
mkdir -p "$HOME/venvs/bin"
[ -x "$MM" ] || curl -sSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$HOME/venvs" bin/micromamba
export MAMBA_ROOT_PREFIX=$SLURM_JOB_SCRATCH/mamba
[ -x "$C/bin/nvcc" ] || "$MM" create -y -q -p "$C" -c nvidia/label/cuda-12.4.1 cuda-nvcc cuda-cudart-dev
"$C/bin/nvcc" --version | tail -2
SP=$("$V/bin/python" -c "import site;print(site.getsitepackages()[0])")
ln -sfn "$C/lib" "$C/lib64"  # micromamba кладёт заголовки в include, библиотеки в lib; torch ищет lib64
# на нодах нет python3-dev: заголовки Python 3.12 (тот же минорный ABI) ставим туда же micromamba-й
[ -f "$C/include/python3.12/Python.h" ] || "$MM" install -y -q -p "$C" -c conda-forge "python=3.12"
export CPATH=$C/include/python3.12:$(ls -d "$SP"/nvidia/*/include | tr '\n' ':')
R=$HOME/mlsd/raster2seq
cd "$R/models/ops"
sed -i -E 's/\.type\(\)\.is_cuda\(\)/.is_cuda()/g; s/AT_DISPATCH_FLOATING_TYPES\(([a-z_]+)\.type\(\)/AT_DISPATCH_FLOATING_TYPES(\1.scalar_type()/g' src/cuda/*.cu src/cuda/*.h src/*.h
# сборка на CPU-ноде: setup.py авторов требует видимую карту, достаточно CUDA toolkit
sed -i 's/torch.cuda.is_available() and CUDA_HOME is not None/CUDA_HOME is not None/' setup.py
rm -rf build *.egg-info
export CUDA_HOME=$C PATH=$C/bin:$PATH TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=8 CC=gcc CXX=g++
"$V/bin/pip" install -q --no-build-isolation .
cd /
"$V/bin/python" -c "import torch, MultiScaleDeformableAttention; print('MSDA ok')"
