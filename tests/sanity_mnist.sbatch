#!/bin/bash
# MNIST sanity test. Edit the lines marked CHANGE, then: sbatch sanity_mnist.sbatch
#SBATCH --job-name=sanity_mnist
#SBATCH --partition=joltik          # CHANGE: a GPU partition (see your cluster's docs / `sinfo`)
#SBATCH --gres=gpu:1                   # CHANGE if your cluster uses --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "$VSC_HOME/CHANGE_PROJECT_DIR"          # CHANGE: folder that contains src/
mkdir -p logs

# CHANGE: load the same environment you tested on the login node, e.g.
# module load PyTorch/... torchvision/... scikit-learn/... matplotlib/...
# or: source "$VSC_DATA/venvs/bvae/bin/activate"

module load PyTorch/2.9.1-foss-2025b-CUDA-12.9.1
module load torchvision/0.21.0-foss-2024a
module load scikit-learn/1.8.0-gfbf-2026.1
module load matplotlib/3.10.9-gfbf-2026.1

python ../tests/smoke_test.py

python src/sanity_mnist.py \
    --epochs 10 \
    --data_root "$VSC_DATA/mnist" \
    --out "$VSC_DATA/runs/sanity_mnist" \
    --num_workers "$SLURM_CPUS_PER_TASK"
