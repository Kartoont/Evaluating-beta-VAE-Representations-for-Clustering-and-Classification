#!/bin/bash
# Full sweep as one job array: 10 entries (AE + 9 betas) x 5 seeds = 50 tasks.
# Edit the #SBATCH lines (partition, GPU request, time) for your cluster.
#SBATCH --job-name=bvae
#SBATCH --array=0-49
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
mkdir -p logs

ENTRIES=(ae 0.1 0.25 0.5 1 2 4 8 16 32)   # "ae" = plain autoencoder baseline
SEEDS=(0 1 2 3 4)                          # same seeds for every beta (paired design)

entry=${ENTRIES[$((SLURM_ARRAY_TASK_ID / ${#SEEDS[@]}))]}
seed=${SEEDS[$((SLURM_ARRAY_TASK_ID % ${#SEEDS[@]}))]}

# Compute nodes often have no internet: copy data to node-local scratch first.
DATA=${DATA:-data/CelebA}
DATASET=${DATASET:-celeba}

# module load / conda activate here, e.g.:
# source ~/envs/bvae/bin/activate

if [ "$entry" = "ae" ]; then
  python src/train.py --dataset "$DATASET" --data_root "$DATA" --model ae --seed "$seed" \
      --epochs 30 --latent_dim 32 --num_workers "$SLURM_CPUS_PER_TASK"
else
  python src/train.py --dataset "$DATASET" --data_root "$DATA" --model vae --beta "$entry" --seed "$seed" \
      --epochs 30 --latent_dim 32 --num_workers "$SLURM_CPUS_PER_TASK"
fi
