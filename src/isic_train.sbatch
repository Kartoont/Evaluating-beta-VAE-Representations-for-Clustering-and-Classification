#!/bin/bash
# Train on ISIC 2019: one array task per config (9 betas + AE); each task trains seeds 0-4 one after the other.
# Needs $VSC_DATA/isic2019_64.npz from isic_prepare.sbatch.
# Finished runs (model.pt present) are skipped, so the whole array can be resubmitted safely.
# IMPORTANT: --array must be 0-(number of CONFIGS - 1); change both together.
# Submit from the project folder:
#   module swap cluster/joltik && mkdir -p logs && sbatch isic_train.sbatch
# Only one config, e.g. beta=4 (index 6):  sbatch --array=6 isic_train.sbatch
#SBATCH --job-name=isic
#SBATCH --array=0-9
#SBATCH --gres=gpu:1                    # if rejected, try: --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=toon.mennes@ugent.be
#SBATCH --partition=joltik

cd "$VSC_HOME/Evaluating-beta-VAE-Representations-for-Clustering-and-Classification"

module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
module load torchvision/0.16.0-foss-2023a-CUDA-12.1.1
source "$VSC_DATA/venvs/bvae_2023a/bin/activate"

set -euo pipefail
export PYTHONUNBUFFERED=1

ISIC_FILE="$VSC_DATA/isic2019_64.npz"
OUT_ROOT="$VSC_DATA/runs/isic"
# ISIC has ~17.7k training images (CelebA: 162.8k), so it needs more epochs for a comparable number of
# gradient steps: CelebA 20 epochs ~ 25k steps; ISIC 150 epochs ~ 21k steps. Check that the loss has plateaued.
EPOCHS=150
LATENT=32

CONFIGS=("vae 0.01" "vae 0.1" "vae 0.25" "vae 0.5" "vae 1" "vae 2" "vae 4" "vae 8" "vae 16" "ae 0")
SEEDS=(0 1 2 3 4)

if [ "$SLURM_ARRAY_TASK_ID" -ge "${#CONFIGS[@]}" ]; then
  echo "ERROR: array index $SLURM_ARRAY_TASK_ID is outside 0-$((${#CONFIGS[@]} - 1)); fix --array"; exit 1
fi
read -r KIND BETA <<< "${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
echo "Task $SLURM_ARRAY_TASK_ID -> model=$KIND beta=$BETA seeds=${SEEDS[*]}"

echo "== environment =="
echo "Node: $(hostname)"; lscpu | grep "Model name" || true
which python; python --version
python -c "import torch, torchvision; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| cuda:', torch.cuda.is_available())"
python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { echo "ERROR: no CUDA GPU visible in this job"; exit 1; }

echo "== data pre-flight =="
[ -f "$ISIC_FILE" ] || { echo "ERROR: $ISIC_FILE not found; run isic_prepare.sbatch first"; exit 1; }
python - <<EOF
import sys, torch
sys.path.insert(0, "src")
from isic_data import get_isic_datasets
tr, va, te = get_isic_datasets("$ISIC_FILE")
print("split sizes:", len(tr), len(va), len(te), "| classes:", tr.classes)
print("train class counts:", torch.bincount(tr.labels, minlength=len(tr.classes)).tolist())
x, y = tr[0]
print("first sample:", tuple(x.shape), "label", int(y), "| range", float(x.min()), float(x.max()))
EOF

status=0
for SEED in "${SEEDS[@]}"; do
  if [ "$KIND" = "ae" ]; then NAME="ae_seed${SEED}"; else NAME="vae_beta${BETA}_seed${SEED}"; fi
  if [ -f "$OUT_ROOT/$NAME/model.pt" ]; then
    echo "== $NAME already finished, skipping =="; continue
  fi
  echo "== training $NAME =="
  python src/train.py \
      --dataset isic --isic_file "$ISIC_FILE" \
      --model "$KIND" --beta "$BETA" --seed "$SEED" \
      --epochs "$EPOCHS" --latent_dim "$LATENT" \
      --num_workers 2 \
      --output_dir "$OUT_ROOT/$NAME" \
    || { echo "FAILED: $NAME"; status=1; }
done

echo "== done: $(ls "$OUT_ROOT" | wc -l) run folders in $OUT_ROOT =="
exit $status
