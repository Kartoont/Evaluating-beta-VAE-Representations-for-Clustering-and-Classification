#!/bin/bash
# One-time ISIC 2019 preprocessing (CPU only, no GPU): crops/resizes to 64x64 and creates the
# lesion-grouped train/val/test split. Writes $VSC_DATA/isic2019_64.npz (~0.2-0.3 GB).
# Submit from the project folder:
#   module swap cluster/joltik && mkdir -p logs && sbatch isic_prepare.sbatch
# If joltik rejects a job without a GPU, add "#SBATCH --gres=gpu:1" for this one step.
#SBATCH --job-name=isic_prepare
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=toon.mennes@ugent.be
#SBATCH --partition=joltik

cd "$VSC_HOME/Evaluating-beta-VAE-Representations-for-Clustering-and-Classification"

# Same modules as the training jobs (they provide numpy and Pillow); no torch code is run here.
module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
module load torchvision/0.16.0-foss-2023a-CUDA-12.1.1

set -euo pipefail
export PYTHONUNBUFFERED=1

ISIC_IMAGES="$VSC_DATA/CHANGE_ISIC_2019_Training_Input.zip"            # CHANGE: directory, .zip or .tar(.gz) with the training jpgs
ISIC_LABELS="$VSC_DATA/CHANGE_ISIC_2019_Training_GroundTruth.csv"      # CHANGE
ISIC_META="$VSC_DATA/CHANGE_ISIC_2019_Training_Metadata.csv"           # CHANGE (needed for the lesion-grouped split)
OUT="$VSC_DATA/isic2019_64.npz"

# The split must never change once models are trained on it.
if [ -f "$OUT" ]; then
  echo "$OUT already exists; delete it by hand if you really want to redo the preprocessing and the split."
  exit 0
fi

for f in "$ISIC_IMAGES" "$ISIC_LABELS" "$ISIC_META"; do
  [ -e "$f" ] || { echo "ERROR: $f not found (edit the CHANGE lines)"; exit 1; }
done

python src/prepare_isic.py \
    --images "$ISIC_IMAGES" --labels "$ISIC_LABELS" --metadata "$ISIC_META" \
    --out "$OUT" --split_seed 0

ls -lh "$OUT"
