#!/bin/bash
# Train CelebA models as a small job array (4 tasks, all seed 0):
#   task 0: VAE beta=1   task 1: VAE beta=4   task 2: VAE beta=16   task 3: plain AE
# Submit from the project folder:
#   module swap cluster/joltik && mkdir -p logs && sbatch celeba_train.sbatch
# Train only one config, e.g. beta=4:  sbatch --array=1 celeba_train.sbatch
#SBATCH --job-name=celeba
#SBATCH --array=0-9
#SBATCH --gres=gpu:1                    # if rejected, try: --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=toon.mennes@ugent.be
#SBATCH --partition=joltik

cd "$VSC_HOME/Evaluating-beta-VAE-Representations-for-Clustering-and-Classification"

# Modules first, `set -u` afterwards. Same module set as the sanity job; no venv.
module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
module load torchvision/0.16.0-foss-2023a-CUDA-12.1.1
source "$VSC_DATA/venvs/bvae_2023a/bin/activate"

set -euo pipefail
export PYTHONUNBUFFERED=1

OUT_ROOT="$VSC_DATA/runs/celeba"
SEED=0
EPOCHS=20
LATENT=32

CONFIGS=("vae 0.01" "vae 0.1" "vae 0.25" "vae 0.5" "vae 1" "vae 2" "vae 4" "vae 8" "vae 16" "ae 0")
read -r KIND BETA <<< "${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
if [ "$KIND" = "ae" ]; then NAME="ae_seed${SEED}"; else NAME="vae_beta${BETA}_seed${SEED}"; fi
echo "Task $SLURM_ARRAY_TASK_ID -> model=$KIND beta=$BETA seed=$SEED -> $OUT_ROOT/$NAME"

echo "== environment =="
echo "Node: $(hostname)"; lscpu | grep "Model name" || true
which python; python --version
python -c "import torch, torchvision; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| cuda:', torch.cuda.is_available())"
python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { echo "ERROR: no CUDA GPU visible in this job"; exit 1; }

echo "== extract CelebA to node-local disk =="
: "${TMPDIR:?TMPDIR is not set in this job}"
echo "TMPDIR=$TMPDIR"; df -h "$TMPDIR"
mkdir -p "$TMPDIR/celeba"
tar -xzf "$VSC_DATA/CelebA_compressed.tar.gz" -C "$TMPDIR/celeba"     # gives img_align_celeba/ + list_eval_partition.txt
# Optional labels: put list_attr_celeba.txt in $VSC_DATA and it is copied here (training itself does not need it)
if [ -f "$VSC_DATA/list_attr_celeba.txt" ]; then
  cp "$VSC_DATA/list_attr_celeba.txt" "$TMPDIR/celeba/"
else
  echo "NOTE: no list_attr_celeba.txt found -> training without labels (latents saved without labels)"
fi

DATA_ROOT="$TMPDIR/celeba"
ls "$DATA_ROOT"
echo "== data pre-flight (fails fast if the CelebA layout is not found) =="
python - <<EOF
import sys
sys.path.insert(0, "src")
from dataset import get_celeba_datasets
tr, va, te = get_celeba_datasets("$DATA_ROOT")
print("split sizes:", len(tr), len(va), len(te))     # expect 162770 19867 19962
item = tr[0]
x = item[0] if isinstance(item, (tuple, list)) else item
print("first sample:", tuple(x.shape), "| has attributes:", isinstance(item, (tuple, list)))
EOF

echo "== training =="
python src/train.py \
    --dataset celeba --data_root "$DATA_ROOT" \
    --model "$KIND" --beta "$BETA" --seed "$SEED" \
    --epochs "$EPOCHS" --latent_dim "$LATENT" \
    --num_workers "$SLURM_CPUS_PER_TASK" \
    --output_dir "$OUT_ROOT/$NAME"

echo "== done: $(ls "$OUT_ROOT/$NAME") =="
