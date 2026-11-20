#!/bin/bash
# CPU-only environment + pipeline test. No GPU requested.
# Edit the lines marked CHANGE, then (with a CPU cluster module loaded): sbatch cpu_test.sbatch
#SBATCH --job-name=cpu_test
#SBATCH --account=CHANGE_ME            # CHANGE: your project/credit account, if your cluster needs one (delete the line otherwise)
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
# Do NOT add --gres or a GPU partition.

set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$HOME/CHANGE_PROJECT_DIR"          # CHANGE: folder that contains src/
mkdir -p logs

# Same modules and venv as for the GPU job (load modules first, activate the venv last)
module load Python/3.14.2-GCCcore-15.2.0    # CHANGE if you used another version for the venv
source "$VSC_DATA/venvs/bvae/bin/activate"

echo "== 1. environment =="
which python
python -c "import torch, torchvision, sklearn, matplotlib; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| cuda available:', torch.cuda.is_available())"

echo "== 2. smoke test =="
python src/smoke_test.py

echo "== 3. MNIST files load and have the right layout =="
python - <<'EOF'
import os, sys
sys.path.insert(0, "src")
from train import build_parser, get_data
args = build_parser().parse_args(["--dataset", "mnist", "--data_root", os.environ["VSC_DATA"] + "/mnist"])
train, val, test, ch = get_data(args)
x, y = train[0]
print("sizes:", len(train), len(val), len(test), "| channels:", ch, "| sample:", tuple(x.shape), "label", y)
EOF

echo "== 4. train.py end to end on random data (2 epochs, CPU) =="
python src/train.py --dataset random --epochs 2 --batch_size 64 --num_workers 0 \
    --device cpu --latent_dim 16 --output_dir "$VSC_DATA/runs/cpu_test"
ls -l "$VSC_DATA/runs/cpu_test"

echo "== done =="
