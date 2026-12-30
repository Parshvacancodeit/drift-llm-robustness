#!/bin/bash
# Prior-method baseline (Circa paper's approach): fine-tune RoBERTa-large-MNLI on clean Circa, score our ladder.
# Before submitting, on a LOGIN node (needs internet), from /scratch1/$USER/drift:
#   python prepare_data.py <final_dataset.csv>     # our 360 items -> data/
#   python ft_prepare.py                           # Circa/LUDWIG training data, our items removed -> ft_data/
#   python -c "from huggingface_hub import snapshot_download as d; d('FacebookAI/roberta-large-mnli')"
# Then:  sbatch roberta_job.sh
#SBATCH --job-name=drift-roberta
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1          # A40 or newer: our PyTorch build (CUDA 13) does not run on older V100/P100 cards
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
module purge
module load conda
eval "$(conda shell.bash hook)"; conda activate drift
export PYTHONNOUSERSITE=1
PY=$HOME/.conda/envs/drift/bin/python   # the drift env's own Python, by full path (plain "python" can resolve elsewhere on compute nodes)
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export HF_HOME=/scratch1/$USER/hf_cache
export HF_HUB_OFFLINE=1        # everything is downloaded beforehand; compute nodes never reach the internet
mkdir -p logs
cd "$SLURM_SUBMIT_DIR"
$PY roberta_baseline.py
