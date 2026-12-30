#!/bin/bash
# One model:   sbatch --export=MODEL=qwen2.5-7b carc_job.sh
# Several models in one job (run one after another): sbatch --export=MODEL="qwen2.5-0.5b qwen2.5-1.5b" carc_job.sh
# For 32B use --gres=gpu:a100:1 with an 80 GB card; for 72B request two 80 GB GPUs (--gres=gpu:a100:2).
#SBATCH --job-name=drift-eval
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
module purge
module load conda
eval "$(conda shell.bash hook)"; conda activate drift          # env with: torch transformers accelerate pandas statsmodels scikit-learn pyyaml tqdm tabulate matplotlib
export PYTHONNOUSERSITE=1
PY=$HOME/.conda/envs/drift/bin/python   # the drift env's own Python, by full path (plain "python" can resolve elsewhere on compute nodes)
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8      # ignore ~/.local packages so other projects never mix in
export HF_HOME=/scratch1/$USER/hf_cache   # keep model weights off the home quota
mkdir -p logs
cd "$SLURM_SUBMIT_DIR"
$PY run_eval.py --config config.yaml --models $MODEL   # MODEL may list several, space-separated
$PY run_memorization.py --config config.yaml --models $MODEL   # MODEL may list several, space-separated
