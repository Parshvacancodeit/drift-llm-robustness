#!/bin/bash
# CPU fallback for the SMALL models when GPUs are busy. Writes to results_cpu/ (separate from the GPU runs).
#   sbatch --export=ALL,MODEL=qwen2.5-0.5b cpu_job.sh
#   bigger models, main conditions only: sbatch --export=ALL,MODEL=qwen2.5-7b,CONDS="zero zero_t2 zero_t3 answer_only" cpu_job.sh
# Split one model into one job per condition (7x faster, safe: each condition has its own file):
#   for c in zero zero_t2 zero_t3 answer_only learn_1 learn_3 learn_5; do sbatch --export=ALL,MODEL=qwen2.5-3b,CONDS=$c,MEMO=$([ $c = zero ] && echo 1 || echo 0) cpu_job.sh; done
# Afterwards, copy the finished files into results/preds/ (same format) before running analyze.py.
#SBATCH --job-name=drift-cpu
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=main
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
module purge
module load conda
eval "$(conda shell.bash hook)"; conda activate drift
export PYTHONNOUSERSITE=1
PY=$HOME/.conda/envs/drift/bin/python
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HOME=/scratch1/$USER/hf_cache
export HF_HUB_OFFLINE=1
mkdir -p logs
cd "$SLURM_SUBMIT_DIR"
$PY run_eval.py --config config.yaml --models $MODEL --out results_cpu ${CONDS:+--conditions $CONDS}
if [ "${MEMO:-1}" = "1" ]; then $PY run_memorization.py --config config.yaml --models $MODEL --out results_cpu; fi   # MEMO=0 skips it (split runs)
