#!/bin/bash
#SBATCH --job-name=benchmark_jointdiag-full
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
# The grid of configs/full.yml, one dataset per array task, merged afterwards.
# Usage, from the repository: mkdir -p logs; sbatch --array=0-53%27 slurm/margaret-split.sbatch
# BENCH_ENV: the environment (default .venv); BENCH_OUT: where the results go
# (default outputs/); BENCH_TASKS: the task list (default slurm/tasks-full.txt).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
dataset=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${BENCH_TASKS:-slurm/tasks-full.txt}")
out=${BENCH_OUT:-outputs}/full-$SLURM_ARRAY_JOB_ID
mkdir -p "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MOABB_DOWNLOAD_PROVIDER=${MOABB_DOWNLOAD_PROVIDER:-upstream}
echo "$dataset"
# -n 5100: replay every recorded iterate (up to 5000); -j 1: sequential;
# the progress lines, one per evaluation, are filtered out of the log
"${BENCH_ENV:-.venv}"/bin/benchopt run . -d "$dataset" \
  -r 1 -n 5100 --timeout 2h --no-plot -j 1 --no-cache \
  --output "$out/task-$(printf %02d "$SLURM_ARRAY_TASK_ID")" 2>&1 \
  | stdbuf -oL tr "\r" "\n" \
  | { grep --line-buffered -v -E "(%|initialization) \([0-9]+ / [0-9]+ reps\)" || true; }
