#!/usr/bin/env bash
# Run one step inside a job the user has explicitly offered. Otherwise use sbatch (see job.sbatch).
# Usage, on the login node: [GPU=1] bash cluster/in_job.sh <jobid> <name> <script> [args]
# One step at a time per job. It ends when this command is stopped, so keep steps short.
set -euo pipefail
cd "$(dirname "$0")/.."
job=$1 name=$2; shift 2
if [ "${GPU:-0}" = 1 ]; then cpus=8 workers=1; else cpus=${CPUS:-30} workers=$((${CPUS:-30} / 2)); export CUDA_VISIBLE_DEVICES=""; fi
exec srun --jobid="$job" --overlap --ntasks=1 --cpus-per-task="$cpus" --job-name="$name" \
  env SLURM_SUBMIT_DIR="$PWD" SLURM_JOB_NAME="$name" SLURM_CPUS_PER_TASK="$cpus" NOVARTIS_WORKERS="$workers" \
  ${CUDA_VISIBLE_DEVICES+CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"} bash cluster/job.sbatch "$@"
