#!/usr/bin/env bash
# Usage, from the repo folder: sbatch cluster/job.sbatch scripts/confirm_features.py
# TODO: check partition, time and GPU limits against the cluster rules before the first use.
#SBATCH --job-name=novartis
#SBATCH --cpus-per-task=32
#SBATCH --mem=64g
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.log
# Only TabPFN and SurvivalPFN use a GPU. For those, add: --gres=gpu:3g.20gb:1
set -euo pipefail
umask 077
export OMP_NUM_THREADS=2 NOVARTIS_WORKERS=$((SLURM_CPUS_PER_TASK / 2))
.venv/bin/python -W ignore "$@"
