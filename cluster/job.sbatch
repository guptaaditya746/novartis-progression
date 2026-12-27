#!/usr/bin/env bash
# One run = one job. Follows the Slurm execution policy: node-local files, bounded time, full cleanup.
#
#   sbatch --job-name=nv-smoke cluster/job.sbatch -m pytest -q -W ignore
#   sbatch --job-name=nv-confirm-features cluster/job.sbatch scripts/confirm_features.py
#   sbatch --job-name=nv-pretrained --gres=gpu:2g.10gb:1 cluster/job.sbatch scripts/cache_predictions.py pretrained
#
# Only TabPFN and SurvivalPFN use a GPU. Everything else must run without --gres.
#SBATCH --job-name=nv-run
#SBATCH --cpus-per-task=16
#SBATCH --mem=16g
#SBATCH --time=01:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=slurm-%x-%j.log
set -euo pipefail
umask 077

repo=${SLURM_SUBMIT_DIR:?submit from the repo folder}
local_root=${NOVARTIS_LOCAL:-/var/tmp/$USER-novartis}
run="$local_root/run-$SLURM_JOB_ID"
child=""

log_status() {
  printf '{"job":"%s","name":"%s","node":"%s","cpus":%s,"gpu":"%s","time":"%s","status":"%s"}\n' "$SLURM_JOB_ID" \
    "$SLURM_JOB_NAME" "$(hostname)" "$SLURM_CPUS_PER_TASK" "${SLURM_JOB_GPUS:-none}" "$(date -Is)" "$1" >> "$repo/cluster/jobs.jsonl"
}

save_results() {  # copy each new or changed result back, via a temporary name so no half-written file is left
  local file target
  for folder in reports data/cache; do
    [ -d "$run/$folder" ] || continue
    while IFS= read -r -d '' file; do
      target="$repo/${file#"$run"/}"
      cmp -s "$file" "$target" && continue
      mkdir -p "$(dirname "$target")"
      cp "$file" "$target.tmp" && cmp -s "$file" "$target.tmp" && mv "$target.tmp" "$target" && echo "saved ${file#"$run"/}"
    done < <(find "$run/$folder" -type f -print0)
  done
}

finish() {
  local code=$?
  trap - EXIT INT TERM
  if [ -n "$child" ] && kill -0 "$child" 2>/dev/null; then
    kill -TERM "$child"  # timeout passes this on to its whole process group
    wait "$child" || true
  fi
  if save_results; then rm -rf "$run"; else echo "copy failed, results kept on $(hostname):$run"; fi
  log_status "exit $code"
  exit "$code"
}
trap finish EXIT
trap 'exit 143' INT TERM

mkdir -p "$local_root" && chmod 700 "$local_root"
mkdir "$run"
log_status started

# Stage code, data and weights once per job. Python never imports from Ceph.
for item in pyproject.toml README.md src scripts tests examples kaggle reports data resources/models; do
  [ -e "$repo/$item" ] && mkdir -p "$run/$(dirname "$item")" && cp -r "$repo/$item" "$run/$(dirname "$item")/"
done
cd "$run"

# One environment per node, rebuilt only when the dependencies change.
venv="$local_root/venv-$(sha256sum pyproject.toml | cut -c1-12)"
export UV_CACHE_DIR="$local_root/uv-cache" UV_PYTHON_INSTALL_DIR="$local_root/python" PATH="$local_root/bin:/usr/local/bin:/usr/bin:/bin"
# Tools must not fall back to ~/.cache: the home folder is on Ceph, and a busy Ceph can hang the whole node.
export XDG_CACHE_HOME="$run/.cache" HF_HOME="$run/.cache/huggingface" TORCH_HOME="$run/.cache/torch" MPLCONFIGDIR="$run/.cache/matplotlib"
export TMPDIR="$run/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
(
  flock -w 1200 9
  if [ ! -f "$venv/ready" ]; then
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$local_root/bin" UV_NO_MODIFY_PATH=1 sh
    timeout 300 uv venv --clear --python 3.12 "$venv"
    timeout 1200 uv pip install -q --python "$venv/bin/python" ".[dev,serve,experiments,pretrained,explain]"
    touch "$venv/ready"
  fi
) 9> "$local_root/env.lock"

export PYTHONPATH="$run/src:$run/scripts" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false MLFLOW_DISABLE_TELEMETRY=true
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export NOVARTIS_WORKERS=${NOVARTIS_WORKERS:-$((SLURM_CPUS_PER_TASK / 2))}

timeout -k 30 "${NOVARTIS_TIMEOUT:-50m}" "$venv/bin/python" "$@" &
child=$!
wait "$child"
