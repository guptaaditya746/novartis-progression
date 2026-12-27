#!/usr/bin/env bash
# One run = one job. Follows the Slurm execution policy: node-local files, bounded time, full cleanup.
#
#   sbatch --job-name=nv-smoke cluster/job.sbatch -m pytest -q -W ignore
#   sbatch --job-name=nv-features cluster/job.sbatch scripts/run_features.py
#   sbatch --job-name=nv-pretrained --gres=gpu:2g.10gb:1 cluster/job.sbatch scripts/cache_predictions.py pretrained
#
# Only TabPFN and SurvivalPFN use a GPU. Everything else must run without --gres.
#SBATCH --job-name=nv-run
#SBATCH --cpus-per-task=16
#SBATCH --mem=16g
#SBATCH --time=01:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --no-requeue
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

save_results() {  # copy back only what this run wrote, via a temporary name, and report any failure
  local file target bad=0
  [ -f "$run/.staged" ] || return 0  # stopped during setup: nothing was produced
  while IFS= read -r -d '' file; do
    target="$repo/${file#"$run"/}"
    if mkdir -p "$(dirname "$target")" && cp "$file" "$target.tmp.$SLURM_JOB_ID" && cmp -s "$file" "$target.tmp.$SLURM_JOB_ID" \
      && mv "$target.tmp.$SLURM_JOB_ID" "$target"; then
      echo "saved ${file#"$run"/}"
    else
      echo "COULD NOT SAVE ${file#"$run"/}"; bad=1
    fi
  done < <(find "$run/reports" "$run/data/cache" "$run/artifacts" "$run/mlflow.db" -type f -newer "$run/.staged" -print0 2>/dev/null)
  return $bad
}

finish() {
  local code=$?
  trap - EXIT
  trap '' INT TERM  # a second signal must not interrupt the cleanup
  if [ -n "$child" ] && kill -0 "$child" 2>/dev/null; then
    kill -TERM "$child"  # timeout passes this on to its whole process group, then kills it after 10 s
    wait "$child" || true
  fi
  if save_results; then
    rm -rf "$run"
  else
    echo "results kept on $(hostname):$run"; touch "$run/keep"
    [ "$code" -ne 0 ] || code=1
  fi
  log_status "exit $code"
  exit "$code"
}

prepare() {  # runs in its own process group, so it can be stopped at any point
  local item old live venv=$1
  # Remove folders of our jobs that were killed before they could clean up. Only if Slurm answers and lists this job.
  if live=$(squeue --me -h -o %A 2>/dev/null) && grep -qx "$SLURM_JOB_ID" <<< "$live"; then
    for old in "$local_root"/run-*; do
      [ -e "$old/keep" ] || grep -qx "${old##*/run-}" <<< "$live" || rm -rf "$old"
    done
  fi
  # Stage code, data and weights once per job. Python never imports from Ceph.
  for item in pyproject.toml README.md src scripts tests examples kaggle reports data resources/models mlflow.db; do
    if [ -e "$repo/$item" ]; then
      mkdir -p "$run/$(dirname "$item")"
      cp -r "$repo/$item" "$run/$(dirname "$item")/"
    else
      echo "note: $item is not in the repo folder"
    fi
  done
  # One environment per node, rebuilt only when the dependencies change. The lock is on local disk.
  exec 9> "$local_root/env.lock"
  flock -w 900 9
  if [ ! -f "$venv/ready" ]; then
    command -v uv >/dev/null || curl -LsSf --max-time 120 https://astral.sh/uv/install.sh \
      | env UV_INSTALL_DIR="$local_root/bin" UV_NO_MODIFY_PATH=1 sh
    uv venv --clear --python 3.12 "$venv"
    (cd "$run" && uv pip install -q --python "$venv/bin/python" ".[dev,serve,experiments,pretrained,explain]")
    touch "$venv/ready"
  fi
}

mkdir -p "$local_root" && chmod 700 "$local_root"
mkdir "$run"
trap finish EXIT
trap 'exit 143' INT TERM
log_status started

export repo run local_root SLURM_JOB_ID
export UV_CACHE_DIR="$local_root/uv-cache" UV_PYTHON_INSTALL_DIR="$local_root/python"
export PATH="$local_root/bin:${NOVARTIS_TEST_PATH:+$NOVARTIS_TEST_PATH:}/usr/local/bin:/usr/bin:/bin"
# Tools must not fall back to ~/.cache: the home folder is on Ceph, and a busy Ceph can hang the whole node.
export XDG_CACHE_HOME="$run/.cache" HF_HOME="$run/.cache/huggingface" TORCH_HOME="$run/.cache/torch" MPLCONFIGDIR="$run/.cache/matplotlib"
export TMPDIR="$run/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"

venv="$local_root/venv-$(sha256sum "$repo/pyproject.toml" | cut -c1-12)"
timeout -k 10 25m bash -euo pipefail -c "$(declare -f prepare); prepare \"\$1\"" prepare "$venv" &
child=$!
wait "$child"
child=""
touch "$run/.staged"
cd "$run"

export PYTHONPATH="$run/src:$run/scripts" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false MLFLOW_DISABLE_TELEMETRY=true
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [ -n "${SLURM_JOB_GPUS:-}" ]; then default_workers=1; else default_workers=$(((SLURM_CPUS_PER_TASK + 1) / 2)); fi
export NOVARTIS_WORKERS=${NOVARTIS_WORKERS:-$default_workers}  # one worker per GPU slice, or they compete for its memory

timeout -k 10 "${NOVARTIS_TIMEOUT:-50m}" "$venv/bin/python" "$@" &
child=$!
wait "$child"
