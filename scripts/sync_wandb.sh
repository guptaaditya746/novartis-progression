#!/usr/bin/env bash
# Upload the offline W&B runs (settings and scores only) to your private project, then remove the uploaded copies.
# Usage: bash scripts/sync_wandb.sh. The key is read from a private file on local disk and is never printed or stored in the repo.
set -euo pipefail
cd "$(dirname "$0")/.."
local_root=${NOVARTIS_LOCAL:-/var/tmp/$USER-novartis}
key=${WANDB_KEY_FILE:-$local_root/wandb.key}
[ -s "$key" ] || { echo "put your W&B key in $key (chmod 600)"; exit 1; }
python=${NOVARTIS_PYTHON:-$(ls -t "$local_root"/venv-*/bin/python | head -1)}
WANDB_API_KEY=$(cat "$key"); export WANDB_API_KEY WANDB_ERROR_REPORTING=false
export WANDB_CACHE_DIR="$local_root/wandb" WANDB_CONFIG_DIR="$local_root/wandb" WANDB_DATA_DIR="$local_root/wandb"
shopt -s nullglob
for run in artifacts/wandb/offline-run-*; do
  timeout 120 "$python" -m wandb sync --project novartis-progression "$run" > /dev/null && rm -r "$run" && echo "uploaded ${run##*/}"
done
