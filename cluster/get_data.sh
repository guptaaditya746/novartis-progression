#!/usr/bin/env bash
# Download competition data and model weights into the repo folder. Small, so the login node is fine.
# Usage, from the repo folder on the cluster: bash cluster/get_data.sh
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
chmod 700 .  # the home folder is readable by others, and competition data must not be
tools=$(mktemp -d "/var/tmp/$USER-novartis-tools.XXXXXX")
trap 'rm -rf "$tools"' EXIT
python3 -m venv "$tools/venv"
"$tools/venv/bin/pip" install -q kaggle
kaggle="$tools/venv/bin/kaggle"

if [ ! -f data/raw/train.csv ]; then
  timeout 300 "$kaggle" competitions download -c novartis-breastcancer -p data/raw
  python3 -m zipfile -e data/raw/novartis-breastcancer.zip data/raw/
fi
[ -f resources/models/tabpfn_v2/tabpfn-v2-regressor.ckpt ] || timeout 600 "$kaggle" models variations versions download \
  prior-labsai/tabpfn-v2-models/other/default/1 -p resources/models/tabpfn_v2 --untar
[ -f resources/models/survivalpfn/survivalpfn_v0.1.pt ] || timeout 600 "$kaggle" datasets download \
  leoprovorov/survivalpfn-v01-offline -p resources/models/survivalpfn --unzip
du -sh data resources
