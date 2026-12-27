#!/usr/bin/env bash
# Download competition data and model weights into the repo folder. Small, so the login node is fine.
# Usage, from the repo folder on the cluster: bash cluster/get_data.sh
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
chmod 700 .  # the home folder is readable by others, and competition data must not be
tools=$(mktemp -d "/var/tmp/$USER-novartis-tools.XXXXXX")
trap 'rm -rf "$tools"' EXIT
timeout 120 python3 -m venv "$tools/venv"
timeout 300 "$tools/venv/bin/pip" install -q --no-cache-dir kaggle
kaggle="$tools/venv/bin/kaggle"

publish() {  # download and unpack on local disk, then move in under the final name, so a folder is complete or absent
  mkdir -p "$(dirname "$2")"
  rm -rf "$2.partial"
  cp -r "$1" "$2.partial"
  mv -T "$2.partial" "$2"
}

if [ ! -d data/raw ]; then
  timeout 300 "$kaggle" competitions download -c novartis-breastcancer -p "$tools/zip"
  python3 -I -m zipfile -e "$tools/zip/novartis-breastcancer.zip" "$tools/raw"
  test -f "$tools/raw/train.csv"
  publish "$tools/raw" data/raw
fi
if [ ! -d resources/models/tabpfn_v2 ]; then
  timeout 600 "$kaggle" models variations versions download prior-labsai/tabpfn-v2-models/other/default/1 -p "$tools/tabpfn" --untar
  test -f "$tools/tabpfn/tabpfn-v2-regressor.ckpt"
  publish "$tools/tabpfn" resources/models/tabpfn_v2
fi
if [ ! -d resources/models/survivalpfn ]; then
  timeout 600 "$kaggle" datasets download leoprovorov/survivalpfn-v01-offline -p "$tools/survivalpfn" --unzip
  test -f "$tools/survivalpfn/survivalpfn_v0.1.pt"
  publish "$tools/survivalpfn" resources/models/survivalpfn
fi
du -sh data resources
