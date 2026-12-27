#!/usr/bin/env bash
# One-time setup on the Slurm cluster. Run inside a compute session, from the repo folder: bash cluster/setup.sh
set -euo pipefail
umask 077  # new files are private to you
cd "$(dirname "$0")/.."
chmod 700 .  # the home folder is readable by others, and competition data must not be

export UV_CACHE_DIR="$PWD/.tools/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/.tools/python"
export PATH="$PWD/.tools:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PWD/.tools" UV_NO_MODIFY_PATH=1 sh

[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,serve,experiments,pretrained,explain]" kaggle

if [ ! -f data/raw/train.csv ]; then
  if [ ! -f ~/.kaggle/access_token ]; then
    echo "No Kaggle token. Create ~/.kaggle/access_token (chmod 600), then run this script again."
    exit 1
  fi
  .venv/bin/kaggle competitions download -c novartis-breastcancer -p data/raw
  .venv/bin/python -m zipfile -e data/raw/novartis-breastcancer.zip data/raw/
fi
[ -f resources/models/tabpfn_v2/tabpfn-v2-regressor.ckpt ] || .venv/bin/kaggle models variations versions download \
  prior-labsai/tabpfn-v2-models/other/default/1 -p resources/models/tabpfn_v2 --untar
[ -f resources/models/survivalpfn/survivalpfn_v0.1.pt ] || .venv/bin/kaggle datasets download \
  leoprovorov/survivalpfn-v01-offline -p resources/models/survivalpfn --unzip

.venv/bin/pytest -q -W ignore
.venv/bin/python -c "import torch; print('GPU:', torch.cuda.get_device_name() if torch.cuda.is_available() else 'none visible')"
