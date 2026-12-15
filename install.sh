#!/usr/bin/env bash
set -euo pipefail

bundle_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$bundle_root"
bootstrap_python="${PYTHON_BOOTSTRAP:-python3.10}"
if ! command -v "$bootstrap_python" >/dev/null 2>&1; then
  printf 'Python 3.10.16 is required. Set PYTHON_BOOTSTRAP to its interpreter path.\n' >&2
  exit 1
fi
"$bootstrap_python" -c 'import sys; assert sys.version_info[:3] == (3, 10, 16), "Python 3.10.16 is required"'

export TMPDIR="$bundle_root/.work/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export PIP_CACHE_DIR="$bundle_root/.work/cache/pip"
export XDG_CACHE_HOME="$bundle_root/.work/cache"
export TORCH_EXTENSIONS_DIR="$bundle_root/.work/torch-extensions"
export MAX_JOBS="${MAX_JOBS:-2}"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

if [[ ! -x "$bundle_root/.venv/bin/python" ]]; then
  "$bootstrap_python" -m venv "$bundle_root/.venv"
fi
runtime_python="$bundle_root/.venv/bin/python"
"$runtime_python" -c 'import sys; assert sys.version_info[:3] == (3, 10, 16), "Existing .venv must use Python 3.10.16"'

printf '[1/3] Installing pinned build tools\n'
"$runtime_python" -m pip install pip==24.0 setuptools==75.8.0 wheel==0.45.1 Cython==0.29.37 numpy==1.26.4
printf '[2/3] Installing PyTorch CUDA 12.1 wheels\n'
"$runtime_python" -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121 \
  --index-url https://download.pytorch.org/whl/cu121
printf '[3/3] Installing shared requirements and bundled Fairseq\n'
"$runtime_python" -m pip install --no-build-isolation -r "$bundle_root/requirements.txt"
"$runtime_python" -m pip check
printf 'Installed environment: %s\n' "$bundle_root/.venv"
