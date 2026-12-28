#!/usr/bin/env bash
# VOX Air installer for Linux, run by start.sh the first time and after an update. Everything stays inside the VOX Air folder.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
fail() { printf '\n%s\n' "$1" >&2; exit 1; }

[ "$(uname -m)" = x86_64 ] || fail "x86_64のLinuxが必要です。"
command -v nvidia-smi >/dev/null && gpu=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -1) && [ -n "$gpu" ] ||
  fail "NVIDIAのGPUかドライバーが見つかりません。先にNVIDIAのドライバーを入れてください。"
echo "GPU: ${gpu%%,*}"
[ "$(df -Pk . | awk 'NR==2 {print $4}')" -gt 18000000 ] || echo "注意：空き容量が18GBより少ないようです。途中で止まるかもしれません。"

export UV_CACHE_DIR="$PWD/.tools/cache" UV_PYTHON_INSTALL_DIR="$PWD/.tools/python"
uv="$PWD/.tools/uv"
if [ ! -x "$uv" ]; then
  echo "道具（uv）を用意しています…"
  mkdir -p .tools
  curl -LsSf https://astral.sh/uv/0.14.0/install.sh | env UV_UNMANAGED_INSTALL="$PWD/.tools" sh >/dev/null
fi
[ -x .venv/bin/python ] || "$uv" venv -q --python 3.11 .venv

# GTX 10 series and older need the CUDA 12.6 build of PyTorch.
cuda=cu128; [ "$(echo "${gpu##*,}" | tr -d ' ' | cut -d. -f1)" -ge 7 ] || cuda=cu126
echo "PyTorchを入れています（約3GB。数分かかります）…"
"$uv" pip install -q --python .venv/bin/python torch==2.8.0 torchaudio==2.8.0 --index-url "https://download.pytorch.org/whl/$cuda"
echo "そのほかの部品を入れています…"
"$uv" pip install -q --python .venv/bin/python -r setup/requirements.txt
"$uv" pip install -q --python .venv/bin/python --no-deps voxcpm==2.0.3
.venv/bin/python -c "import torch; assert torch.cuda.is_available()" || fail "PyTorchからGPUを使えませんでした。NVIDIAのドライバーを新しくしてから、もう一度実行してください。"
rm -rf .tools/cache
cp setup/requirements.txt .venv/ready  # start.sh compares the two
printf '\n準備ができました。\n'
