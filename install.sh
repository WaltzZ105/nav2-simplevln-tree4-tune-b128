#!/usr/bin/env bash
# Install into a dedicated Python 3.12 venv created by the operator.
set -euo pipefail
cd "$(dirname "$0")"
: "${VIRTUAL_ENV:?Activate a clean Python 3.12 virtual environment first}"
python -c 'import sys; assert sys.version_info[:2] == (3, 12)'
command -v nvcc
command -v git
command -v flock
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
export MAX_JOBS="${MAX_JOBS:-4}"
checkout() {
    local path="$1" remote="$2" commit="$3"
    if [[ ! -d "$path" ]]; then
        git init -q "$path"
        git -C "$path" remote add origin "$remote"
        git -C "$path" fetch --depth=1 origin "$commit"
        git -C "$path" checkout --detach FETCH_HEAD
    fi
    [[ "$(git -C "$path" rev-parse HEAD)" == "$commit" ]] || {
        echo "Wrong upstream revision in $path" >&2; exit 1;
    }
}
mkdir -p third_party
checkout third_party/SimpleVLN https://github.com/simplevln/SimpleVLN.git 0216a1aa2d78e5f093595265d28bd90b29e0c87e
checkout third_party/ms-swift https://github.com/modelscope/ms-swift.git 5ef0daa3d34d2c6a3f2ac705f0a58a67e0f13da2
python -m pip install --upgrade pip wheel packaging ninja setuptools pybind11 cmake
python -m pip install --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.9.1 torchvision==0.24.1 torchcodec==0.8.0
python -m pip install -r requirements.txt -r third_party/ms-swift/requirements/framework.txt
python -m pip install transformer-engine-cu13==2.21.0 transformer-engine==2.21.0
python -m pip install --no-build-isolation transformer-engine-torch==2.21.0
python -m pip check
export PYTHONPATH="$PWD/third_party/ms-swift:${PYTHONPATH:-}"
python -c 'import torch, transformer_engine.pytorch, swift.megatron, fla, mcore_bridge; print(torch.__version__)'
bash run.sh test
