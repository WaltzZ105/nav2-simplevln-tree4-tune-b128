#!/usr/bin/env bash
# Evaluation-only entry point. Never launch a trainer or rewrite a source checkpoint.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd -P)"
unset NAV2_TUNING NAV2_NPROC NAV2_MICRO NAV2_RUN NAV2_SWITCH_FROM NAV2_SMOKE NAV2_STOP_AT
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT LOCAL_WORLD_SIZE GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE
unset PYTHONOPTIMIZE PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export MAX_PIXELS=1003520 IMAGE_MIN_TOKEN_NUM=4 MIN_PIXELS=4096 NVTE_TORCH_COMPILE=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
unset PYTORCH_CUDA_ALLOC_CONF
export PYTHONPATH="$here:${NAV2_PEER_ROOT:-$here}/third_party/ms-swift:${PYTHONPATH:-}"
if [[ -n "${NAV2_PANEL_DIR:-}" ]]; then
    export NAV2_EVAL_EPISODES="$NAV2_PANEL_DIR/val_unseen.json.gz" NAV2_EVAL_SCENES="$NAV2_PANEL_DIR"
fi
if [[ "$#" -gt 0 && "$1" != plan && "$1" != --help && "$1" != -h ]]; then
    : "${NAV2_MODEL:?Set the original local Qwen3.5-4B path}"
    : "${NAV2_SIM_PYTHON:?Set the separate Habitat interpreter}"
    : "${CUDA_VISIBLE_DEVICES:?Select 1-4 dedicated evaluation GPUs}"
fi
exec python -Bu "$here/best128.py" "$@"
