#!/usr/bin/env bash
# One node, explicit CUDA selection, fixed global batch. No automatic OOM fallback.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
cmd="${1:-plan}"
shift || true
case "$cmd" in
    switch) [[ $# == 1 && "$1" == /* && -f "$1/resume.pt" && -f "$1/config.json" ]] ||
        { echo 'Use bash tune.sh switch /absolute/path/to/stopped-run' >&2; exit 2; } ;;
    evaluate) : "${CUDA_VISIBLE_DEVICES:?Select GPUs for evaluation}" ;;
    start|train|resume|probe|probe-resume|plan|test|check)
        [[ $# == 0 ]] || { echo 'Unexpected arguments' >&2; exit 2; } ;;
    *) echo 'Use bash tune.sh plan|test|check|probe|probe-resume|start|train|resume|switch|evaluate' >&2; exit 2 ;;
esac
for v in NAV2_RUN NAV2_STOP_AT NAV2_SMOKE_STEPS NAV2_TEST_MICRO NAV2_SWITCH_FROM; do
    if [[ -n "${!v:-}" ]]; then echo "Unset $v before using tune.sh" >&2; exit 2; fi
    unset "$v"
done
if [[ "${NAV2_RECOMPUTE_LAYERS:-12}:${NAV2_SMOKE:-0}:${NAV2_SAVE_STEPS:-200}" != "12:0:200" ]]; then
    echo 'Use recompute 12, the full cache and checkpoint interval 200.' >&2
    exit 2
fi
export NAV2_RECOMPUTE_LAYERS=12 NAV2_SMOKE=0 NAV2_SAVE_STEPS=200 NAV2_TUNING=full
if [[ -n "${NAV2_PEER_ROOT:-}" ]]; then
    peer="$(cd "$NAV2_PEER_ROOT" && pwd -P)"
    export PYTHONPATH="$peer/third_party/ms-swift:${PYTHONPATH:-}"
    export SIMPLEVLN_ROOT="${SIMPLEVLN_ROOT:-$peer/third_party/SimpleVLN}"
    export NAV2_WORK="${NAV2_WORK:-$peer/work}" NAV2_MODEL="${NAV2_MODEL:-$peer/model}" NAV2_DATA="${NAV2_DATA:-$peer/data}"
fi
if [[ "$cmd" == test ]]; then
    # CPU fixtures include simulated single-/multi-GPU launches and checkpoint changes.
    unset NAV2_NPROC NAV2_MICRO NAV2_TAG
    export CUDA_VISIBLE_DEVICES=""
    exec bash run.sh test
fi
if [[ "$cmd" != evaluate ]]; then
    if [[ "$cmd" != plan && "$cmd" != check ]]; then
        : "${CUDA_VISIBLE_DEVICES:?Select the GPUs allocated to this job}"
    fi
    layout="$(python3 -B batch_plan.py)"
    read -r NAV2_NPROC NAV2_MICRO accum <<< "$layout"
    export NAV2_NPROC NAV2_MICRO
    if [[ "$cmd" == plan ]]; then exec python3 -B tuning.py; fi
    echo "Global batch: $NAV2_MICRO x $NAV2_NPROC x $accum = 128"
else
    unset NAV2_NPROC NAV2_MICRO
fi
: "${NAV2_WORK:?Set NAV2_WORK to the original work directory, above full/}"
: "${NAV2_MODEL:?Set NAV2_MODEL to the original base model}"
: "${NAV2_DATA:?Set NAV2_DATA to the original Tree4 r2 data}"
for v in NAV2_WORK NAV2_MODEL NAV2_DATA; do
    [[ "${!v}" == /* && -d "${!v}" ]] || { echo "Expected existing absolute path for $v" >&2; exit 2; }
done
if [[ "$cmd" == start ]]; then
    bash tune.sh test
    bash tune.sh check
    bash tune.sh probe
    bash tune.sh probe-resume
    exec bash tune.sh train
fi
if [[ "$cmd" == evaluate ]]; then exec bash run.sh evaluate "$@"; fi
name="$(python3 -B -c 'from tuning import run_name; print(run_name())')"
case "$cmd" in
    check) cmd=inspect; export CUDA_VISIBLE_DEVICES="" ;;
    probe|probe-resume)
        name="$name-probe"
        export NAV2_TUNING=probe NAV2_EVAL=0
        if [[ "$cmd" == probe ]]; then cmd=train; else cmd=resume; fi ;;
    switch)
        export NAV2_SWITCH_FROM="$1"
        shift
        cmd=train ;;
esac
export NAV2_RUN="$NAV2_WORK/full/$name"
echo "Tree4 tuning $NAV2_TUNING, output $NAV2_RUN"
if [[ "$NAV2_TUNING:$cmd" == probe:resume ]]; then
    bash run.sh resume
    CUDA_VISIBLE_DEVICES="" exec python check_probe.py
fi
exec bash run.sh "$cmd" "$@"
