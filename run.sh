#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export NAV2_DATA="${NAV2_DATA:-$PWD/data}" NAV2_WORK="${NAV2_WORK:-$PWD/work}" NAV2_MODEL="${NAV2_MODEL:-$PWD/model}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_DEVICE_MAX_CONNECTIONS=1 MAX_PIXELS=1003520 IMAGE_MIN_TOKEN_NUM=4 MIN_PIXELS=4096
export NVTE_TORCH_COMPILE=0 PYTORCH_ALLOC_CONF=expandable_segments:True NAV2_VERIFY_UPDATE=1
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN PYTORCH_CUDA_ALLOC_CONF
if [[ -d "$PWD/third_party/SimpleVLN" ]]; then
    export SIMPLEVLN_ROOT="${SIMPLEVLN_ROOT:-$PWD/third_party/SimpleVLN}"
fi
export PYTHONPATH="$PWD:$PWD/third_party/ms-swift:${PYTHONPATH:-}"
export NAV2_SMOKE="${NAV2_SMOKE:-0}" NAV2_EVAL="${NAV2_EVAL:-0}"
case "$NAV2_SMOKE:$NAV2_EVAL" in 0:0|0:1|1:0|1:1) ;; *) exit 2;; esac
if [[ -n "${NAV2_TEST_MICRO:-}" ]]; then
    echo 'Training and smoke use the same fixed batch. Unset NAV2_TEST_MICRO.' >&2
    exit 2
fi
nproc="${NAV2_NPROC:-4}"
micro="${NAV2_MICRO:-2}"
physical=128
recompute_layers="${NAV2_RECOMPUTE_LAYERS:-12}"
if [[ ! "$nproc" =~ ^[1-9][0-9]{0,2}$ || ! "$micro" =~ ^[1-9][0-9]{0,2}$ ||
      "$recompute_layers" != 12 ]] || (( physical % (micro * nproc) != 0 )); then
    echo 'GPU count × microbatch must divide 128. Recompute stays at 12.' >&2
    exit 2
fi
check_gpus() {
    : "${CUDA_VISIBLE_DEVICES:?Select the GPUs allocated to this job}"
    python -B -c '
import sys, torch
n = int(sys.argv[1])
if torch.cuda.device_count() != n:
    raise SystemExit("Visible CUDA device count disagrees with the plan")
for i in range(n):
    with torch.cuda.device(i):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise SystemExit(f"GPU {i} lacks native BF16")
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
' "$nproc"
}
mode=full
if [[ "$NAV2_SMOKE" == 1 ]]; then mode=smoke; fi
name=tree4-b128
save="${NAV2_SAVE_STEPS:-200}"
[[ "$save" =~ ^[1-9][0-9]*$ ]] || { echo 'NAV2_SAVE_STEPS must be a positive integer.' >&2; exit 2; }
root="$NAV2_WORK/$mode"
export NAV2_RUN="${NAV2_RUN:-$root/$name}"
if [[ "$mode" == full && "$(realpath -m "$NAV2_RUN")" == "$(realpath -m "$root/run")" ]]; then
    echo 'B128 requires a separate output directory.' >&2
    exit 2
fi
dataset="$root/dataset.jsonl"
if [[ -n "${NAV2_TUNING:-}" ]]; then
    dataset="$NAV2_RUN/dataset.jsonl"
fi
command="${1:-help}"
shift || true
case "$command" in
    inspect) export NAV2_RESUME=0; exec python preflight.py --check ;;
    test) exec python -m unittest discover -s tests -v ;;
    index) exec python -u index_data.py ;;
    check) exec python -u check_inputs.py ;;
    cache)
        mkdir -p "$root"
        exec 9>"$root/cache.lock"
        flock -n 9
        check_gpus
        python -u -m torch.distributed.run --standalone --nproc_per_node="$nproc" cache_features.py \
            --images "${NAV2_CACHE_IMAGES:-24}" --workers "${NAV2_CACHE_WORKERS:-2}" \
            --prefetch "${NAV2_CACHE_PREFETCH:-2}"
        exec python cache_features.py --verify ;;
    verify) exec python cache_features.py --verify --deep ;;
    evaluate) exec python evaluate.py "$@" ;;
    train|resume)
        if [[ -z "${NAV2_TUNING:-}" ]]; then
            echo 'This package trains through bash tune.sh train or bash tune.sh resume.' >&2
            exit 2
        fi
        mkdir -p "$root"
        exec 8>"$root/train.lock"
        flock -n 8
        export NAV2_RESUME=0
        if [[ "$command" == resume ]]; then export NAV2_RESUME=1; fi ;;
    *) echo 'Use bash run.sh test|index|check|cache|verify|train|resume|evaluate' >&2; exit 2 ;;
esac
[[ $# == 0 ]] || { echo 'Unexpected training arguments' >&2; exit 2; }
check_gpus
NAV2_BASE_HASH=$(python preflight.py)
export NAV2_BASE_HASH
echo "Tree4 $mode $command, physical=$micro x $nproc x $((physical / (micro * nproc))) = $physical, logical=128, last_valid=24, recompute=$recompute_layers, 22597 schedule, online eval=$NAV2_EVAL, GPUs=$CUDA_VISIBLE_DEVICES"
exec python -Bu -m torch.distributed.run --standalone --nproc_per_node="$nproc" train.py \
    --model "$NAV2_MODEL" --model_type qwen3_5 --template qwen3_5 --enable_thinking false \
    --dataset "$dataset" --dataset_shuffle false --train_dataloader_shuffle false --strict true \
    --tensor_model_parallel_size 1 --sequence_parallel false --padding_free true --packing false \
    --micro_batch_size "$micro" --global_batch_size "$physical" --train_iters 22597 \
    --freeze_llm false --freeze_vit true --freeze_aligner true \
    --recompute_granularity full --recompute_method block --recompute_num_layers "$recompute_layers" \
    --finetune true --mtp_num_layers 0 --attention_backend auto \
    --cross_entropy_loss_fusion false --calculate_per_token_loss false \
    --lr 6e-5 --lr_warmup_iters 75 --lr_decay_style cosine --min_lr 0 \
    --adam_beta1 0.9 --adam_beta2 0.999 --weight_decay 0.01 --clip_grad 1 \
    --use_distributed_optimizer false --overlap_param_gather false \
    --save_safetensors true --no_save_optim true --no_save_rng true \
    --save_steps "$save" --max_length 40960 --dataloader_num_workers 2 --dataset_num_proc 1 \
    --logging_steps 1 --eval_iters 0 --output_dir "$NAV2_RUN/swift"
