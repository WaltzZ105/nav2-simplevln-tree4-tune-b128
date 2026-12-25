"""Single source for the partner's fixed-batch Tree4 experiment."""
from batch_plan import BATCH, N_STEPS, WARMUP, EXECUTION
import json
import math
import os
import re
from pathlib import Path

PEER = json.loads((Path(__file__).resolve().parent / "config/peer_dp4.json").read_bytes())
MODE = os.environ.get("NAV2_TUNING", "")
if MODE not in ("", "probe", "full"):
    raise ValueError("Use bash tune.sh for the tuned run")

RANK, ALPHA = 32, 64
HEAD_LR, LORA_LR = 6e-5, 1e-4
RATIO = LORA_LR / HEAD_LR
ADAPTER_PARAMS = RANK * (24 * (2560 + 8192) + 8 * (2560 + 8192) + 8 * (2560 + 1024))
TOTAL_PARAMS = ADAPTER_PARAMS + 160833041 + 2560 ** 2
RUN_NAME = "tree4-b128-r32-a64-lr100-head60-v2"
RECIPE = dict(name=RUN_NAME, rank=RANK, alpha=ALPHA, targets="24gdn_qkv+8q+8v",
              lora_peak=LORA_LR, projection_and_head_peak=HEAD_LR, warmup=WARMUP,
              decay="cosine", min_lr=0, grad_clip=1, weight_decay=0.01, betas=[0.9, 0.999])


def expected_signature(mode):
    if mode not in ("probe", "full"):
        raise ValueError("Unknown tuning mode")
    return dict(PEER, **EXECUTION, tuning=RECIPE, run_mode=mode)


def run_name():
    tag = os.environ.get("NAV2_TAG", "")
    if tag and not re.fullmatch(r"[A-Za-z0-9_]{1,48}", tag):
        raise ValueError("NAV2_TAG may contain up to 48 letters, digits or underscores")
    suffix = f"-{tag}" if tag else ""
    return f"{RUN_NAME}-dp{EXECUTION['dp']}-m{EXECUTION['micro']}{suffix}"


def check_run(key, work, run, mode, resume, inspect_only=False):
    expected = expected_signature(mode)
    if any(key.get(k) != expected[k] for k in ("schema", "index", "model")):
        raise ValueError("Use the original partner's Tree4 r2 full index, cache and Qwen3.5-4B")
    canonical = work / (run_name() + ("-probe" if mode == "probe" else ""))
    if run.resolve() != canonical or canonical.is_symlink():
        raise ValueError("Tuned training requires an independent, non-symlink output directory")
    if inspect_only:
        return
    if resume:
        if (not (run / "resume.pt").is_file()
                or json.loads((run / "config.json").read_bytes()) != expected):
            raise ValueError("Checkpoint data, optimizer, topology or tuning signature differs")
    elif run.exists() and any(run.iterdir()):
        raise ValueError("Refusing to overwrite a previous experiment. Use resume for this run.")


def checkpoint_lora(ck):
    pair = (ck["lora_rank"], ck["lora_alpha"])
    recipe = ck["signature"].get("tuning")
    if (recipe is None and pair == (8, 16)) or (recipe == RECIPE and pair == (RANK, ALPHA)):
        return pair
    raise ValueError("LoRA dimensions and experiment signature disagree")


def optimizer_overrides(config):
    # Keep MCore's default weight-decay exclusions. In 0.18 max_lr controls
    # scheduling and lr_mult distinguishes groups during optimizer restore.
    from megatron.core.optimizer import ParamKey, get_standard_config_overrides
    overrides = get_standard_config_overrides(config)
    overrides[ParamKey(name="*nav2.adapters.*.lora_[AB]")] = dict(
        max_lr=LORA_LR, min_lr=0.0, lr_mult=RATIO)
    return overrides


def group_rates(task, optimizer, scheduler, completed):
    """Verify actual FP32 parameter ownership, resume keys and current learning rates."""
    lora = {id(p) for p in task.adapters.parameters()}
    nav = {id(p) for module in (task.input_projection, task.head) for p in module.parameters()}
    if len(lora) != 80 or not nav or lora & nav:
        raise ValueError("Expected 40 independent pairs of LoRA matrices")
    if (scheduler.num_steps != completed * BATCH or scheduler.lr_warmup_steps != WARMUP * BATCH
            or scheduler.lr_decay_steps != N_STEPS * BATCH or scheduler.lr_decay_style != "cosine"
            or scheduler.init_lr != 0.0):
        raise ValueError("Scheduler and sample cursor disagree")
    factor = (completed / WARMUP if completed <= WARMUP else
              (1 + math.cos(math.pi * ((completed - WARMUP) / (N_STEPS - WARMUP)))) / 2)
    seen, keys, rates = set(), set(), {}
    for group in optimizer.param_groups:
        ids = [id(p) for p in group["params"]]
        if not ids:
            continue
        key = tuple(group[k] for k in ("wd_mult", "lr_mult", "is_expert_parallel", "is_decoupled_lr"))
        if key in keys or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Ambiguous optimizer group or duplicate parameter")
        keys.add(key)
        seen.update(ids)
        if set(ids) <= lora:
            name, peak, mult = "lora_lr", LORA_LR, RATIO
        elif set(ids) <= nav:
            name, peak, mult = "head_lr", HEAD_LR, 1.0
        else:
            raise ValueError("Mixed parameter group or unexpected trainable base weights")
        lr = float(group["lr"])
        if (group["max_lr"] != peak or group["min_lr"] != 0 or group["lr_mult"] != mult
                or not math.isclose(lr, peak * factor, rel_tol=1e-6, abs_tol=1e-14)):
            raise ValueError(f"Wrong {name} at update cursor {completed}: {lr}, expected {peak * factor}")
        rates[name] = lr
    if seen != nav | lora:
        raise ValueError("Missing trainable tensors in optimizer")
    return rates


if __name__ == "__main__":
    print(json.dumps(expected_signature(MODE or "full"), indent=2, sort_keys=True))
