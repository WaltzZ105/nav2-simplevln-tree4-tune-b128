"""Rolling checkpoint for the replicated FP32 trainable parameters. No frozen weights."""

import os
import random

import numpy as np
import torch

from batch_plan import BATCH, N_STEPS, execution


def validate_execution_signature(signature):
    plan = execution(signature.get("dp"), signature.get("micro"))
    if any(signature.get(k) != v for k, v in plan.items()):
        raise ValueError("Checkpoint execution policy, batch or schedule differs")


def compatible(previous, current, switch=False):
    validate_execution_signature(previous)
    validate_execution_signature(current)
    if switch:
        if any(s.get("run_mode") != "full" or s.get("optimizer") != "replicated-adamw-v1"
               for s in (previous, current)):
            raise ValueError("Switching requires two B128 full runs with replicated AdamW")
        previous = {**previous, **{k: current[k] for k in ("dp", "micro", "accumulation")}}
    if previous != current:
        raise ValueError("Checkpoint data, backbone, tuning, execution or schedule differs")


def atomic_save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(value, tmp)
    os.replace(tmp, path)


def rng_state():
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        tracker=get_cuda_rng_tracker().get_states(),
    )


def restore_rng(value):
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    torch.cuda.set_rng_state(value["cuda"])
    get_cuda_rng_tracker().set_states(value["tracker"])


def save(trainer, path, rng):
    validate_execution_signature(trainer.signature)
    step = trainer.state.iteration
    physical = trainer.signature.get("physical_global_batch", BATCH)
    if trainer.state.consumed_train_samples != physical * step:
        raise ValueError("Optimizer and input cursors are out of sync")
    if len(rng) != trainer.signature.get("dp", len(rng)):
        raise ValueError("Missing per-rank RNG state")
    atomic_save(
        path,
        dict(
            step=step,
            logical_cursor=step * BATCH,
            physical_cursor=step * physical,
            signature=trainer.signature,
            rng=rng,
            task=trainer.task.state_dict(),
            optimizer=trainer.optimizer.state_dict(),
            scheduler=trainer.opt_param_scheduler.state_dict(),
        ),
    )


def restore(trainer, path, rank, *, switch=False):
    # Own local training artifact only. Optimizer and RNG contain non-tensor Python values.
    # Do not mmap: rank 0 replaces the rolling checkpoint after all peers have loaded.
    state = torch.load(path, map_location="cpu", weights_only=False)
    step = state["step"]
    compatible(state["signature"], trainer.signature, switch)
    if not 0 < step <= N_STEPS:
        raise ValueError("Checkpoint requires the same data, backbone, schedule and optimizer")
    physical = trainer.signature.get("physical_global_batch", BATCH)
    if (
        state.get("logical_cursor") != step * BATCH
        or state.get("physical_cursor") != step * physical
        or len(state["rng"]) != state["signature"]["dp"]
        or not 0 <= rank < trainer.signature["dp"]
    ):
        raise ValueError("Checkpoint cursor or per-rank RNG count differs")
    trainer.task.load_state_dict(state["task"], strict=True)
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.opt_param_scheduler.load_state_dict(state["scheduler"])
    trainer.state.iteration = step
    # The sampler cursor counts all scheduled positions, including the final padding.
    trainer.state.consumed_train_samples = step * physical
    trainer.args.consumed_train_samples = step * physical
    # An added rank keeps its freshly initialized runtime RNG, never another rank's state.
    return state["rng"][rank] if rank < len(state["rng"]) else None
