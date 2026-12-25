"""SimpleVLN Stage 1 input convention and Megatron SFT with the Tree4 navigation loss."""

import json
import tuning
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from settings import OUTPUT, SMOKE, N_STEPS, ORDER, TREE, atomic_json
from visual_tokens import CachedRows, install_reader
from feature_store import Store, identity
from training.resume import restore, restore_rng
from training.progress_events import emit_event, emit_stdout
from batch_plan import DP, LAST_REAL, PLAN_SHA

if SMOKE or not tuning.MODE or os.environ.get("NAV2_STOP_AT"):
    raise ValueError("Use tune.sh and the original full cache for both probe and full runs")

rank = int(os.environ["LOCAL_RANK"])
world_size = int(os.environ["WORLD_SIZE"])
if world_size != DP or int(os.environ["RANK"]) != rank:
    raise ValueError("Single node only. World size must match the requested GPU count")
torch.cuda.set_device(rank)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
os.environ.update(TREE4_ROOT=str(TREE), TREE4_ORDER=str(ORDER))

from swift.megatron.pipelines.train.sft import MegatronSft
from swift.megatron.trainers import base as trainer_base
from training.megatron.nav2_megatron_trainer import (
    Nav2MegatronTrainer, execution_policy, LOGICAL_BATCH, PHYSICAL_BATCH,
)
from training.tree4_labels import ORDER_SHA, ROWS


class Experiment(MegatronSft):
    def run(self):
        args = self.args
        key = identity(os.environ["NAV2_BASE_HASH"])
        dataset = CachedRows(self.template, Store())
        args.init_iters(dataset, None)
        if args.use_distributed_optimizer or args.overlap_param_gather:
            raise ValueError("A replicated optimizer is required for portable resume")
        # The synthetic JIT allocation uses the maximum length for every row.
        # Limit only that random warmup tensor, never a real sequence.
        warm = trainer_base.warmup_jit_function

        def warmup(config, args):
            return warm(
                config,
                SimpleNamespace(
                    seq_length=min(4096, args.seq_length),
                    micro_batch_size=args.micro_batch_size,
                    bf16=args.bf16,
                    fp16=args.fp16,
                ),
            )

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with patch.object(trainer_base, "warmup_jit_function", warmup):
            trainer = Nav2MegatronTrainer(args, self.template)
        trainer.signature = dict(
            **key,
            micro=args.micro_batch_size,
            dp=world_size,
            execution_policy=execution_policy(world_size),
            logical_global_batch=LOGICAL_BATCH,
            physical_global_batch=PHYSICAL_BATCH,
            extra_filler_per_step=PHYSICAL_BATCH - LOGICAL_BATCH,
            accumulation=args.num_microbatches,
            source8_sha256=ORDER_SHA,
            schedule_i64le_sha256=PLAN_SHA,
            last_step_valid=LAST_REAL,
            steps=N_STEPS,
            optimizer="replicated-adamw-v1",
            recompute_layers=args.recompute_num_layers,
            smoke=SMOKE
        )
        if tuning.MODE:
            trainer.signature.update(tuning=tuning.RECIPE, run_mode=tuning.MODE)
            if trainer.signature != tuning.expected_signature(tuning.MODE):
                raise ValueError("Unexpected B128 execution signature")
        if rank == 0:
            config = OUTPUT / "config.json"
            if config.exists() and json.loads(config.read_bytes()) != trainer.signature:
                raise ValueError("Existing run uses a different execution signature")
            OUTPUT.mkdir(parents=True, exist_ok=True)
            atomic_json(config, trainer.signature)
        (vision,) = [
            m for m in trainer.unwrapped_models[0].modules() if type(m).__name__ == "Qwen3_5VisionModel"
        ]
        if any(p.requires_grad for p in vision.parameters()):
            raise ValueError("Cached histories require a frozen vision encoder")
        install_reader(vision)
        state = trainer.state
        restart = os.environ.get("NAV2_RESUME") == "1"
        source = os.environ.get("NAV2_SWITCH_FROM")
        if source and (restart or tuning.MODE != "full"):
            raise ValueError("Switch uses a separate, fresh full run")
        if source:
            rng = restore(trainer, Path(source) / "resume.pt", rank, switch=True)
            cursors = [None] * world_size
            dist.all_gather_object(cursors, state.iteration)
            if len(set(cursors)) != 1:
                raise ValueError("Ranks did not load the same source update")
            if rank == 0:
                atomic_json(OUTPUT / "SWITCH.json", dict(step=state.iteration,
                            source=json.loads((Path(source) / "config.json").read_bytes()),
                            target=trainer.signature))
        else:
            rng = restore(trainer, OUTPUT / "resume.pt", rank) if restart else None
        trainer.initial_step = state.iteration
        stop = N_STEPS
        if not 0 <= state.iteration < stop:
            raise ValueError("Already finished or invalid step")
        if tuning.MODE == "probe":
            stop = 3 if restart else 2
            if state.iteration != (2 if restart else 0):
                raise ValueError("Probe must run from 0 to 2, then resume from 2 to 3")
        dist.barrier()
        if rank == 0:
            emit_event(OUTPUT, "start", dict(signature=trainer.signature,
                initial_step=state.iteration, step=state.iteration,
                logical_cursor=state.iteration * LOGICAL_BATCH,
                physical_cursor=state.consumed_train_samples, until=stop))
        train_it, val_it = trainer.setup_training(dataset, None)
        if rng is not None:
            restore_rng(rng)
        if source:
            # Materialize a resumable checkpoint immediately after the first successful update.
            trainer.run_train_step(train_it, val_it)
            if trainer.last_saved != state.iteration:
                trainer.save_checkpoint()
        while state.iteration < stop:
            trainer.run_train_step(train_it, val_it)
        if tuning.MODE == "probe" and trainer.verify_update:
            raise RuntimeError("Probe did not update both heads, projection and adapter")
        if trainer.last_saved != stop:
            trainer.save_checkpoint()
        if trainer.last_saved != stop:
            raise RuntimeError("Missing final checkpoint")
        trainer.finalize_training()
        dist.barrier()
        if rank == 0:
            if not SMOKE and stop == N_STEPS:
                atomic_json(OUTPUT / "COMPLETE.json", dict(
                    status="complete", update=stop, samples=ROWS, valid_samples=ROWS,
                    logical_cursor=stop * LOGICAL_BATCH, physical_cursor=stop * PHYSICAL_BATCH,
                    logical_global_batch=LOGICAL_BATCH, physical_global_batch=PHYSICAL_BATCH,
                    dp=world_size, micro=args.micro_batch_size, accumulation=args.num_microbatches,
                    final_checkpoint=f"checkpoint-{stop}/nav2.pt", resume="resume.pt",
                    evaluation_status="not_run" if os.environ["NAV2_EVAL"] == "0" else "enabled",
                    signature=trainer.signature,
                ))
            elif tuning.MODE == "probe":
                atomic_json(OUTPUT / "PROBE.json", dict(step=stop, initial_step=trainer.initial_step,
                                                        signature=trainer.signature))
            emit_stdout(f"TREE4 FINISHED {stop} cursor {stop * LOGICAL_BATCH} physical_cursor {state.consumed_train_samples}")
        dist.barrier()


if __name__ == "__main__":
    # A failed rank must report its original error immediately. Collective
    # teardown can hang if its peers are still inside a gradient all-reduce.
    Experiment().main()
    if dist.is_initialized():
        dist.destroy_process_group()
