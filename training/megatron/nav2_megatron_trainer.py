"""Integrate the NAV2 dual loss into the upstream Megatron SFT loop."""

import itertools
import dataclasses
import tuning
import subprocess
import sys
import time
from settings import HERE, OUTPUT, SMOKE
from training.resume import atomic_save, rng_state, save
from training.progress_events import emit_event, write_latest_checkpoint
import json
import os
from functools import partial
from pathlib import Path

from batch_plan import (BATCH, MICRO, DP, ACCUMULATION, POLICY, N_STEPS,
                        real_count, verified_schedule)
import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from swift.megatron.trainers import MegatronTrainer

from training.megatron.adapter import checkpoint, install
from training.tree4_batch import Scheduled, TargetCollator
from training.tree4_head import loss_sums


LOGICAL_BATCH = PHYSICAL_BATCH = BATCH


def execution_policy(dp):
    if dp != DP:
        raise ValueError("Runtime data parallel size disagrees with the launch plan")
    return POLICY


class Nav2MegatronTrainer(MegatronTrainer):
    last_saved = 0

    def __init__(self, args, template):
        if (
            args.packing
            or not args.padding_free
            or args.train_dataloader_shuffle
            or args.pipeline_model_parallel_size != 1
            or args.context_parallel_size != 1
            or args.calculate_per_token_loss
            or args.task_type != "causal_lm"
            or args.tuner_type != "full"
        ):
            raise ValueError("Use padding_free, no dataset packing or shuffle, PP=CP=1")
        if (
            not args.no_save_optim
            or not args.no_save_rng
            or not args.save_safetensors
            or args.mcore_model
            or args.mcore_adapter
        ):
            raise ValueError("Use the released Stage-1 weights-only checkpoint configuration")
        shape = (
            args.micro_batch_size,
            mpu.get_data_parallel_world_size(),
            args.num_microbatches,
            args.global_batch_size,
        )
        if (shape != (MICRO, DP, ACCUMULATION, BATCH)
                or shape[0] * shape[1] * shape[2] != BATCH or args.train_iters != N_STEPS):
            raise ValueError(f"Unapproved batch or schedule {shape} / {args.train_iters}")
        if dist.get_rank() == 0:
            print("Tree4 per-rank x DP x accumulation = global", shape, flush=True)
        self.verify_update = os.getenv("NAV2_VERIFY_UPDATE") == "1"
        self.before = None
        super().__init__(args, template)

    def _prepare_peft_model(self, models):
        self.bridge.load_weights(models, self.args.model_dir)
        if len(models) != 1:
            raise ValueError("The NAV2 adapter expects one model chunk per rank")
        model = models[0]
        model.requires_grad_(False)
        self.task = install(model, tuning.RANK, tuning.ALPHA) if tuning.MODE else install(model)
        if tuning.MODE:
            actual = (sum(p.numel() for p in self.task.adapters.parameters()),
                      sum(p.numel() for p in model.parameters() if p.requires_grad))
            if actual != (tuning.ADAPTER_PARAMS, tuning.TOTAL_PARAMS):
                raise ValueError(f"Incorrect trainable parameter counts {actual}")
        return models

    def get_optimizer_and_scheduler(self):
        if not tuning.MODE:
            return super().get_optimizer_and_scheduler()
        from megatron.core.optimizer import AdamOptimizerConfig, get_megatron_optimizer
        from swift.megatron.trainers.base import get_optimizer_param_scheduler

        args = self.args
        # Match the pinned ms-swift AdamW path, preserving all standard overrides.
        config = AdamOptimizerConfig(**{
            f.name: getattr(args, f.name) for f in dataclasses.fields(AdamOptimizerConfig)
            if hasattr(args, f.name) and f.name != "loss_scale"
        })
        if (args.optimizer != "adam" or self._needs_own_param_groups(args, config)
                or (args.lr, args.min_lr, args.clip_grad, args.weight_decay,
                    args.adam_beta1, args.adam_beta2) != (tuning.HEAD_LR, 0, 1, 0.01, 0.9, 0.999)):
            raise ValueError("Unexpected optimizer settings for the pinned Tree4 recipe")
        optimizer = get_megatron_optimizer(
            config, self.wrapped_models, config_overrides=tuning.optimizer_overrides(config))
        scheduler = get_optimizer_param_scheduler(args, optimizer)
        tuning.group_rates(self.task, optimizer, scheduler, 0)
        if dist.get_rank() == 0:
            print(json.dumps(dict(tuning=tuning.RECIPE,
                                  adapter_parameters=sum(p.numel() for p in self.task.adapters.parameters()),
                                  total_trainable=sum(p.numel() for p in self.task.parameters()))), flush=True)
        return optimizer, scheduler

    def _get_data_collator(self):
        return TargetCollator(super()._get_data_collator(), Path(os.environ["TREE4_ROOT"]))

    def _prepare_dataloader(self, train_dataset, val_dataset=None):
        if val_dataset is not None or not self.args.padding_free:
            raise ValueError("Use the standalone closed-loop evaluator and a padding-free train set")
        scheduled = Scheduled(train_dataset, Path(os.environ["TREE4_ORDER"]))
        scheduled.indices = verified_schedule(scheduled.indices)
        if SMOKE:
            scheduled.indices = scheduled.indices[: 3 * self.args.global_batch_size]
        return super()._prepare_dataloader(scheduled)

    def train_step(self, train_data_iterator):
        # Log the rates used by this update, before the scheduler advances.
        rates = (tuning.group_rates(self.task, self.optimizer, self.opt_param_scheduler,
                                    self.state.iteration) if tuning.MODE else {})
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        batches = list(itertools.islice(train_data_iterator, self.args.num_microbatches))
        if len(batches) != self.args.num_microbatches:
            raise ValueError("Incomplete Megatron optimizer batch")
        if any(batch["nav2_targets"]["real"].numel() != self.args.micro_batch_size for batch in batches):
            raise ValueError("Unexpected microbatch size")
        counts = [
            sum(int(batch["nav2_targets"]["real"].sum()) for batch in batches),
            sum(int(batch["nav2_targets"]["mask"].sum()) for batch in batches),
        ]
        self.denominators = torch.tensor(counts, dtype=torch.float32, device="cuda")
        dist.all_reduce(self.denominators, group=mpu.get_data_parallel_group())
        expected = real_count(self.state.iteration)
        if self.denominators[0].item() != expected:
            raise ValueError("Real training row count differs from the fixed schedule")
        if self.denominators.min().item() < 1:
            raise ValueError("A NAV2 optimizer batch has no supervised actions")
        if self.verify_update and self.before is None:
            self.before = {name: weight.detach().clone() for name, weight in self.tracked().items()}
        result = super().train_step(iter(batches))
        if self.before is not None:
            updates = {
                name: float((weight.detach() - self.before[name]).norm())
                for name, weight in self.tracked().items()
            }
            if all(delta > 0 for delta in updates.values()):
                if dist.get_rank() == 0:
                    print(json.dumps({"head_and_adapter_updates": updates}), flush=True)
                self.verify_update = False
                self.before = None
            elif self.state.iteration - self.initial_step + 1 >= 3:
                raise ValueError(f"NAV2 parameters did not update in the first three steps: {updates}")
        if not result[2] or not torch.isfinite(torch.as_tensor(result[1])).all():
            raise FloatingPointError("Invalid optimizer step")
        torch.cuda.synchronize()
        stats = torch.tensor(
            [time.perf_counter() - start, torch.cuda.max_memory_reserved() / 2**30], device="cuda"
        )
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        if dist.get_rank() == 0:
            metrics = dict(
                **rates,
                step=self.state.iteration + 1,
                seconds=stats[0].item(),
                peak_reserved_gib=stats[1].item(),
                real=int(self.denominators[0]),
                micro=self.args.micro_batch_size,
                dp=mpu.get_data_parallel_world_size(),
                accumulation=len(batches),
                global_batch=LOGICAL_BATCH,
                logical_global_batch=LOGICAL_BATCH,
                physical_global_batch=mpu.get_data_parallel_world_size() * len(batches) * self.args.micro_batch_size,
                extra_zero_loss_slots=PHYSICAL_BATCH - expected,
                logical_cursor=(self.state.iteration + 1) * LOGICAL_BATCH,
                physical_cursor=(self.state.iteration + 1) * PHYSICAL_BATCH,
                execution_policy=execution_policy(mpu.get_data_parallel_world_size()),
            )
            emit_event(OUTPUT, "step", dict(step=metrics["step"], metrics=metrics,
                logical_cursor=metrics["logical_cursor"], physical_cursor=metrics["physical_cursor"]))
        return result

    def tracked(self):
        return {
            "heatmap_head": self.task.head.hm_head.weight,
            "action_head": self.task.head.ac_head.weight,
            "input_projection": self.task.input_projection.weight,
            "lora_B": self.task.adapters[0].lora_B,
        }

    def forward_step(self, data_iterator, model):
        batch = self.get_batch(data_iterator)
        targets = batch.pop("nav2_targets")
        batch.pop("loss_scale", None)
        batch.pop("labels")
        return model(**batch), partial(self.nav2_loss, targets=targets)

    def nav2_loss(self, output, *, targets):
        heatmap = output[..., 0].float()
        actions = output[..., 1:].reshape(*heatmap.shape, 4, 4).float()
        numerators = loss_sums((heatmap, actions), targets)
        contributions = numerators / self.denominators
        scale = self.args.num_microbatches * mpu.get_data_parallel_world_size()
        total = scale * contributions.sum()
        metrics = scale * contributions.detach()
        return total, {
            "loss": torch.stack([total.detach(), torch.ones_like(total)]),
            "heatmap_loss": torch.stack([metrics[0], torch.ones_like(total)]),
            "action_loss": torch.stack([metrics[1], torch.ones_like(total)]),
        }

    def _log_callback(self, logs, n_steps):
        for component in ("heatmap_loss", "action_loss"):
            if component in logs:
                dist.all_reduce(logs[component], group=mpu.get_data_parallel_group())
        return super()._log_callback(logs, n_steps)

    def save_checkpoint(self):
        step = self.state.iteration
        output = OUTPUT / f"checkpoint-{step}"
        self.state.last_model_checkpoint = str(output)
        states = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(states, rng_state())
        nav2 = checkpoint(self.task, step)
        if dist.get_rank() == 0:
            nav2["signature"] = self.signature
            nav2["logical_cursor"] = step * LOGICAL_BATCH
            nav2["physical_cursor"] = step * PHYSICAL_BATCH
            nav2["valid_samples"] = min(step * LOGICAL_BATCH, 2892312)
            atomic_save(output / "nav2.pt", nav2)
            save(self, OUTPUT / "resume.pt", states)
            write_latest_checkpoint(OUTPUT, dict(step=step, signature=self.signature,
                logical_cursor=step * LOGICAL_BATCH, physical_cursor=step * PHYSICAL_BATCH,
                checkpoint=f"checkpoint-{step}/nav2.pt"))
            emit_event(OUTPUT, "saved", dict(step=step,
                logical_cursor=step * LOGICAL_BATCH, physical_cursor=step * PHYSICAL_BATCH,
                checkpoint=f"checkpoint-{step}/nav2.pt"))
        dist.barrier()
        self.last_saved = step
        if os.environ["NAV2_EVAL"] == "1" and (not tuning.MODE or step == N_STEPS or step % 400 == 0):
            torch.cuda.empty_cache()
            dist.barrier()
            if dist.get_rank() == 0:
                command = [sys.executable, str(HERE / "evaluate.py"), str(output / "nav2.pt")]
                if SMOKE:
                    command += ["--limit", "4"]
                subprocess.run(command, check=True)
            dist.barrier()
