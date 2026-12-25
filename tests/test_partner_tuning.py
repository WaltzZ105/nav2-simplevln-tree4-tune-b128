"""CPU coverage for the collaborator's version of Megatron and the R32 experiment."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from megatron.core.optimizer import _get_param_groups
from megatron.core.optimizer.optimizer import MegatronOptimizer
from training.megatron.adapter import Layout, ShardedAdapter, checkpoint
from training.megatron.nav2_megatron_trainer import Nav2MegatronTrainer
from batch_plan import physical_schedule, real_count, verified_schedule
from training.resume import save, restore
from eval_server import WithLoRA
import numpy as np
import tuning


def task_fixture(rank, alpha):
    gen = torch.Generator().manual_seed(14)
    t = nn.Module()
    t.adapters = nn.ModuleList(ShardedAdapter(3, Layout(1, (2,), (0,)), gen, 1, False, rank, alpha)
                               for _ in range(40))
    t.head = nn.Linear(3, 2)
    t.input_projection = nn.Linear(3, 3, bias=False)
    t.target_names = [f"attention{i}" for i in range(40)]
    return t


class PartnerTest(unittest.TestCase):
    def test_probe_gate(self):
        from check_probe import check_events
        from training.progress_events import SCHEMA
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            lines = []
            for start, end in ((0, 2), (2, 3)):
                lines.append(dict(event="start", initial_step=start,
                                  signature=tuning.expected_signature("probe")))
                for i in range(start, end):
                    m = dict(step=i + 1, micro=2, dp=4, accumulation=16, physical_global_batch=128,
                             logical_global_batch=128, real=128, lora_lr=1e-4*i/75, head_lr=6e-5*i/75)
                    lines.append(dict(event="step", step=i + 1, metrics=m))
                lines.append(dict(event="saved", step=end))
            for expected in (True, False):
                text = "".join(json.dumps(dict(row, schema=SCHEMA)) + "\n" for row in lines)
                (folder / "training-events.jsonl").write_text(text)
                if expected:
                    self.assertEqual(len(check_events(folder)), 3)
                else:
                    with self.assertRaises(ValueError):
                        check_events(folder)
                lines[-2]["metrics"]["lora_lr"] = 0.

    def test_full_adapter_shapes(self):
        from check_probe import check_export
        gen = torch.Generator().manual_seed(14)
        exported = {}
        targets = []
        for idx in range(32):
            if (idx + 1) % 4:
                layouts = [("linear_attn.in_proj_qkv", Layout(16, (128, 128, 256, 256, 2, 2), (0, 1, 2)))]
            else:
                layouts = [("self_attn.q_proj", Layout(4, (2048, 256, 256), (0,))),
                           ("self_attn.v_proj", Layout(4, (2048, 256, 256), (2,)))]
            for key, layout in layouts:
                a = ShardedAdapter(2560, layout, gen, 1, False, 32, 64)
                name = f"language_model.layers.{idx}.{key}"
                targets.append(name)
                exported[name + ".lora_A"] = a.lora_A.detach()
                exported[name + ".lora_B"] = layout.to_hf(a.lora_B.detach())
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "checkpoint-3").mkdir()
            ck = dict(signature=tuning.expected_signature("probe"), update=3, physical_cursor=384,
                      valid_samples=384, targets=targets, adapter=exported, lora_rank=32, lora_alpha=64)
            torch.save(ck, folder / "checkpoint-3/nav2.pt")
            check_export(folder)

    def test_eval_from_export_and_metadata(self):
        for rank, alpha in ((8, 16), (32, 64)):
            task = task_fixture(rank, alpha)
            x = torch.randn(7, 3)
            with torch.no_grad():
                for layer in task.adapters:
                    self.assertEqual(layer.expand(layer.delta(x)).count_nonzero(), 0)
                    layer.lora_B.normal_()
            with patch("megatron.core.parallel_state.get_data_parallel_rank", return_value=0), \
                    patch("megatron.core.parallel_state.get_tensor_model_parallel_rank", return_value=0), \
                    patch("megatron.core.parallel_state.get_tensor_model_parallel_world_size", return_value=1), \
                    patch("megatron.core.parallel_state.get_tensor_model_parallel_group", return_value=None):
                ck = checkpoint(task, 3)
            ck["signature"] = tuning.expected_signature("full") if rank == 32 else tuning.PEER
            self.assertEqual(tuning.checkpoint_lora(ck), (rank, alpha))
            for name, layer in zip(ck["targets"], task.adapters):
                base = nn.Linear(3, 2)
                wrapped = WithLoRA(base, ck["adapter"][name + ".lora_A"],
                                   ck["adapter"][name + ".lora_B"], rank, alpha)
                torch.testing.assert_close(wrapped(x), base(x) + layer.expand(layer.delta(x)))
            ck["lora_alpha"] = 128
            with self.assertRaises(ValueError):
                tuning.checkpoint_lora(ck)
        with self.assertRaises(ValueError):
            WithLoRA(nn.Linear(3, 2), torch.empty(8, 3), torch.empty(2, 8), 32, 64)

    def test_physical_tail_and_padding(self):
        valid = np.arange(2892312)
        order = np.pad(valid, (0, 168), constant_values=-1)
        physical = physical_schedule(order).reshape(22597, 128)
        np.testing.assert_array_equal(physical.ravel()[:len(valid)], valid)
        self.assertTrue((physical[-1, 24:] == -1).all())
        self.assertEqual((physical < 0).sum(), 104)
        counts = (physical >= 0).sum(axis=1)
        np.testing.assert_array_equal(counts, [real_count(i) for i in range(22597)])
        with self.assertRaises(ValueError):
            verified_schedule(order)  # different row IDs, even if shape and padding agree
        order[90] = -1
        with self.assertRaises(ValueError):
            physical_schedule(order)

    def test_fixed_plan_and_restore_reject_old_batch(self):
        from training.resume import validate_execution_signature
        sig = tuning.expected_signature("full")
        self.assertEqual((sig["micro"], sig["dp"], sig["accumulation"]), (2, 4, 16))
        self.assertEqual(sig["physical_global_batch"], 128)
        self.assertEqual(sig["logical_global_batch"], 128)
        self.assertEqual(sig["extra_filler_per_step"], 0)
        self.assertEqual(sig["steps"], 22597)
        self.assertEqual(sig["last_step_valid"], 24)
        self.assertEqual(sig["tuning"]["warmup"] * 128, 9600)
        validate_execution_signature(sig)
        for bad in (tuning.PEER, dict(sig, accumulation=27), dict(sig, steps=9039),
                    dict(sig, physical_global_batch=324), dict(sig, schedule_i64le_sha256="old")):
            with self.assertRaises(ValueError):
                validate_execution_signature(bad)

    def test_identity_and_output_protection(self):
        sig = tuning.expected_signature("full")
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            run = home / tuning.run_name()
            tuning.check_run(sig, home, run, "full", False)
            for bad in ("model", "index", "schema"):
                with self.assertRaises(ValueError):
                    tuning.check_run({**sig, bad: "other"}, home, run, "full", False)
            with self.assertRaises(ValueError):
                tuning.check_run(sig, home, home / "run-dp4", "full", False)
            run.mkdir()
            (run / "resume.pt").touch()
            for wrong in (tuning.PEER, tuning.expected_signature("probe")):
                (run / "config.json").write_text(json.dumps(wrong))
                with self.assertRaises(ValueError):
                    tuning.check_run(sig, home, run, "full", True)
            (run / "config.json").write_text(json.dumps(sig))
            with self.assertRaises(ValueError):
                tuning.check_run(sig, home, run, "full", False)
            tuning.check_run(sig, home, run, "full", True)


class ReplicatedAdamW(torch.optim.AdamW):
    """Exercise MCore's actual checkpoint remapping, using torch AdamW on CPU."""
    def load_state_dict(self, state_dict):
        state_dict["param_groups"] = MegatronOptimizer._filter_and_reorder_param_groups(
            self.param_groups, state_dict["param_groups"])
        return super().load_state_dict(state_dict)


def cpu_optimizer(config, wrapped_models, config_overrides):
    groups = _get_param_groups(wrapped_models, config, config_overrides)
    return ReplicatedAdamW(groups, lr=config.lr, weight_decay=config.weight_decay, foreach=False)


def make():
    model = nn.Module()
    model.nav2 = task_fixture(32, 64)
    args = SimpleNamespace(optimizer="adam", lr=6e-5, min_lr=0., lr_warmup_init=0.,
                           train_iters=22597, global_batch_size=128, clip_grad=1., weight_decay=0.01,
                           lr_decay_iters=None, lr_wsd_decay_iters=None, lr_warmup_fraction=None,
                           lr_warmup_iters=75, lr_decay_style="cosine", start_weight_decay=0.01,
                           end_weight_decay=0.01, weight_decay_incr_style="constant",
                           lr_wsd_decay_style=None, adam_beta1=0.9, adam_beta2=0.999,
                           vit_lr=None, aligner_lr=None, apply_wd_to_qk_layernorm=False)
    trainer = SimpleNamespace(args=args, wrapped_models=[model], task=model.nav2,
                              _needs_own_param_groups=Nav2MegatronTrainer._needs_own_param_groups,
                              state=SimpleNamespace(iteration=0, consumed_train_samples=0),
                              signature=tuning.expected_signature("full"))
    with patch("megatron.core.optimizer.get_megatron_optimizer", cpu_optimizer), \
            patch.object(tuning, "MODE", "full"), patch.object(dist, "get_rank", return_value=0), \
            patch.object(dist, "get_world_size", return_value=1), \
            patch.object(dist, "all_gather_object", lambda out, obj: out.__setitem__(0, obj)):
        trainer.optimizer, trainer.opt_param_scheduler = Nav2MegatronTrainer.get_optimizer_and_scheduler(trainer)
    return trainer


def step(t):
    t.optimizer.zero_grad()
    x = torch.ones(1, 3)
    task = t.task
    loss = task.head(task.input_projection(x)).sum()
    loss = loss + sum(a.expand(a.delta(x)).sum() for a in task.adapters)
    loss.backward()
    t.optimizer.step()
    t.opt_param_scheduler.step(increment=128)
    t.state.iteration += 1
    t.state.consumed_train_samples += 128


class RatesTest(unittest.TestCase):
    def test_normalization_across_layouts(self):
        from batch_plan import execution
        from training.tree4_head import loss_sums
        # Emulate accumulation averaging followed by DP averaging on the same logits.
        for valid in (128, 24):
            output = torch.randn(128, 2, 17, requires_grad=True)
            y = dict(real=torch.arange(128) < valid, heat=torch.rand(128, 2),
                     action=torch.rand(128, 2, 4, 4).softmax(-1),
                     mask=(torch.arange(128)[:, None] < valid) & (torch.rand(128, 2) > 0.2))
            den = torch.stack([y["real"].sum(), y["mask"].sum()])
            loss = (loss_sums((output[..., 0], output[..., 1:].reshape(128, 2, 4, 4)), y)/den).sum()
            reference, = torch.autograd.grad(loss, output)
            for dp, micro in ((1, 1), (2, 2), (4, 2), (8, 4)):
                plan = execution(dp, micro)
                fake = SimpleNamespace(args=SimpleNamespace(num_microbatches=plan["accumulation"]),
                                       denominators=den)
                output.grad = None
                with patch("megatron.core.parallel_state.get_data_parallel_world_size", return_value=dp):
                    for j in range(0, 128, micro):
                        sub = slice(j, j + micro)
                        part, _ = Nav2MegatronTrainer.nav2_loss(
                            fake, output[sub], targets={k: v[sub] for k, v in y.items()})
                        (part / plan["accumulation"] / dp).backward()
                torch.testing.assert_close(reference, output.grad)
                self.assertFalse(output.grad[valid:].count_nonzero())

    def test_switch_preserves_optimizer_cursor_and_rejects_accidental_changes(self):
        from batch_plan import execution
        from training.resume import compatible
        with tempfile.TemporaryDirectory() as root:
            a, b, c = make(), make(), make()
            a.signature.update(execution(2, 2))
            b.signature.update(execution(4, 4))
            c.signature.update(execution(1, 1))
            step(a)
            step(a)
            path = Path(root) / "resume.pt"
            save(a, path, ["rng0", "rng1"])
            with self.assertRaises(ValueError):
                restore(b, path, 0)
            for wrong in ({"index": "other"}, {"run_mode": "probe"}, {"tuning": {}},
                          {"accumulation": 5}, {"micro": 3}, {"optimizer": "other"}):
                with self.assertRaises(ValueError):
                    compatible(a.signature, dict(b.signature, **wrong), True)
            self.assertIsNone(restore(b, path, 3, switch=True))
            self.assertEqual(restore(c, path, 0, switch=True), "rng0")
            for t in (a, b, c):
                self.assertEqual(t.state.consumed_train_samples, 256)
                tuning.group_rates(t.task, t.optimizer, t.opt_param_scheduler, 2)
                step(t)
            for x, y, z in zip(a.task.parameters(), b.task.parameters(), c.task.parameters()):
                self.assertTrue(torch.equal(x, y) and torch.equal(x, z))
            save(b, Path(root) / "new.pt", list(range(4)))
            self.assertEqual(restore(b, Path(root) / "new.pt", 3), 3)
            with self.assertRaises(ValueError):
                save(b, Path(root) / "bad.pt", [1, 2])

    def test_real_grouping_schedule_and_resumed_update(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = make(), make()
            path = Path(root) / "resume.pt"
            step(a)
            step(a)
            save(a, path, ["a", "b", "c", "d"])
            self.assertEqual(restore(b, path, 3), "d")
            self.assertEqual(b.state.consumed_train_samples, 256)
            self.assertEqual(len(b.optimizer.param_groups), 3)
            for t in (a, b):
                tuning.group_rates(t.task, t.optimizer, t.opt_param_scheduler, 2)
                step(t)
            for x, y in zip(a.task.parameters(), b.task.parameters()):
                self.assertTrue(torch.equal(x, y))
            for i in (75, 400, 4800, 9039, 22596, 22597):
                b.opt_param_scheduler.step(i * 128 - b.opt_param_scheduler.num_steps)
                rates = tuning.group_rates(b.task, b.optimizer, b.opt_param_scheduler, i)
                if i == 75:
                    self.assertAlmostEqual(rates["lora_lr"], 1e-4)
                    self.assertAlmostEqual(rates["head_lr"], 6e-5)
                if i == 22597:
                    self.assertEqual(rates, dict(lora_lr=0., head_lr=0.))
            b.optimizer.param_groups[0]["max_lr"] = 1.
            with self.assertRaises(ValueError):
                tuning.group_rates(b.task, b.optimizer, b.opt_param_scheduler, 22597)
