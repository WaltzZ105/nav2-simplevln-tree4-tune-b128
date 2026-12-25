import json
from batch_plan import EXECUTION
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from eval_server import compress_online
from feature_store import Store, validate, files
from index_data import allocate, layout
from settings import WIDTH
from training.tree4_head import loss_sums
from training.tree4_labels import sha
from training.resume import save, restore


class ReleaseTest(unittest.TestCase):
    def test_cache_levels_and_shard_boundaries(self):
        names, use = {}, []
        table = np.full((2, 9), -1)
        paths = ["g00010/" + f"{i:032x}" + ".jpg" for i in range(9)]
        allocate(names, use, table, 0, paths)
        allocate(names, use, table, 1, [paths[0], paths[0]])
        self.assertEqual(use, [3, 1, 1, 1, 2, 2, 2, 2, 0])
        matrix, lengths = layout(use, block=4)
        self.assertEqual(lengths, [96, 192, 0])
        self.assertEqual(matrix[0].tolist(), [0, 12])
        self.assertEqual(matrix[4].tolist(), [-1, 0])
        self.assertEqual(matrix[8].tolist(), [-1, -1])
        self.assertEqual(table[1].tolist(), [0] + [-1] * 7 + [0])

    def test_store_read_and_corruption(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            np.save(root / "offsets.npy", np.array([[0, 12], [-1, -1]]))
            buf = torch.arange(60).to(torch.bfloat16)[:, None].expand(60, WIDTH).contiguous()
            path, receipt = files(0, root)
            buf.view(torch.uint16).numpy().tofile(path)
            receipt.write_text(
                json.dumps(
                    dict(shard=0, tokens=60, key="a", sha256=sha(path), mtime_ns=path.stat().st_mtime_ns)
                )
            )
            validate(0, 60, "a", True, root)
            with self.assertRaises(ValueError):
                validate(0, 60, "b", True, root)
            store = Store(root, root)
            self.assertTrue(torch.equal(buf[:12], store.read(0, 12)))
            self.assertTrue(torch.equal(buf[12:], store.read(0, 48)))
            with self.assertRaises(KeyError):
                store.read(1, 12)
            path.write_bytes(b"x")
            with self.assertRaises(EOFError):
                store.read(0, 48)
            with self.assertRaises(ValueError):
                validate(0, 60, "a", True, root)
            store.close()

    def test_online_uses_latest_four(self):
        for n, expected in ((2, 348), (5, 492), (9, 540)):
            z = torch.arange(n, dtype=torch.float32)[:, None, None].expand(-1, 300, WIDTH)
            ids = torch.tensor([[42] + [248056] * 300 * n + [24]])
            x, y = compress_online(dict(input_ids=ids, mm_token_type_ids=ids.clone()), z)
            self.assertEqual(x["input_ids"].shape[1], expected + 2)
            self.assertEqual(x["mm_token_type_ids"].shape, x["input_ids"].shape)
            self.assertTrue(torch.equal(y[-300:], z[-1]))
            self.assertTrue(torch.equal(y[-348:-300], z[-2, :48]))
            if n == 9:
                self.assertEqual(y[12, 0].item(), 1)

    def test_tail_gradient_is_zero(self):
        hm = torch.randn(2, 512, requires_grad=True)
        ac = torch.randn(2, 512, 4, 4, requires_grad=True)
        mask = torch.zeros(2, 512, dtype=torch.bool)
        mask[0, 1] = True
        y = dict(
            heat=torch.zeros_like(hm),
            action=torch.full_like(ac, 0.25),
            mask=mask,
            real=torch.tensor([True, False]),
        )
        loss_sums((hm, ac), y).sum().backward()
        for grad in (ac.grad, hm.grad):
            self.assertEqual(grad[1].count_nonzero(), 0)
            self.assertGreater(grad[0].count_nonzero(), 0)

    def test_resume_optimizer_and_sample_position(self):
        def make():
            task = torch.nn.Linear(3, 1)
            opt = torch.optim.AdamW(task.parameters())
            scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
            return SimpleNamespace(
                task=task,
                optimizer=opt,
                opt_param_scheduler=scheduler,
                args=SimpleNamespace(),
                signature=dict(EXECUTION),
                state=SimpleNamespace(iteration=0, consumed_train_samples=0),
            )

        def step(t):
            t.optimizer.zero_grad()
            t.task(torch.ones(1, 3)).sum().backward()
            t.optimizer.step()
            t.opt_param_scheduler.step()
            t.state.iteration += 1
            t.state.consumed_train_samples += 128

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "resume.pt"
            a, b = make(), make()
            step(a)
            save(a, path, ["rng"] * 4)
            self.assertEqual(restore(b, path, 0), "rng")
            self.assertEqual(b.state.consumed_train_samples, 128)
            step(a)
            step(b)
            self.assertTrue(torch.equal(a.task.weight, b.task.weight))
            b.signature["micro"] = 16
            with self.assertRaises(ValueError):
                restore(b, path, 0)
