import io
import json
import socket
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from index_data import row_input, image_path
from rgb_transport import DecisionStream, respond
from training.memory import frame_indices, prefixes, required, VisualMemory
from training.tree4_labels import IDS, CODES, decode_npz


class MemoryTest(unittest.TestCase):
    def test_published_evaluation_window(self):
        memory = VisualMemory()
        memory.reset([0])
        for t in range(1, 205):
            memory.observe([t])
        frames = memory.example("Enter the kitchen")["images"]
        self.assertEqual([v[0] for v in frames], [5 + t for t in frame_indices(199)])
        self.assertEqual(frame_indices(204)[0], 0)

    def test_history_rule(self):
        self.assertEqual(frame_indices(0), (0, 0))
        self.assertEqual(frame_indices(4), (0, 1, 2, 3, 4))
        self.assertEqual(frame_indices(12), (0, 2, 3, 5, 6, 8, 9, 11, 12))
        self.assertEqual(frame_indices(32), (0, 4, 9, 13, 18, 22, 27, 31, 32))
        with self.assertRaises(ValueError):
            frame_indices(-1)

    def test_siblings_and_missing_ancestors(self):
        a, b = "FFFFLFFF", "FFFFRFFF"
        tr = dict(i=2, nodes=[[a, None], [b, None]], episodes=[12], paths=[a + "R", b])
        _, missing = required(tr)
        self.assertEqual(len(missing), 11)
        self.assertIn("", missing)
        self.assertIn("FFFF", missing)
        row = dict(
            geometry_id=2,
            instruction_index=12,
            tick=8,
            instruction="Turn left.",
            branches=[{"actions": "RSSS"}],
            history_action_ids=[1] * 4 + [2] + [1] * 3,
            labels_ref={"member": "g00002/n0000.npz"},
            node_id=0,
        )
        example = row_input(row, {2: tr}, Path("/rgb"), 7)
        self.assertEqual(set(example), {"messages", "images", "channel"})
        self.assertEqual(len(example["images"]), 9)
        self.assertNotIn("actions", json.dumps(example))
        self.assertNotIn(a, json.dumps(example))
        self.assertNotIn("RSSS", json.dumps(example))
        self.assertEqual(example["images"][5], str(image_path(Path("/rgb"), 2, "FFFFL")))
        self.assertNotIn(str(image_path(Path("/rgb"), 2, "FFFFR")), example["images"])
        self.assertEqual(example["messages"][1]["content"].count("<image>"), 9)
        row["history_action_ids"][4] = 3
        with self.assertRaises(ValueError):
            row_input(row, {2: tr}, Path("/rgb"), 7)

    def test_different_early_history_equal_last_16(self):
        a, b = "LFFF" + "F" * 16, "RFFF" + "F" * 16
        self.assertEqual(a[-16:], b[-16:])
        self.assertNotEqual(prefixes(a)[1], prefixes(b)[1])
        self.assertEqual(prefixes(a)[-1], a)

    def test_socket_primitive_updates_and_reset(self):
        frames = []

        def fake(example):
            self.assertEqual(set(example), {"messages", "images"})
            frames.append([im.getpixel((0, 0))[0] for im in example["images"]])
            return {"chosen": "FFFF"}

        with ThreadPoolExecutor(1) as pool, self._pair() as sockets:
            a, b = sockets.pair
            with a.makefile("rwb") as client, b.makefile("rwb") as server:
                worker = pool.submit(respond, server, fake)
                stream = DecisionStream(client)
                rgb = np.zeros((480, 640, 3), np.uint8)
                stream.reset(rgb)
                stream.ask("Find the stairs")
                for t in range(1, 13):
                    rgb.fill(t)
                    stream.observe(rgb)
                    if t % 4 == 0:
                        stream.ask("Find the stairs")
                rgb.fill(44)
                stream.reset(rgb)
                stream.ask("Stop")
                client.write(b'{"close":true}\n')
                client.flush()
                worker.result(timeout=5)
        self.assertEqual(frames[0], [0, 0])
        self.assertEqual(frames[1], list(range(5)))
        self.assertEqual(frames[3], list(frame_indices(12)))
        self.assertEqual(frames[-1], [44, 44])

    def _pair(self):
        from contextlib import ExitStack

        ctx = ExitStack()
        a, b = socket.socketpair()
        for s in (a, b):
            s.settimeout(5)
            ctx.enter_context(s)
        ctx.pair = a, b
        return ctx

    def test_mixture_and_grid_guard(self):
        heat = np.zeros(1147, "f")
        heat[IDS[15]] = 1
        d = np.zeros((1147, 121), "f")
        d[IDS[15], CODES.index("FFFS")] = 0.3
        d[IDS[15], CODES.index("LSSS")] = 0.7

        def encode():
            buf = io.BytesIO()
            np.savez_compressed(
                buf, heatmap_target=heat, action_loss_mask=heat > 0.3, action_class_distribution=d
            )
            return decode_npz(buf.getvalue())

        y = encode()
        self.assertEqual(int(y["mask"].sum()), 1)
        np.testing.assert_allclose(y["action"][15, 0], [0.3, 0.7, 0, 0])
        np.testing.assert_allclose(y["action"][15, 3], [0, 0, 0, 1])
        heat[np.setdiff1d(np.arange(1147), IDS)[0]] = 1
        with self.assertRaises(ValueError):
            encode()


if __name__ == "__main__":
    unittest.main()
