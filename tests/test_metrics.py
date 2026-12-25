"""Verify conditional stopping, early STOP and the per-primitive instruction stream."""
import json
import tempfile
import unittest
from pathlib import Path

from evaluate import score
from training.tree4_labels import CODES, IDS


class RolloutTest(unittest.TestCase):
    def test_conditional_success(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "rollouts_0"
            folder.mkdir()
            manifest = folder / "decisions.jsonl"
            panel = [["scene", str(i)] for i in range(3)]
            decisions, results = [], []
            for scene, eid in panel:
                key = dict(scene=scene, episode_id=eid)
                for tick, name in enumerate(("FFFF", "FSSS")):
                    chunk = ["SFLR".index(c) for c in name]
                    decisions.append(dict(**key, tick=tick, chosen=name, chunk=chunk,
                                          executed=chunk[:2] if tick else chunk, query=0,
                                          peak=int(IDS[0]), class_id=CODES.index(name),
                                          num_images=5 if tick else 2, stop_score=0.25))
                results.append(dict(**key, stopped=True, steps=6, model_calls=2, success=eid == "0",
                                    distance_to_goal=1.0 if eid == "0" else 4.0, spl=0.0,
                                    oracle_success=eid!="2", first_entry=3 if eid!="2" else None,
                                    max_chunk=4, max_move=4, collisions=0, blocked_forward_steps=0,
                                    truncated=False))
            manifest.write_text("\n".join(map(json.dumps, decisions)))
            (folder / "results.jsonl").write_text("\n".join(map(json.dumps, results)))
            summary = score(root, panel, 200)
            self.assertEqual(summary["sr"], 1/3)
            self.assertEqual(summary["stop_given_reached"], 0.5)
            self.assertEqual(summary["early_stop"], 1)
            self.assertEqual(summary["left_then_stopped"], 1)
            decisions[1]["executed"].append(0)
            manifest.write_text("\n".join(map(json.dumps, decisions)))
            with self.assertRaises(AssertionError):
                score(root, panel, 200)
