"""CPU checks for the independent evaluator, including failure and resume paths."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import best128 as b
import tuning
from batch_plan import execution, N_STEPS
from training.tree4_labels import IDS, CODES


def fixture(out, step, successes=2, spl=0.5, smoke=False):
    keys = b.panel()[:4] if smoke else b.panel()
    b.write(out / "panel.json", keys)
    sub = out / "rollouts_0"
    sub.mkdir()
    with (sub / "decisions.jsonl").open("w") as f, (sub / "results.jsonl").open("w") as g:
        for i, (scene, eid) in enumerate(keys):
            ok = i < successes
            key = dict(scene=scene, episode_id=eid)
            d = dict(**key, tick=0, chosen="SSSS", executed=[0], chunk=[0]*4, query=0,
                     peak=int(IDS[0]), class_id=CODES.index("SSSS"), num_images=2, stop_score=0.7)
            r = dict(**key, stopped=True, truncated=False, steps=1, model_calls=1,
                     distance_to_goal=1. if ok else 4., success=float(ok), spl=spl if ok else 0.,
                     first_entry=0 if ok else None, oracle_success=float(ok), max_chunk=4, max_move=4,
                     collisions=0, blocked_forward_steps=0)
            print(json.dumps(d), file=f)
            print(json.dumps(r), file=g)
    b.write(out / "summary.json", b.evaluate.score(out, keys, step))
    return out


class BestTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.out = self.base / "results"
        self.run1 = self.base / "original"
        self.sig = tuning.expected_signature("full")
        b.write(self.run1 / "config.json", self.sig)

    def export(self, step):
        p = self.run1 / f"checkpoint-{step}/nav2.pt"
        p.parent.mkdir()
        p.write_bytes(f"fixture {step}".encode())
        return p

    def test_checkpoint_cursor_and_lora(self):
        import torch
        for sig, rank in [(self.sig, 32), (tuning.PEER, 8)]:
            path = self.base / f"cpu-{rank}.pt"
            body = dict(signature=sig, update=400, lora_rank=rank, lora_alpha=rank*2,
                        logical_cursor=400*sig["logical_global_batch"],
                        physical_cursor=400*sig["physical_global_batch"],
                        valid_samples=400*sig["logical_global_batch"])
            torch.save(body, path)
            b.validate_model(path, 400, sig)
            self.assertRaises(ValueError, b.validate_model, path, 800, sig)
            torch.save(dict(body, valid_samples=0), path)
            self.assertRaises(ValueError, b.validate_model, path, 400, sig)
            torch.save(dict(body, lora_rank=64), path)
            self.assertRaises(ValueError, b.validate_model, path, 400, sig)

    def test_schedule_and_signature(self):
        self.assertEqual(len(b.candidates(N_STEPS)), 57)
        self.assertEqual(b.candidates(N_STEPS)[-2:], [22400,22597])
        self.assertEqual(b.candidates(9039)[-1],9039)
        b.signature(self.sig, False)
        b.signature(tuning.PEER, True)
        for s in (tuning.PEER, tuning.expected_signature("probe"), dict(self.sig, model="different")):
            self.assertRaises(ValueError, b.signature, s, False)
        self.assertRaises(ValueError, b.signature, dict(tuning.PEER, cfg_policy="x"), True)

    def test_ties(self):
        items = [dict(update=n, successes=c, spl=s) for n,c,s in
                 [(400,12,.08),(800,13,.07),(1200,13,.09),(1600,13,.09)]]
        self.assertEqual(b.winner(items)["update"],1200)
        self.assertEqual(b.winner(items[:2])["update"],800)

    def test_switch(self):
        new = self.base / "switched"
        s2 = dict(self.sig, **execution(2,4))
        b.write(new / "config.json", s2)
        self.assertRaises(FileNotFoundError,b.lineage,[self.run1,new],False)
        b.write(new / "SWITCH.json", dict(step=800, source=self.sig,target=s2))
        runs=b.lineage([self.run1,new], False)
        self.assertEqual(b.locate(runs,800)[0].parents[1],self.run1)
        self.assertEqual(b.locate(runs,1200)[0].parents[1],new)
        self.assertRaises(ValueError,b.lineage,[new],False)

    def test_reject_invalid_rollouts(self):
        self.assertRaises(ValueError, b.verified_score, fixture(self.base/"sm",400,smoke=True),400)
        p=fixture(self.base/"ok",400)
        self.assertEqual(b.verified_score(p,400)["successes"],2)
        self.assertRaises(ValueError,b.verified_score,p,800)
        d=p/"rollouts_0/results.jsonl"
        lines=d.read_text().splitlines()
        d.write_text("\n".join(lines[:-1]))
        with self.assertRaises((ValueError,AssertionError)):
            b.verified_score(p,400)

    def test_select_restart_missing_last_and_copy(self):
        a=SimpleNamespace(run=[self.run1],out=self.out,command="scan",baseline=False)
        first=self.export(400)
        self.export(200)
        self.export(N_STEPS)
        calls = []
        def fake(args):
            step=int(args.checkpoint.parent.name.split("-")[1])
            calls.append(step)
            return fixture(args.output_parent,step,successes=2 if step==400 else 1)
        with patch.object(b,"preflight"), patch.object(b,"validate_model"), \
                patch.object(b.evaluate,"run",side_effect=fake), patch("best128.print"):
            b.select(a)
            b.select(a)
            self.assertEqual(calls,[400,N_STEPS])
            self.assertEqual((self.out/"best/nav2.pt").read_bytes(),first.read_bytes())
            self.assertEqual((self.out/"last/nav2.pt").read_bytes(),b"fixture 22597")
            self.assertFalse(b.read(self.out/"status.json")["complete"])
            self.assertEqual(len(b.read(self.out/"status.json")["missing"]),55)
            a.command="finish"
            self.assertRaises(SystemExit,b.select,a)
            first.write_bytes(b"changed")
            self.assertRaises(ValueError,b.select,a)
            self.assertEqual((self.out/"best/nav2.pt").read_bytes(),b"fixture 400")

    def test_full_plan(self):
        self.out.mkdir()
        p=self.export(400)
        items=[dict(update=i,episodes=128,successes=1,sr=1/128,spl=.001,entered=1,stop_given_reached=1.,
                    ne_m=5.,early_stop=127,truncated=0,source=str(p),rollouts="test",sha256=b.sha(p))
               for i in b.candidates(N_STEPS)]
        items[-1].update(successes=2,sr=2/128,entered=2)
        with patch("best128.print"):
            result=b.report(self.out,N_STEPS,items)
        self.assertTrue(result["complete"])
        self.assertEqual(result["best"]["update"],N_STEPS)
