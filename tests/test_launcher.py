"""Exercise real launch scripts with a recording interpreter, without invoking torchrun."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class HandoffTest(unittest.TestCase):
    def test_launch_contract(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            for name in ("model", "data", "work"):
                (home / name).mkdir()
            binary = home / "python"
            binary.write_text("#!" + sys.executable + "\n" + """
import json, os, sys
args = sys.argv[1:]
if args[0] == "-c":
    from tuning import RUN_NAME
    print(RUN_NAME)
if args[0] == "preflight.py":
    print("mock_base_sha")
with open(os.environ['RECORD'], 'a') as f:
    f.write(json.dumps([args, os.environ.get("NAV2_RUN"), os.environ.get("NAV2_RESUME")]) + "\\n")
""")
            binary.chmod(0o755)
            lock = home / "flock"
            lock.write_text("#!/bin/sh\nexit 0\n")
            lock.chmod(0o755)
            if sys.platform == "darwin":
                realpath = home / "realpath"
                realpath.write_text("#!" + sys.executable + "\nimport os, sys\nprint(os.path.realpath(sys.argv[-1]))\n")
                realpath.chmod(0o755)
            record = home / "calls"
            env = dict(PATH=str(home) + os.pathsep + os.environ["PATH"], PYTHONPATH=str(ROOT),
                       NAV2_PEER_ROOT=str(home), CUDA_VISIBLE_DEVICES="0,1,2,3", RECORD=str(record),
                       HOME=d, PYTHONDONTWRITEBYTECODE="1")
            def call(cmd, **overrides):
                return subprocess.run(["bash", "tune.sh", cmd], cwd=ROOT, env={**env, **overrides},
                                      text=True, capture_output=True)

            for bad in [{"NAV2_NPROC": "3"}, {"NAV2_MICRO": "3"}, {"NAV2_MICRO": "0"}, {"CUDA_VISIBLE_DEVICES": "0,0"},
                        {"CUDA_VISIBLE_DEVICES": "0,1,2"}, {"CUDA_VISIBLE_DEVICES": ""}, {"NAV2_RUN": str(home / "work")},
                        {"NAV2_STOP_AT": "4"}, {"NAV2_SMOKE": "1"}]:
                self.assertNotEqual(call("train", **bad).returncode, 0)
            r = call("start")
            self.assertEqual(r.returncode, 0, r.stderr)
            entries = [json.loads(l) for l in record.read_text().splitlines()]
            launches = [r for r in entries if "torch.distributed.run" in r[0]]
            self.assertEqual(len(launches), 3)
            self.assertEqual([r[2] for r in launches], ["0", "1", "0"])
            self.assertTrue(launches[0][1].endswith("-probe"))
            self.assertEqual(launches[0][1], launches[1][1])
            self.assertEqual(launches[0][1], launches[2][1] + "-probe")
            self.assertTrue(any(record[0] == ["check_probe.py"] for record in entries))
            for args, output, _ in launches:
                self.assertIn("--nproc_per_node=4", args)
                for flag, value in (("--micro_batch_size", "2"), ("--global_batch_size", "128"),
                                    ("--train_iters", "22597"), ("--lr", "6e-5"),
                                    ("--lr_warmup_iters", "75"), ("--save_steps", "200"),
                                    ("--recompute_num_layers", "12"), ("--dataset", output + "/dataset.jsonl")):
                    self.assertEqual(args[args.index(flag) + 1], value)

            for dp, micro in ((1, 1), (2, 2), (4, 1), (4, 4), (8, 2), (8, 8)):
                devices = ",".join(str(i) for i in range(dp))
                params = dict(CUDA_VISIBLE_DEVICES=devices, NAV2_MICRO=str(micro))
                r = call("plan", **params)
                self.assertEqual(r.returncode, 0, r.stderr)
                plan = json.loads(r.stdout)
                self.assertEqual((plan["dp"], plan["micro"]), (dp, micro))
                self.assertEqual(dp * micro * plan["accumulation"], 128)
                self.assertEqual(plan["steps"], 22597)
                r = call("train", **params)
                self.assertEqual(r.returncode, 0, r.stderr)
                args, path, _ = json.loads(record.read_text().splitlines()[-1])
                self.assertIn(f"--nproc_per_node={dp}", args)
                self.assertIn(f"-dp{dp}-m{micro}", path)
                self.assertEqual(args[args.index("--micro_batch_size")+1], str(micro))
                self.assertEqual(args[args.index("--global_batch_size")+1], "128")
            source = home / "stopped"
            source.mkdir()
            (source / "resume.pt").touch()
            (source / "config.json").write_text("{}")
            switched = subprocess.run(["bash", "tune.sh", "switch", str(source)], cwd=ROOT,
                                      env={**env, "CUDA_VISIBLE_DEVICES": "5,7", "NAV2_TAG": "move1"},
                                      text=True, capture_output=True)
            self.assertEqual(switched.returncode, 0, switched.stderr)
            args, path, resume = json.loads(record.read_text().splitlines()[-1])
            self.assertIn("--nproc_per_node=2", args)
            self.assertTrue(path.endswith("-dp2-m2-move1"))
            self.assertEqual(resume, "0")
            self.assertNotEqual(call("plan", NAV2_NPROC="2").returncode, 0)
            self.assertNotEqual(call("train", NAV2_TAG="../unsafe").returncode, 0)
