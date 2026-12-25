"""Evaluate committed Tree4 exports in a separate process. Never touch trainer state."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from batch_plan import N_STEPS, execution
import evaluate
from panel_data import ASSETS, HERE, panel, sha, verify
from tuning import PEER, RECIPE, checkpoint_lora


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".tmp")
    with tmp.open("w") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    if read(tmp) != data:
        raise IOError(f"Cannot verify {p}")
    tmp.replace(p)


def candidates(total):
    return [*range(400, total, 400), total]


def signature(s, baseline):
    if baseline:
        expected = dict(PEER)
        if s.get("dp") == 3:
            expected.update(dp=3, micro=4, execution_policy="fixed_dp3_pad4_v1")
    else:
        expected = dict(PEER, **execution(s["dp"], s["micro"]), tuning=RECIPE, run_mode="full")
    if s != expected:
        raise ValueError("Expected the original HKU full run (--baseline), or a full Tree4 B128 tune run. "
                         "Do not use a probe, CFG, correction, or unrelated checkpoint.")


def lineage(roots, baseline):
    """A SWITCH.json is written at the last committed update of the previous segment."""
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("Specify distinct training segments in chronological order")
    runs = []
    for d in roots:
        s = read(d / "config.json")
        signature(s, baseline)
        cut = 0
        if runs:
            if baseline:
                raise ValueError("Use one consolidated baseline run")
            sw = read(d / "SWITCH.json")
            cut = sw["step"]
            if (sw["source"] != runs[-1][1] or sw["target"] != s or
                    not runs[-1][2] < cut < s["steps"]):
                raise ValueError(f"Inconsistent switch at {d}")
        elif (d / "SWITCH.json").exists():
            raise ValueError("Include the parent run first, then repeat --run for the switched run")
        runs.append((d, s, cut))
    return runs


def locate(runs, step):
    d, sig, _ = next(r for r in reversed(runs) if r[2] < step)
    return d / f"checkpoint-{step}/nav2.pt", sig


def validate_model(path, step, sig):
    import torch
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if ck["update"] != step or ck["signature"] != sig:
        raise ValueError(f"Export update or fingerprint disagrees with run at {path}")
    checkpoint_lora(ck)
    if (ck["valid_samples"] != min(step * sig["logical_global_batch"], 2892312)
            or ck["physical_cursor"] != step * sig["physical_global_batch"]
            or ck["logical_cursor"] != step * sig["logical_global_batch"]):
        raise ValueError(f"Unexpected cursor at {path}")


def verified_score(folder, step):
    keys = panel()
    if not __debug__ or read(folder / "panel.json") != keys:
        raise ValueError("Only an exact full panel can enter selection")
    result = evaluate.score(folder, keys, step)
    if result != read(folder / "summary.json"):
        raise ValueError(f"Summary and decision replay differ at {folder}")
    if (result["episodes"] != 128 or result["hfov"] != 90 or not result["trace_verified"]
            or result["primitive_action_budget"] != 300 or not result["visual_memory"]
            or result["sr"] != result["successes"] / 128 or not 0 <= result["spl"] <= result["sr"] + 1e-6
            or not math.isfinite(result["ne_m"])):
        raise ValueError("Invalid full evaluation")
    return {k:result[k] for k in ("update", "episodes", "successes", "sr", "spl", "entered",
                                  "stop_given_reached", "ne_m", "early_stop", "truncated")}


def winner(rows):
    return max(rows, key=lambda r: (r["successes"], r["spl"], -r["update"]))


def publish_weight(root, label, row):
    # Point a single atomic symlink at a verified, self-contained copy on persistent storage.
    sha256 = row["sha256"]
    dest = root / "weights" / f"{row['update']:06d}-{sha256}"
    target = root / label
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staging = Path(tmp) / "export"
            staging.mkdir()
            saved = staging / "nav2.pt"
            with Path(row["source"]).open("rb") as src, saved.open("xb") as dst:
                shutil.copyfileobj(src, dst, 4 << 20)
                dst.flush()
                os.fsync(dst.fileno())
            if sha(saved) != sha256:
                raise IOError("Checkpoint changed while copying")
            write(staging / "selection.json", row)
            staging.rename(dest)
    elif read(dest / "selection.json") != row or sha(dest / "nav2.pt") != sha256:
        raise IOError("Archived checkpoint metadata or contents changed")
    if not target.is_symlink() or target.resolve() != dest:
        link = root / f".{label}.{time.time_ns()}"
        link.symlink_to(dest.relative_to(root), target_is_directory=True)
        link.replace(target)


def report(root, total, rows):
    rows = sorted(rows, key=lambda r: r["update"])
    steps = [r["update"] for r in rows]
    planned = candidates(total)
    if len(steps) != len(set(steps)) or set(steps) - set(planned):
        raise ValueError("Duplicate or out-of-schedule result")
    missing = sorted(set(planned) - set(steps))
    result = dict(complete=not missing, evaluated=len(rows), expected=len(planned),
                  missing=missing, best=winner(rows) if rows else None, last=None,
                  order="successes desc, SPL desc, step asc", panel_sha256=evaluate.PANEL_SHA)
    if rows:
        publish_weight(root, "best", result["best"])
        if steps[-1] == total:
            result["last"] = rows[-1]
            publish_weight(root, "last", rows[-1])
        tmp = root / ".scores.tmp"
        with tmp.open("w", newline="") as stream:
            names = ["update", "episodes", "successes", "sr", "spl", "entered", "stop_given_reached",
                     "ne_m", "early_stop", "truncated", "sha256", "source", "rollouts"]
            writer = csv.DictWriter(stream, fieldnames=names)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(root / "scores.csv")
    write(root / "status.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def preflight():
    if not __debug__:
        raise RuntimeError("Do not use -O")
    ids = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
    if not 1 <= len(ids) <= 4 or any(not i or i != i.strip() for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Select 1 to 4 dedicated evaluation GPUs explicitly")
    evaluate.check_sim()
    if os.environ.get("PYTHONOPTIMIZE") or os.environ.get("PYTHONHOME"):
        raise ValueError("Clear PYTHONOPTIMIZE and PYTHONHOME in the evaluation shell")
    verify(Path(os.environ["NAV2_EVAL_EPISODES"]), Path(os.environ["NAV2_EVAL_SCENES"]))
    env = dict(os.environ, PYTHONPATH=os.getenv("NAV2_SIM_PYTHONPATH", ""),
               LD_LIBRARY_PATH=os.getenv("NAV2_SIM_LD_LIBRARY_PATH", ""), PYTHONNOUSERSITE="1")
    env.pop("LD_PRELOAD", None)
    env.pop("PYTHONHOME", None)
    subprocess.run([env["NAV2_SIM_PYTHON"], "-B", "-c",
                    "from importlib.metadata import version; import habitat,habitat_sim,measures;"
                    "assert version('habitat-lab')==version('habitat-sim')=='0.2.4';"
                    "print('Habitat-Lab and Sim 0.2.4 imported')"], check=True, cwd=HERE, env=env)


def run_one(root, step, path, sig, smoke=False):
    stat = path.stat()
    validate_model(path, step, sig)
    fingerprint = sha(path)
    logs = root / ("smoke" if smoke else "traces") / f"step-{step}"
    logs.mkdir(parents=True, exist_ok=True)
    folder = evaluate.run(SimpleNamespace(checkpoint=path, limit=4 if smoke else None, output_parent=logs))
    if not os.path.samestat(stat, path.stat()) or sha(path) != fingerprint:
        raise RuntimeError(f"Checkpoint replaced during evaluation: {path}")
    if smoke:
        return
    row = dict(verified_score(folder, step), sha256=fingerprint, source=str(path), rollouts=str(folder))
    write(root / "receipts" / f"{step}.json", row)
    return row


def prior(root, runs):
    rows = []
    for p in sorted((root / "receipts").glob("*.json")):
        step = int(p.stem)
        r = read(p)
        path, _ = locate(runs, step)
        if r["source"] != str(path) or (path.exists() and sha(path) != r["sha256"]):
            raise ValueError(f"Run or checkpoint changed at {step}. Use an independent output directory.")
        if any(r[k] != v for k,v in verified_score(Path(r["rollouts"]), step).items()):
            raise ValueError(f"Bad result receipt at {step}")
        rows.append(r)
    return rows


def select(a):
    roots = [p.resolve() for p in a.run]
    runs = lineage(roots, a.baseline)
    total = runs[-1][1]["steps"]
    planned = candidates(total)
    root = a.out.resolve()
    if any(root == r or r in root.parents for r in roots):
        raise ValueError("Keep the evaluation output separate from the training runs")
    if a.command == "plan":
        present = [s for s in planned if locate(runs, s)[0].is_file()]
        print(json.dumps(dict(steps=planned, expected=len(planned), available=present,
                              missing=[s for s in planned if s not in present])))
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked(a, root, roots, runs, total, planned)


def locked(a, root, roots, runs, total, planned):
    manifest = root / "experiment.json"
    files = ["best128.py", "evaluate.py", "eval_runner.py", "eval_server.py", "panel_data.py",
             "config/vln_r2r.yaml", "training/tree4_head.py", "training/memory.py", "visual_tokens.py"]
    protocol = dict(panel=evaluate.PANEL_SHA, episode_sha256=ASSETS["episode_sha256"],
                    code={f:sha(HERE / f) for f in files}, steps=planned,
                    segments=[[str(d), s, cut] for d,s,cut in runs])
    if manifest.exists():
        old = read(manifest)
        n = len(old["segments"])
        if old != dict(protocol, segments=protocol["segments"][:n]):
            raise ValueError("Selection directory belongs to another protocol or training run")
        if len(runs) > n and any(int(p.stem) > runs[n][2] for p in (root / "receipts").glob("*.json")):
            raise ValueError("The switch rewound evaluated updates. Use a new --out directory.")
    elif any(p.name != ".selection.lock" for p in root.iterdir()):
        raise ValueError("Use a fresh selection directory")
    write(manifest, protocol)
    preflight()
    if a.command == "smoke":
        for step in [*planned, 200]:
            path, sig = locate(runs, step)
            if path.is_file():
                run_one(root, step, path, sig, smoke=True)
                return
        raise ValueError("No scheduled export or checkpoint-200 available for smoke")
    rows = prior(root, runs)
    finished = {r["update"] for r in rows}
    result = report(root, total, rows)
    while not result["complete"]:
        ended_at_start = (roots[-1] / "COMPLETE.json").is_file()
        for step in planned:
            if step in finished:
                continue
            path, sig = locate(runs, step)
            if not path.is_file():
                continue
            rows.append(run_one(root, step, path, sig))
            result = report(root, total, rows)
            finished.add(step)
        if result["complete"]:
            break
        ended = (roots[-1] / "COMPLETE.json").is_file()
        if ended and not ended_at_start:
            continue
        if a.command != "watch" or ended:
            if a.command == "finish" or ended:
                raise SystemExit(f"Incomplete panel selection. Missing updates: {result['missing']}")
            return
        time.sleep(45)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("plan", "smoke", "scan", "watch", "finish"))
    p.add_argument("--run", type=Path, action="append", required=True,
                   help="Full run with config.json. Repeat from oldest to newest for tune.sh switch.")
    p.add_argument("--out", type=Path, required=True, help="Separate persistent output directory")
    p.add_argument("--baseline", action="store_true", help="One complete original B320 rank-8 run only")
    select(p.parse_args())
