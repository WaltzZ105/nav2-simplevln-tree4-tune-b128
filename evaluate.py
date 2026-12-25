"""Score the frozen R2R val_unseen panel using real four-action Habitat rollouts."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
PANEL_SHA = "2b8c088ab91ebde7865e2b9a634cb5a661c79e7194b1ef318c6aae63cb734a28"


def score(out, panel, update):
    from training.tree4_labels import CODES, IDS
    from collections import Counter

    lengths = Counter()
    routes = Counter()
    partial = 0
    total_f = total_actions = spin = 0
    keys = {tuple(k) for k in panel}
    episodes = {}
    for folder in sorted(out.glob("rollouts_*")):
        traces = defaultdict(list)
        for line in (folder / "decisions.jsonl").read_text().splitlines():
            decision = json.loads(line)
            key = (decision["scene"], decision["episode_id"])
            traces[key].append(decision)
        for line in (folder / "results.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = (row["scene"], row["episode_id"])
            if key in episodes or key not in keys:
                raise ValueError(f"Unexpected or repeated episode {key}")
            decisions = traces.pop(key)
            count, stopped = 0, False
            history = []
            for tick, d in enumerate(decisions):
                chunk, actual = d["chunk"], d["executed"]
                assert tick == d["tick"] and not stopped
                assert d["chosen"] == "".join("SFLR"[a] for a in chunk)
                assert 0 <= d["stop_score"] <= 1
                assert d["num_images"] == min(tick * 4 or 1, 8) + 1 and len(history) == tick * 4
                assert 0 <= d["query"] < 512 and d["peak"] == int(IDS[d["query"]])
                assert 0 <= d["class_id"] < 121 and d["chosen"] == CODES[d["class_id"]]
                history.extend(actual)
                lengths[len(actual)] += 1
                routes[d["chosen"]] += 1
                total_actions += sum(a != 0 for a in actual)
                total_f += actual.count(1)
                spin += int(set(actual) <= {2, 3})
                partial += int(len(actual) < 4)
                expected = chunk[: 300 - count]
                if 0 in expected:
                    expected = expected[: expected.index(0) + 1]
                assert actual and actual == expected
                count += len(actual)
                stopped = actual[-1] == 0
            assert row["max_chunk"] == 4 and row["max_move"] == 4 and len(decisions) == row["model_calls"]
            assert row["steps"] == count and stopped == row["stopped"] and (stopped or count == 300)
            assert row["truncated"] == (not stopped)
            assert bool(row["success"]) == (stopped and row["distance_to_goal"] < 3)
            assert not row["success"] or row["oracle_success"]
            episodes[key] = row
        assert not traces
    if set(episodes) != keys:
        raise ValueError("Rollouts do not cover exactly the requested panel")
    rows = list(episodes.values())
    return dict(
        update=update,
        hfov=90,
        episodes=len(rows),
        reached=sum(int(r["oracle_success"]) for r in rows),
        partial_chunks=partial,
        route_counts=dict(routes),
        ffff_frac=routes["FFFF"] / sum(routes.values()),
        stop_given_reached=(
            sum(r["success"] for r in rows) / sum(r["first_entry"] is not None for r in rows)
            if any(r["first_entry"] is not None for r in rows)
            else None
        ),
        stop_precision=(
            sum(r["success"] for r in rows) / sum(r["stopped"] for r in rows)
            if any(r["stopped"] for r in rows)
            else None
        ),
        entered=sum(r["first_entry"] is not None for r in rows),
        blocked50=sum(r["blocked_forward_steps"] >= 50 for r in rows),
        successes=sum(int(r["success"]) for r in rows),
        sr=statistics.mean(r["success"] for r in rows),
        spl=statistics.mean(r["spl"] for r in rows),
        oracle_success=statistics.mean(r["oracle_success"] for r in rows),
        ne_m=statistics.mean(r["distance_to_goal"] for r in rows),
        stopped=sum(r["stopped"] for r in rows),
        truncated=sum(r["truncated"] for r in rows),
        max_chunk=4,
        max_move=4,
        primitive_action_budget=300,
        chunk_counts={str(k): lengths[k] for k in range(1, 5)},
        collisions=sum(r["collisions"] for r in rows),
        forward_steps=total_f,
        collisions_per_100F=100 * sum(r["collisions"] for r in rows) / max(1, total_f),
        blocked_per_100F=100 * sum(r["blocked_forward_steps"] for r in rows) / max(1, total_f),
        turn_chunks=spin,
        calls_per_100_motion=100 * sum(lengths.values()) / max(1, total_actions),
        early_stop=sum(r["stopped"] and r["first_entry"] is None for r in rows),
        left_then_stopped=sum(
            r["stopped"] and r["first_entry"] is not None and r["distance_to_goal"] >= 3 for r in rows
        ),
        panel_source_sha256=PANEL_SHA,
        action_history=False,
        visual_memory=True,
        queries=512,
        trace_verified=True,
    )


def check_sim():
    for key in ["NAV2_SIM_PYTHON", "NAV2_EVAL_EPISODES", "NAV2_EVAL_SCENES", "NAV2_MODEL"]:
        if not os.environ.get(key) or not Path(os.environ[key]).exists():
            raise ValueError(f"Missing eval dependency {key}")


def run(args):
    import torch
    from settings import atomic_json

    check_sim()
    if not __debug__:
        raise ValueError("Enable rollout checks")
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "LOCAL_WORLD_SIZE",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
        )
    }
    panel_bytes = (HERE / "config/panel128.json").read_bytes()
    if hashlib.sha256(panel_bytes).hexdigest() != PANEL_SHA:
        raise ValueError("Changed evaluation panel")
    panel = json.loads(panel_bytes)
    if args.limit is not None:
        if not 1 <= args.limit <= len(panel):
            raise ValueError("Invalid panel size")
        panel = panel[: args.limit]
    ck = torch.load(args.checkpoint, mmap=True, weights_only=True, map_location="cpu")
    args.update = ck["update"]
    del ck
    gpu_ids = env.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    gpu_ids = gpu_ids[: min(len(panel), 4)]
    if len(set(gpu_ids)) != len(gpu_ids) or not all(gpu_ids):
        raise ValueError("Expected 1 to 4 visible GPUs")
    parent = getattr(args, "output_parent", args.checkpoint.parent)
    out = Path(tempfile.mkdtemp(dir=parent, prefix=f"eval-{len(panel)}-"))
    print("Rollouts", out, flush=True)
    (out / "panel.json").write_text(json.dumps(panel, indent=2) + "\n")
    env.update(
        EGL_PLATFORM="surfaceless",
        __GLX_VENDOR_LIBRARY_NAME="nvidia",
        HABITAT_SIM_LOG="quiet",
        MAGNUM_LOG="quiet",
    )
    children = []
    with tempfile.TemporaryDirectory(prefix="egg4-eval-") as tmp:
        try:
            for i, gpu in enumerate(gpu_ids):
                sock = str(Path(tmp) / str(i))
                model = [
                    sys.executable,
                    "-u",
                    str(HERE / "eval_server.py"),
                    "--model",
                    env["NAV2_MODEL"],
                    "--checkpoint",
                    str(args.checkpoint),
                    "--socket",
                    sock,
                ]
                sim = [
                    env["NAV2_SIM_PYTHON"],
                    "-u",
                    str(HERE / "eval_runner.py"),
                    "--config",
                    str(HERE / "config/vln_r2r.yaml"),
                    "--episodes",
                    env["NAV2_EVAL_EPISODES"],
                    "--scenes",
                    env["NAV2_EVAL_SCENES"],
                    "--panel",
                    str(out / "panel.json"),
                    "--socket",
                    sock,
                    "--out",
                    str(out / f"rollouts_{i}"),
                    "--shard",
                    str(i),
                    "--shards",
                    str(len(gpu_ids)),
                ]
                for name, cmd in (("model", model), ("sim", sim)):
                    gpu_env = dict(env, CUDA_VISIBLE_DEVICES=gpu.strip())
                    if name == "sim":
                        gpu_env["PYTHONPATH"] = env.get("NAV2_SIM_PYTHONPATH", "")
                        gpu_env["LD_LIBRARY_PATH"] = env.get("NAV2_SIM_LD_LIBRARY_PATH", "")
                        gpu_env.pop("LD_PRELOAD", None)
                    with (out / f"{name}-{i}.log").open("w") as log:
                        children.append(
                            subprocess.Popen(cmd, env=gpu_env, stdout=log, stderr=subprocess.STDOUT)
                        )
            deadline = time.monotonic() + 86400
            while any(p.poll() is None for p in children):
                if any(
                    p.poll() == 0 and not (out / f"rollouts_{i}/results.jsonl").is_file()
                    for i, p in enumerate(children[1::2])
                ):
                    raise RuntimeError(f"Simulator exited before creating rollouts. Logs at {out}")
                if any(p.returncode not in (None, 0) for p in children) or time.monotonic() > deadline:
                    raise RuntimeError(f"Evaluation worker failed or timed out. Logs at {out}")
                time.sleep(0.25)
            if any(p.returncode for p in children):
                raise RuntimeError(f"Evaluation worker failed. Logs at {out}")
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for p in children:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    result = score(out, panel, args.update)
    atomic_json(out / "summary.json", result)
    print("TREE4 EVAL", json.dumps(result), flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
