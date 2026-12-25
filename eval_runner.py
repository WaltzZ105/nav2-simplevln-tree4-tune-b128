"""Habitat 0.2.4 runner. Commit the entire legal chunk before another inference."""

import argparse
from rgb_transport import DecisionStream
import json
from pathlib import Path
import socket
import time

import habitat
from habitat.config import read_write
import numpy as np
from PIL import Image
import measures
from training.tree4_labels import CODES, IDS


def run(args):
    config = habitat.get_config(str(args.config))
    with read_write(config):
        config.habitat.dataset.split = "val_unseen"
        config.habitat.dataset.data_path = str(args.episodes)
        config.habitat.dataset.scenes_dir = str(args.scenes)
        config.habitat.environment.iterator_options.shuffle = False
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = 0
        del config.habitat.simulator.agents.main_agent.sim_sensors["depth_sensor"]
    camera = config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor
    if (
        (camera.hfov, camera.width, camera.height) != (90, 640, 480)
        or config.habitat.simulator.turn_angle != 15
        or config.habitat.simulator.forward_step_size != 0.25
    ):
        raise ValueError("Incompatible HFOV or motion parameters")
    env = habitat.Env(config=config)
    keys = {tuple(map(str, key)) for key in json.loads(args.panel.read_text())}
    if not keys or len(keys) < args.shards:
        raise ValueError("Need at least one episode per worker")
    episodes = [
        e
        for e in sorted(env.episodes, key=lambda e: e.scene_id)
        if (Path(e.scene_id).parent.name, str(e.episode_id)) in keys
    ]
    if len(episodes) != len(keys):
        raise ValueError("Episode IDs differ from the selected evaluation panel")
    episodes = episodes[args.shard :: args.shards]
    env.current_episode = episodes[0]
    env.reset()
    distance = env.get_metrics()["distance_to_goal"]
    env.step(0)
    assert env.episode_over and bool(env.get_metrics()["success"]) == (distance < 3.0)
    for _ in range(600):
        if args.socket.is_socket():
            break
        time.sleep(1)
    else:
        raise TimeoutError("Model did not expose its socket")
    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(str(args.socket))
        with client.makefile("rwb") as stream, (args.out / "results.jsonl").open("x") as results, (
            args.out / "decisions.jsonl"
        ).open("x") as trace:
            wire = DecisionStream(stream)
            for episode in episodes:
                scene = Path(episode.scene_id).parent.name
                key = [scene, str(episode.episode_id)]
                env.current_episode = episode
                observation = env.reset()
                wire.reset(observation["rgb"])
                steps = 0
                collisions = 0
                first_entry = 0 if env.get_metrics()["distance_to_goal"] < 3 else None
                tick = 0
                stopped = False
                blocked = 0
                turns = 0
                while steps < 300 and not stopped:
                    start = time.monotonic()
                    rgb = np.asarray(observation["rgb"])
                    assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
                    if not rgb.any():
                        with (args.out / "black.jsonl").open("a") as audit:
                            print(
                                json.dumps(dict(scene=scene, episode_id=key[1], step=steps, tick=tick)),
                                file=audit,
                            )
                        Image.fromarray(rgb).save(args.out / f"black-{scene}-{key[1]}-{tick}.png")
                    answer = wire.ask(episode.instruction.instruction_text)
                    chunk = answer["chunk"]
                    assert answer["peak"] == int(IDS[answer["query"]])
                    assert CODES[answer["class_id"]] == answer["chosen"]
                    assert chunk == ["SFLR".index(c) for c in answer["chosen"]]
                    latency = time.monotonic() - start
                    executed = []
                    for action in chunk:
                        if steps >= 300:
                            break
                        position = env.sim.get_agent_state().position.copy() if action == 1 else None
                        observation = env.step(action)
                        if position is not None:
                            collisions += int(env.sim.previous_step_collided)
                            blocked += int(
                                np.linalg.norm(env.sim.get_agent_state().position - position) < 1e-4
                            )
                        turns += int(action in (2, 3))
                        steps += 1
                        if action != 0:
                            wire.observe(observation["rgb"])
                        executed.append(action)
                        if first_entry is None and env.get_metrics()["distance_to_goal"] < 3:
                            first_entry = steps
                        if action == 0:
                            stopped = True
                            break
                        if env.episode_over:
                            raise RuntimeError("Unexpected Habitat termination before learned STOP")
                    info = dict(
                        scene=scene,
                        episode_id=key[1],
                        tick=tick,
                        executed=executed,
                        latency_s=latency,
                        **answer,
                    )
                    trace.write(json.dumps(info) + "\n")
                    tick += 1
                metrics = env.get_metrics()
                row = dict(
                    scene=scene,
                    episode_id=key[1],
                    success=float(metrics["success"]),
                    spl=float(metrics["spl"]),
                    oracle_success=float(metrics["oracle_success"]),
                    distance_to_goal=float(metrics["distance_to_goal"]),
                    steps=steps,
                    stopped=stopped,
                    truncated=not stopped,
                    model_calls=tick,
                    max_chunk=4,
                    max_move=4,
                    first_entry=first_entry,
                    collisions=collisions,
                    blocked_forward_steps=blocked,
                    turns=turns,
                )
                results.write(json.dumps(row) + "\n")
                results.flush()
                trace.flush()
                print("EPISODE", json.dumps(row), flush=True)
                stream.write((json.dumps(dict(finish=True, environment=args.shard)) + "\n").encode())
                stream.flush()
            stream.write(b'{"close":true}\n')
            stream.flush()
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "episodes", "scenes", "panel", "socket", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    run(p.parse_args())
