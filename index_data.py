"""Build a portable prefix index. The only cache keys are immutable image identities."""

import importlib
import json
import sys
from pathlib import Path

import hashlib
import os
import re
import numpy as np
from functools import lru_cache
from training.tree4_labels import order, LabelReader, POLICY


def image_path(output, i, h):
    # No raw action string in path or prompt. Never merge sibling histories with equal poses.
    key = hashlib.sha256(h.encode("ascii")).hexdigest()[:32]
    return output / "rgb" / f"g{i:05d}" / (key + ".jpg")


from training.memory import frame_indices, messages, prefixes
from training.tree4_labels import ROWS, channel, sha, verify_root

UPSTREAM = {
    "DataProcess/tool/convert_vln.py": "71631188bdf50a56d0c9c00d06dcdf129dd72c46c6bccb1e85a8295193e8bd0c",
    "DataProcess/tool/convert_common.py": "1aa02e4dc571206db99f6d99d33b3a9e3ea34d9ffdca848e225c891c43a6eccb",
    "sft/cache/fast_cache_dataset.py": "24a621a5e7b67db48266bcf9405ac0c03ea1029bf94788219e19d91bfe967d08",
}


def check_upstream(source):
    for path, expected in UPSTREAM.items():
        if sha(source / path) != expected:
            raise ValueError(f"Unexpected SimpleVLN source revision for {path}")
    sys.path.insert(0, str(source / "DataProcess/tool"))
    official = importlib.import_module("convert_vln")
    for tick in range(513):
        frames = official.normalize_pair(official.sample_history_plus_current(list(range(tick + 1))))
        msg = messages("probe", len(frames))
        if (
            tuple(frames) != frame_indices(tick)
            or msg[0]["content"] != official.SYSTEM_PROMPT
            or msg[1]["content"] != official.build_vln_prompt("probe", len(frames))
        ):
            raise ValueError("Visual memory disagrees with SimpleVLN")
    return official


def row_input(row, traces, output, idx):
    i, j = row["geometry_id"], row["node_id"]
    trace = traces[i]
    h = trace["nodes"][j][0]
    if (
        row["instruction_index"] not in trace["episodes"]
        or row["tick"] != len(h)
        or row["labels_ref"]["member"] != f"g{i:05d}/n{j:04d}.npz"
        or row["history_action_ids"] != ["SFLR".index(c) for c in h[-16:]]
    ):
        raise ValueError(f"Wrong branch or instruction at r2 row {idx}")
    images = [str(image_path(output, i, f)) for f in prefixes(h)]
    # Whitelist only visual inputs and the original instruction. channel is popped before forward.
    return dict(messages=messages(row["instruction"], len(images)), images=images, channel=channel(idx))


from settings import TREE, RGB, ORDER, INDEX, SMOKE, CHUNK, SCHEMA, atomic_json


# Each node has one, four or eight past observations, plus the live view.
# The final column always holds the current image, even for short histories.
def allocate(names, usage, table, idx, paths):
    if len(paths) not in (2, 5, 9):
        raise ValueError(f"Unexpected frame count at {idx}")
    for pos, name in enumerate(paths):
        fid = names.get(name)
        if fid is None:
            if not re.fullmatch(r"g[0-9]{5}/[0-9a-f]{32}\.jpg", name):
                raise ValueError(f"Invalid image name at {idx}")
            fid = len(names)
            names[name] = fid
            usage.append(0)
        if pos == len(paths) - 1:
            table[idx, 8] = fid
        else:
            table[idx, pos] = fid
            usage[fid] |= 1 if pos < len(paths) - 5 else 2


def layout(usage, block=CHUNK):
    """Token offsets relative to each shard. A view may need both precisions."""
    flags = np.asarray(usage, dtype=np.uint8)[:, None] & np.array([1, 2], dtype=np.uint8)
    sizes = np.where(flags, [12, 48], 0).astype(np.int32)
    offsets = np.full_like(sizes, -1)
    lengths = []
    for i in range(0, len(usage), block):
        s = sizes[i : i + block]
        end = s.cumsum(dtype=np.int64).reshape(s.shape)
        offsets[i : i + block] = np.where(s, end - s, -1)
        lengths.append(int(end[-1, -1]))
    return offsets, lengths


@lru_cache(maxsize=12)
def traces(archive):
    f = (TREE / archive).with_name("traces.json")
    return {tr["i"]: tr for tr in json.loads(f.read_bytes())}


def expected(reader, idx):
    row = reader.row(idx)
    return row_input(row, traces(row["archive"]), RGB, idx)


def generate():
    schedule = order(ORDER)
    reader = LabelReader(TREE)
    if SMOKE:
        # The first three full updates, all distinct tail rows and the padding substitute.
        used = np.unique(np.r_[0, schedule[:960], schedule[-320:]])
        for i in used:
            if i >= 0:
                yield int(i), expected(reader, int(i))
        return
    dest = RGB.parent / "cache/tree4.jsonl"
    receipt = json.loads(dest.with_suffix(".receipt.json").read_bytes())
    if (
        receipt["rows"] != ROWS
        or receipt["policy"] != POLICY
        or Path(receipt["frames"]) != RGB
        or Path(receipt["data"]) != TREE
        or receipt["verified"] != sha(RGB / "verified.json")
        or receipt["sha256"] != sha(dest)
    ):
        raise ValueError("Stale JSONL or wrong paths. Re-run unpack.py in the final directory.")
    for s in reader.sources:
        for key, sig in [("manifest", "sha256"), ("offsets", "offsets_sha256")]:
            if sha(TREE / "indexes" / Path(s[key]).name) != s[sig]:
                raise ValueError(f"Invalid {key}")
    with dest.open("rb") as f:
        for idx, raw in enumerate(f):
            row = json.loads(raw)
            if idx % 8192 == 0 or idx == ROWS - 1:
                if row != expected(reader, idx):
                    raise ValueError(f"Wrong source at row {idx}")
            yield idx, row


def index_meta():
    meta = json.loads((INDEX / "ready.json").read_bytes())
    if (
        meta["schema"] != SCHEMA
        or meta["smoke"] != SMOKE
        or meta["source"] != sha(RGB / "verified.json")
        or meta["schedule"] != sha(ORDER)
        or meta["block"] != CHUNK
    ):
        raise ValueError("Index generated from different data")
    for name in ("ids", "names", "offsets"):
        if sha(INDEX / (name + ".npy")) != meta["files"][name]:
            raise ValueError(f"Invalid index file {name}")
    return meta


def main():
    import fcntl

    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if os.environ.get("SIMPLEVLN_ROOT"):
        check_upstream(Path(os.environ["SIMPLEVLN_ROOT"]))
    verify_root(TREE)
    order(ORDER)
    INDEX.mkdir(parents=True, exist_ok=True)
    with (INDEX / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (INDEX / "ready.json").is_file():
            print("Verified existing index", index_meta()["rows"])
            return
        table = np.full((ROWS, 9), -1, dtype=np.int32)
        names, usage = {}, []
        prefix = str(RGB / "rgb") + "/"
        count = 0
        for i, row in generate():
            if row["channel"] != channel(i) or not all(s.startswith(prefix) for s in row["images"]):
                raise ValueError(f"Wrong index at row {i}")
            allocate(names, usage, table, i, [s[len(prefix) :] for s in row["images"]])
            count += 1
            if count % 200000 == 0:
                print("Indexed", count, flush=True)
        offsets, lengths = layout(usage)
        n_hist = sum(bool(x) for x in usage)
        if not SMOKE and (count, len(names), n_hist) != (ROWS, 3960505, 3405525):
            raise ValueError((count, len(names), n_hist))
        files = {}
        for name, arr in [
            ("ids", table),
            ("names", np.fromiter(names, dtype="S43", count=len(names))),
            ("offsets", offsets),
        ]:
            dest = INDEX / (name + ".npy")
            np.save(dest, arr, allow_pickle=False)
            files[name] = sha(dest)
        meta = dict(
            schema=SCHEMA,
            files=files,
            rows=count,
            images=len(names),
            histories=n_hist,
            lengths=lengths,
            block=CHUNK,
            smoke=SMOKE,
            source=sha(RGB / "verified.json"),
            schedule=sha(ORDER),
        )
        atomic_json(INDEX / "ready.json", meta)
        print("Index ready", count, len(names), n_hist, "feature bytes", sum(lengths) * 2560 * 2)


if __name__ == "__main__":
    main()
