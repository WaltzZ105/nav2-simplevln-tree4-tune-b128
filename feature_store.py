"""A shard contains only BF16 tokens used by this dataset, in row-major order."""

from collections import OrderedDict
import json
import os

import numpy as np
import torch

from settings import INDEX, CACHE, CHUNK, SCHEMA, WIDTH, atomic_json
from training.tree4_labels import sha


def identity(base):
    return dict(schema=SCHEMA, model=base, index=sha(INDEX / "ready.json"))


def files(i, root=CACHE):
    path = root / f"{i:05d}.bin"
    return path, path.with_suffix(".json")


def validate(i, length, key, deep=False, root=CACHE):
    path, receipt = files(i, root)
    meta = json.loads(receipt.read_bytes())
    if (
        meta["key"] != key
        or meta["shard"] != i
        or meta["tokens"] != length
        or path.stat().st_size != length * WIDTH * 2
        or path.stat().st_mtime_ns != meta["mtime_ns"]
        or (deep and sha(path) != meta["sha256"])
    ):
        raise ValueError(f"Wrong or damaged feature shard {i}")


def finalize(meta, key, deep=False):
    for i, length in enumerate(meta["lengths"]):
        validate(i, length, key, deep)
    atomic_json(CACHE / "ready.json", key)
    print("Verified", len(meta["lengths"]), "shards", sum(meta["lengths"]) * WIDTH * 2, "bytes")


class Store:
    def __init__(self, root=CACHE, index=INDEX):
        self.offsets = np.load(index / "offsets.npy", mmap_mode="r")
        self.root = root
        self.handles = OrderedDict()
        self.pid = None

    def close(self):
        while self.handles:
            self.handles.popitem()[1].close()

    def read(self, fid, k):
        if k not in (12, 48) or fid < 0:
            raise ValueError((fid, k))
        if os.getpid() != self.pid:
            self.close()
            self.pid = os.getpid()
        offset = int(self.offsets[fid, int(k == 48)])
        if offset < 0:
            raise KeyError((fid, k))
        i = fid // CHUNK
        handle = self.handles.pop(i, None)
        if handle is None:
            handle = files(i, self.root)[0].open("rb", buffering=0)
        self.handles[i] = handle
        if len(self.handles) > 96:
            self.handles.popitem(last=False)[1].close()
        buf = os.pread(handle.fileno(), k * WIDTH * 2, offset * WIDTH * 2)
        if len(buf) != k * WIDTH * 2:
            raise EOFError((fid, k))
        return torch.frombuffer(bytearray(buf), dtype=torch.bfloat16).reshape(k, WIDTH)
