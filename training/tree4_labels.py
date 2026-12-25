"""Original 90-degree r2 TAR labels and immutable Q512 mapping."""

import hashlib
import io
import itertools
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

VERSION = "tree4_90deg_stride4_r2"
POLICY = VERSION + "_q512_simplevln_rgb8_v1"
GRID_SHA = "dfc6b227ceab40ea006080da3dd59b93115788eb172c30303569a7060f3e5275"
DATA_SHA = "9b0abc226d64d98675c826bd945987f392866a2f6b2096788414086c60e18c5c"
PORTABLE_SHA = "4c935235598233c0c64e3489200680a4e31f1e5213e12fddc7abfc0d77ebec0a"
ORDER_SHA = "805fe81395ccbbdf22993c2e809e6832b23d521aabe8fa17f1e34bc7b84bf5c7"
ROWS = 2892312
CODES = tuple(
    "".join(w)
    for w in itertools.product("FLRS", repeat=4)
    if all(w[j] == "S" for j in range(1, 4) if "S" in w[:j])
)
DIGITS = np.array([["FLRS".index(c) for c in w] for w in CODES])
BASIS = np.eye(4, dtype=np.float32)[DIGITS].reshape(121, 16)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


grid = Path(__file__).with_name("query_ids_512.npy")
if sha(grid) != GRID_SHA:
    raise ValueError("Wrong Q512 grid")
IDS = np.load(grid, allow_pickle=False)


def verify_root(root):
    root = Path(root).resolve()
    protocol = root / "reader_protocol.json"
    ready = json.loads((root / "READY.json").read_bytes())
    protocol_hash = sha(protocol)
    if (
        not ready["complete"]
        or ready["version"] != VERSION
        or protocol_hash not in {DATA_SHA, PORTABLE_SHA}
        or ready["protocol_sha256"] != protocol_hash
        or sha(root / "grid/query_ids_512.npy") != GRID_SHA
        or tuple(json.loads((root / "dataset_release.json").read_bytes())["action_classes"]) != CODES
    ):
        raise ValueError("Incompatible Tree4 dataset")
    return json.loads(protocol.read_bytes())["train_sources"]


def read_ref(handle, ref):
    handle.seek(ref["offset"])
    buf = handle.read(ref["size"])
    if len(buf) != ref["size"]:
        raise EOFError(ref["member"])
    return buf


def decode_npz(buf):
    with np.load(io.BytesIO(buf), allow_pickle=False) as lab:
        full = lab["heatmap_target"].reshape(1147).astype("f")
        keep = lab["action_loss_mask"].reshape(1147).astype(bool)
        heat = full[IDS]
        mask = keep[IDS]
        if (
            not np.array_equal(keep, full > 0.30)
            or mask.sum() != keep.sum()
            or heat.max() != 1
            or heat.min() < 0
        ):
            raise ValueError("Invalid heat or Q512 omitted a supervised cell")
        dist = lab["action_class_distribution"].reshape(1147, 121)[IDS[mask]].astype("f")
    action = np.zeros((512, 4, 4), "f")
    action[mask] = (dist @ BASIS).reshape(-1, 4, 4)
    if (dist < 0).any() or not np.allclose(action[mask].sum(-1), 1, atol=1e-4):
        raise ValueError("Invalid branch mixture")
    return dict(heat=heat, mask=mask, action=action)


class LabelReader:
    """Each worker opens its own handles. channel IDs refer to original, unshuffled rows."""

    def __init__(self, root):
        self.root = Path(root)
        self.sources = verify_root(root)
        self.ends = np.cumsum([s["count"] for s in self.sources])
        self.pid = None
        self.handles = OrderedDict()

    def handle(self, path):
        if os.getpid() != self.pid:
            for f in self.handles.values():
                f.close()
            self.handles.clear()
            self.pid = os.getpid()
            self.offsets = [
                np.load(self.root / "indexes" / Path(s["offsets"]).name, mmap_mode="r")
                for s in self.sources
            ]
        f = self.handles.pop(path, None)
        if f is None:
            f = open(path, "rb")
        self.handles[path] = f
        if len(self.handles) > 48:
            self.handles.popitem(last=False)[1].close()
        return f

    def row(self, idx):
        if not 0 <= idx < self.ends[-1]:
            raise IndexError(idx)
        si = int(self.ends.searchsorted(idx, side="right"))
        local = idx - (self.ends[si - 1] if si else 0)
        f = self.handle(self.root / "indexes" / Path(self.sources[si]["manifest"]).name)
        f.seek(int(self.offsets[si][local]))
        return json.loads(f.readline())

    def __call__(self, idx):
        row = self.row(max(idx, 0))
        ref = row["labels_ref"]
        if ref["member"] != "g%05d/n%04d.npz" % (row["geometry_id"], row["node_id"]):
            raise ValueError("Unexpected r2 label member")
        result = decode_npz(read_ref(self.handle(self.root / row["archive"]), ref))
        if idx < 0:
            result["mask"].fill(False)
        result["real"] = np.array(idx >= 0)
        return result


def order(path):
    if sha(path) != ORDER_SHA:
        raise ValueError("Expected the validated source8 order, including the original first 200 updates")
    seq = np.load(path, mmap_mode="r")
    if seq.shape != (9039, 320) or (seq.ravel()[:ROWS] < 0).any() or not (seq.ravel()[ROWS:] == -1).all():
        raise ValueError("Invalid fixed-batch schedule")
    return seq.reshape(-1)


def channel(idx):
    return f"{POLICY}:{idx}"
