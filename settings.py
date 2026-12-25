"""Paths shared by the unpacked HF snapshot and the original training data."""

from batch_plan import BATCH, N_STEPS
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("NAV2_DATA", "data")).resolve()
TREE = DATA / "nav2-tree4-20261220-r2"
RGB = DATA / "nav2-simplevln-tree4-prep-1220" / "observations"
ORDER = DATA / "nav2-tree4-q512-b320-1220" / "runs/mild/batches_source8.npy"
MODEL = Path(os.environ.get("NAV2_MODEL", "model")).resolve()
WORK = Path(os.environ.get("NAV2_WORK", "work")).resolve()
SMOKE = os.environ.get("NAV2_SMOKE", "0") == "1"
WORK = WORK / ("smoke" if SMOKE else "full")
CACHE = WORK / "features"
INDEX = WORK / "index"
OUTPUT = Path(os.environ.get("NAV2_RUN", WORK / "run")).resolve()
CHUNK = 1024
WIDTH = 2560
SCHEMA = "tree4-r2-q512-simplevln-r4-48-12-bf16-v1"



def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def model_id(model=MODEL):
    """Bind every feature shard and checkpoint to the local visual backbone."""
    from training.tree4_labels import sha

    configs = ["config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"]
    index = model / "model.safetensors.index.json"
    files = (
        sorted(set(json.loads(index.read_bytes())["weight_map"].values()))
        if index.exists()
        else ["model.safetensors"]
    )
    if not files:
        raise ValueError("Empty base model")
    h = hashlib.sha256()
    for name in configs + files:
        h.update(name.encode())
        h.update(sha(model / name).encode())
    return h.hexdigest()
