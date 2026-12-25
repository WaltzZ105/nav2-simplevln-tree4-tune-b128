"""Install the gated evaluation archive, or validate an existing licensed R2R environment."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from evaluate import PANEL_SHA

HERE = Path(__file__).resolve().parent
REPO = "WaltzZ105/nav2-tree4-r2r-eval128-20261225"
REVISION = "ad3297742ed7e2e2e0bc8fb0c35c01e0ae20c157"
ASSETS = json.loads((HERE / "config/eval128-assets.json").read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def panel():
    src = HERE / "config/panel128.json"
    keys = json.loads(src.read_bytes())
    if sha(src) != PANEL_SHA or len(keys) != 128 or len(set(map(tuple, keys))) != 128:
        raise ValueError("Evaluation panel mismatch")
    return keys


def subset(path):
    wanted = set(map(tuple, panel()))
    with gzip.open(path, "rt", encoding="utf8") as inp:
        data = json.load(inp)
    selected, keys, records = [], set(), []
    for e in data["episodes"]:
        scene = Path(e["scene_id"]).parent.name
        key = scene, str(e["episode_id"])
        if key not in wanted:
            continue
        if key in keys or e["scene_id"] != f"mp3d/{scene}/{scene}.glb":
            raise ValueError(f"Duplicate or nonstandard scene for {key}")
        keys.add(key)
        selected.append(e)
        records.append([*key, e["start_position"], e["start_rotation"], e["goals"],
                        e["instruction"]["instruction_text"], e["info"]["geodesic_distance"]])
    if keys != wanted:
        raise ValueError(f"Missing {len(wanted - keys)} panel episodes")
    buf = json.dumps(sorted(records), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    if hashlib.sha256(buf).hexdigest() != ASSETS["episode_sha256"]:
        raise ValueError("Start, goal, instruction or reference distance differs from the fixed benchmark")
    data["episodes"] = selected
    return data


def verify(episodes, scenes):
    data = subset(episodes)
    for rel, expected in ASSETS["files"].items():
        if not rel.startswith("mp3d/"):
            continue
        p = scenes / rel
        if not p.is_file() or p.stat().st_size != expected["size"] or sha(p) != expected["sha256"]:
            raise ValueError(f"Missing or different Habitat asset {p}")
    return data


def extract(archive, root):
    if archive.stat().st_size != ASSETS["size"] or sha(archive) != ASSETS["oid"]:
        raise ValueError("dev128.tar byte count or SHA-256 mismatch")
    expected = set(ASSETS["files"]) | {"manifest.json"}
    with tarfile.open(archive, "r:") as tar:
        for m in tar:
            if m.name not in expected or not m.isreg():
                raise ValueError("Unexpected, duplicate or non-file archive member")
            expected.remove(m.name)
            dest = root / m.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
            item = ASSETS["files"].get(m.name)
            if item and (dest.stat().st_size != item["size"] or sha(dest) != item["sha256"]):
                raise ValueError(f"Damaged member {m.name}")
    if expected:
        raise ValueError(f"Incomplete archive: {expected}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path, help="New private directory, also used as NAV2_EVAL_SCENES")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path)
    source.add_argument("--episodes", type=Path)
    p.add_argument("--scenes", type=Path, help="Existing licensed root containing mp3d/")
    a = p.parse_args()
    if bool(a.episodes) != bool(a.scenes):
        p.error("--episodes and --scenes go together")
    os.umask(0o077)
    dest = a.dest.resolve()
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            root = Path(td) / "panel"
            root.mkdir()
            if a.episodes:
                data = verify(a.episodes, a.scenes)
                with gzip.open(root / "val_unseen.json.gz", "wt") as out:
                    json.dump(data, out)
                (root / "mp3d").symlink_to((a.scenes / "mp3d").resolve(), target_is_directory=True)
            else:
                if not a.archive:
                    from huggingface_hub import hf_hub_download
                    a.archive = Path(hf_hub_download(REPO, "dev128.tar", repo_type="dataset",
                                                    token=True, revision=REVISION, cache_dir=str(Path(td) / "hf")))
                extract(a.archive, root)
            verify(root / "val_unseen.json.gz", root)
            root.rename(dest)
    verify(dest / "val_unseen.json.gz", dest)
    print("128 episodes and 4 Habitat scenes verified at", dest)


if __name__ == "__main__":
    main()
