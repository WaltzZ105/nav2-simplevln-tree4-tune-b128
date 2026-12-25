"""Extract the frozen Qwen visual merger once per unique historical RGB."""

import argparse
import fcntl
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from feature_store import files, validate, identity, finalize
from index_data import index_meta
from settings import MODEL, RGB, INDEX, CACHE, CHUNK, WIDTH, atomic_json, model_id
from training.tree4_labels import sha
from visual_tokens import ImageBatch, ImageList, pool


@torch.inference_mode()
def extract(vision, processor, meta, key, rank, world, batch, workers=2, prefetch=2):
    names = np.load(INDEX / "names.npy", mmap_mode="r")
    offsets = np.load(INDEX / "offsets.npy", mmap_mode="r")
    started = time.monotonic()
    count = 0
    pending = []
    for i in range(rank, len(meta["lengths"]), world):
        length = meta["lengths"][i]
        path, receipt = files(i)
        if receipt.exists():
            validate(i, length, key)
            continue
        pending.append(i)

    # A single worker pool for the whole pass. Never mix a partial final
    # image batch with the next shard, even on ranks with fewer shards.
    class Paths:
        def __init__(self):
            self.ids = np.concatenate([ids_for(i) for i in pending])

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, j):
            return RGB / "rgb" / names[self.ids[j]].decode()

    def ids_for(i):
        part = offsets[i * CHUNK : (i + 1) * CHUNK]
        return np.flatnonzero((part >= 0).any(axis=1)) + i * CHUNK

    def batches():
        start = 0
        for i in pending:
            stop = start + len(ids_for(i))
            for j in range(start, stop, batch):
                yield range(j, min(stop, j + batch))
            start = stop

    if not pending:
        print("No pending shards", rank)
        return
    loader = DataLoader(
        ImageList(Paths()),
        batch_sampler=batches(),
        num_workers=workers,
        multiprocessing_context="fork",
        prefetch_factor=prefetch,
        collate_fn=ImageBatch(processor),
        pin_memory=True,
    )
    stream = iter(loader)
    for i in pending:
        path, receipt = files(i)
        tmp = path.with_suffix(".partial")
        length = meta["lengths"][i]
        ids = ids_for(i)
        buf = np.empty((length, WIDTH), dtype=np.uint16)
        written = 0
        for start in range(0, len(ids), batch):
            row = ids[start : start + batch]
            pixels, grid = next(stream)
            z = vision(pixels.to("cuda", dtype=vision.dtype), grid_thw=grid.cuda()).pooler_output.reshape(
                len(row), 300, WIDTH
            )
            if z.dtype != torch.bfloat16 or not torch.isfinite(z).all():
                raise ValueError("Expected finite BF16 vision features")
            for level, k in enumerate((12, 48)):
                pos = offsets[row, level]
                use = np.flatnonzero(pos >= 0)
                if len(use):
                    emb = pool(z[use], k).contiguous().view(torch.uint16).cpu().numpy()
                    buf[pos[use, None] + np.arange(k)] = emb
                    written += k * len(use)
        if written != length:
            raise ValueError("Feature count mismatch")
        buf.tofile(tmp)
        os.replace(tmp, path)
        atomic_json(
            receipt,
            dict(key=key, shard=i, tokens=length, sha256=sha(path), mtime_ns=path.stat().st_mtime_ns),
        )
        count += len(ids)
        print(
            "rank",
            rank,
            "shard",
            i,
            "frames",
            count,
            "seconds",
            round(time.monotonic() - started, 2),
            flush=True,
        )
    if next(stream, None) is not None:
        raise ValueError("Unconsumed images")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--deep", action="store_true", help="Rehash every BF16 shard")
    parser.add_argument("--images", type=int, default=24, help="Images per frozen ViT call")
    parser.add_argument("--workers", type=int, default=2, help="CPU image-loading workers per GPU")
    parser.add_argument("--prefetch", type=int, default=2, help="Prefetched batches per loading worker")
    args = parser.parse_args()
    meta = index_meta()
    if meta["smoke"] and sum(meta["lengths"]) * WIDTH * 2 != 1336872960:
        raise ValueError("Wrong smoke cache budget")
    key = identity(model_id())
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.verify:
        finalize(meta, key, args.deep)
        return
    from transformers import AutoModel, AutoProcessor

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if int(os.environ.get("RANK", rank)) != rank or min(args.images, args.workers, args.prefetch) < 1:
        raise ValueError("Single-node extraction only")
    with (CACHE / f".{rank}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(rank)
        if torch.cuda.mem_get_info()[0] < 10 * 2**30:
            raise RuntimeError("Less than 10 GiB free for offline extraction")
        processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True).image_processor
        vision = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True).visual.eval()
        extract(vision.requires_grad_(False).cuda(), processor, meta, key, rank, world,
                args.images, args.workers, args.prefetch)


if __name__ == "__main__":
    main()
