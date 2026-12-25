"""Pool only post-merger history features. All camera inputs are 640x480 RGB."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image
from training.memory import messages
from training.tree4_labels import LabelReader
from settings import TREE, INDEX, RGB
from training.tree4_labels import channel, ROWS
from unittest.mock import patch

SHAPES = {4: (2, 2), 12: (3, 4), 20: (4, 5), 48: (6, 8), 80: (8, 10), 300: (15, 20)}
D = 2560


def levels(name, n):
    if name == "recent4":
        return [12] * max(0, n - 4) + [48] * min(4, n)
    if name == "near":
        return [12] * max(0, n - 2) + [48] * min(2, n)
    return [int(name)] * n


def pool(z, k):
    if k == 300:
        return z
    if z.shape[1:] != (300, D):
        raise ValueError(z.shape)
    h, w = SHAPES[k]
    frames = z.reshape(-1, 15, 20, D).permute(0, 3, 1, 2).float()
    return F.adaptive_avg_pool2d(frames, (h, w)).permute(0, 2, 3, 1).reshape(-1, h * w, D).to(z.dtype)


def grid_for(plan):
    return torch.tensor([[1, h * 2, w * 2] for h, w in map(SHAPES.get, plan + [300])], dtype=torch.long)


def unpack(flat, grid):
    # Each history token is a 2560-D merger feature. Current pixels are 1200 x 1536.
    # The last grid of each sample is always 1x30x40, never used for compressed history.
    grid = grid.cpu().tolist()
    histories = []
    current = []
    offset = 0
    one = []
    for t, h, w in grid:
        assert t == 1
        if (h, w) == (30, 40):
            current.append(flat[offset : offset + 3600].reshape(1200, 1536))
            histories.append(torch.cat(one))
            one = []
            offset += 3600
        else:
            n = h * w // 4
            assert n in (4, 12, 20, 48, 80)
            one.append(flat[offset : offset + 5 * n].reshape(n, D))
            offset += 5 * n
    assert offset == len(flat) and not one and len(current) > 0
    return histories, torch.cat(current)


def install_reader(vision):
    native = vision.forward

    def cached(pixel_values, grid_thw, **kw):
        hist, raw = unpack(pixel_values, grid_thw)
        full = grid_thw.new_tensor([[1, 30, 40]] * len(hist))
        cur = native(raw, grid_thw=full, **kw).pooler_output.reshape(len(hist), 300, D)
        res = torch.cat([f for i, h in enumerate(hist) for f in (h, cur[i])])
        return res

    vision.forward = cached


class ImageList(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, j):
        with Image.open(self.paths[j]) as f:
            if f.size != (640, 480):
                raise ValueError(f.size)
            return f.convert("RGB")


class ImageBatch:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, rows):
        x = self.processor(images=rows, return_tensors="pt", do_resize=False)
        assert x["image_grid_thw"].tolist() == [[1, 30, 40]] * len(rows)
        return x["pixel_values"], x["image_grid_thw"]


class CachedRows:
    def __init__(self, template, store):
        self.template = template
        self.store = store
        self.source = LabelReader(TREE)
        self.ids = np.load(INDEX / "ids.npy", mmap_mode="r")
        self.names = np.load(INDEX / "names.npy", mmap_mode="r")

    def __len__(self):
        return ROWS

    def __getitem__(self, src):
        ids = self.ids[src]
        keys = [int(fid) for fid in ids[:8] if fid >= 0]
        if len(keys) not in (1, 4, 8) or ids[8] < 0:
            raise IndexError(f"Record {src} missing from the index")
        plan = levels("recent4", len(keys))
        current = RGB / "rgb" / self.names[ids[8]].decode()
        instruction = self.source.row(src)["instruction"]
        with Image.open(current) as f:
            im = f.convert("RGB")
        assert im.size == (640, 480)
        proc = self.template.processor.image_processor
        native = type(proc).__call__

        def cached(processor, images=None, **kwargs):
            # History slots are filled exclusively from the precomputed features.
            assert processor is proc and len(images) == len(keys) + 1
            x = native(proc, images=[images[-1]], **kwargs)
            assert x["image_grid_thw"].tolist() == [[1, 30, 40]]
            hist = [self.store.read(j, k).reshape(-1, 512) for j, k in zip(keys, plan)]
            p = x["pixel_values"]
            assert p.shape == (1200, 1536)
            x["pixel_values"] = torch.cat(hist + [p.to(torch.bfloat16).reshape(-1, 512)])
            x["image_grid_thw"] = grid_for(plan)
            return x

        # The template requires a PIL slot per prompt marker. Nothing reads history-slot pixels.
        ex = {
            "images": [im] * (len(keys) + 1),
            "messages": messages(instruction, len(keys) + 1),
            "channel": channel(src),
        }
        with patch.object(type(proc), "__call__", cached):
            x = self.template.encode(ex, return_length=True)
        assert x["input_ids"].count(248056) == 300 + sum(plan)
        assert x["pixel_values"].shape == (3600 + 5 * sum(plan), 512)
        return x
