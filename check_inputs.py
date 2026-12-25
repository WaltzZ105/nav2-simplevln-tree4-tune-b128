"""CPU check against real r2 labels and the installed SimpleVLN and Qwen templates."""

import os
from batch_plan import BATCH, LAST_REAL, verified_schedule
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from index_data import check_upstream, expected, index_meta
from settings import RGB, MODEL, ORDER, TREE, INDEX
from training.tree4_labels import order, LabelReader, channel
from training.tree4_batch import Scheduled
from visual_tokens import CachedRows
from eval_server import compress_online


class Zeros:
    """Only used to compare prompt encodings. No weights and no cache required."""

    def read(self, fid, k):
        return torch.zeros(k, 2560, dtype=torch.bfloat16)


def check():
    from swift.model import get_model_processor
    from swift.template.register import TEMPLATE_MAPPING
    from swift.template.templates.qwen import Qwen3_5Template

    check_upstream(Path(os.environ["SIMPLEVLN_ROOT"]))
    index_meta()
    data = LabelReader(TREE)
    ids = np.load(INDEX / "ids.npy", mmap_mode="r")
    names = np.load(INDEX / "names.npy", mmap_mode="r")
    seq = verified_schedule(order(ORDER))
    probes = {}
    for i in np.unique(np.r_[0, seq[:3 * BATCH], seq[-BATCH:]]):
        if i < 0:
            continue
        i = int(i)
        row = expected(data, i)
        paths = [str(RGB / "rgb" / names[t].decode()) for t in ids[i] if t >= 0]
        if row["images"] != paths:
            raise ValueError(f"Image mismatch at {i}")
        probes[len(paths)] = i
    assert set(probes) == {2, 5, 9}
    tail = [data(int(i)) for i in seq[-BATCH:]]
    assert sum(int(y["real"]) for y in tail) == LAST_REAL
    assert all(y["real"] or not y["mask"].any() for y in tail)
    print("PASS: historical prefixes, current images, 24 real + 104 masked", flush=True)

    _, processor = get_model_processor(str(MODEL), load_model=False, use_hf=True, model_type="qwen3_5")

    class Template(Qwen3_5Template):
        def _get_position_ids(self, inputs):
            return {}

    template = Template(
        processor,
        TEMPLATE_MAPPING["qwen3_5"],
        max_length=40960,
        max_pixels=1003520,
        padding_free=False,
        enable_thinking=False,
    )
    rows = CachedRows(template, Zeros())
    scheduled = Scheduled(rows, ORDER)
    for n, i in sorted(probes.items()):
        row = expected(data, i)
        images = []
        for f in row["images"]:
            with Image.open(f) as im:
                images.append(im.convert("RGB"))
        template.set_mode("train")
        template.use_megatron = True
        train = rows[i]
        template.set_mode("transformers")
        template.use_megatron = False
        batch = template.data_collator([template.encode(dict(images=images, messages=row["messages"]))])
        online, _ = compress_online(
            {k: v for k, v in batch.items() if torch.is_tensor(v)}, torch.zeros(n, 300, 2560)
        )
        assert online["input_ids"][0].tolist() == train["input_ids"], (
            online["input_ids"][0].tolist()[-22:],
            train["input_ids"][-22:],
        )
        assert torch.equal(train["image_grid_thw"], online["image_grid_thw"])
        current = train["pixel_values"][-3600:].view(1200, 1536)
        assert torch.equal(current, batch["pixel_values"][-1200:].to(torch.bfloat16))
        if "mm_token_type_ids" in online:
            assert torch.equal(online["mm_token_type_ids"][0] == 1, online["input_ids"][0] == 248056)
        print("PASS: prompt and grids", n, "images", len(train["input_ids"]), "tokens", flush=True)
    assert scheduled[-1]["channel"] == channel(-1)
    assert scheduled[0]["channel"] == channel(int(seq[0]))


if __name__ == "__main__":
    check()
