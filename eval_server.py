"""Inference from exported NAV2 adapters using the ms-swift Qwen3.5 visual template."""

import argparse
import socket
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch
from torch import nn

from tuning import checkpoint_lora
from rgb_transport import respond
from settings import SCHEMA, model_id
from visual_tokens import pool, levels, grid_for
from training.tree4_head import Head, joint
from training.tree4_labels import POLICY, IDS, GRID_SHA, CODES


class WithLoRA(nn.Module):
    def __init__(self, base, a, b, rank=8, alpha=16):
        super().__init__()
        self.scale = alpha / rank
        if a.shape != (rank, base.in_features) or b.shape != (base.out_features, rank):
            raise ValueError("Exported LoRA shape mismatch")
        self.base = base
        self.register_buffer("a", a.float())
        self.register_buffer("b", b.float())

    def forward(self, x):
        y = self.base(x)
        return y + (nn.functional.linear(nn.functional.linear(x.float(), self.a), self.b) * self.scale).to(y.dtype)


def decode(hm, ac):
    q = int(hm[0].argmax())
    lp = joint(ac[0, q])
    if not (torch.isfinite(hm).all() and torch.isfinite(lp).all()):
        raise FloatingPointError("Invalid model prediction")
    j = int(lp.argmax())
    w = CODES[j]
    return dict(
        chosen=w,
        class_id=j,
        chunk=["SFLR".index(c) for c in w],
        query=q,
        peak=int(IDS[q]),
        peak_score=float(hm[0, q].sigmoid()),
        stop_score=float(lp.softmax(-1)[-1]),
    )


def compress_online(inputs, z):
    # Megatron's template allocates fewer placeholders at encode time. Here we
    # instead remove the surplus placeholders before native HF mRoPE indexing.
    plan = levels("recent4", len(z) - 1)
    ids = inputs["input_ids"]
    image_ids = (ids[0] == 248056).nonzero().view(len(z), 300)
    keep = torch.ones_like(ids[0], dtype=torch.bool)
    parts = []
    for i, k in enumerate(plan):
        keep[image_ids[i, k:]] = False
        parts.append(pool(z[i : i + 1], k)[0])
    inputs = {k: v[:, keep] if v.shape == ids.shape else v for k, v in inputs.items()}
    inputs["image_grid_thw"] = grid_for(plan).to(ids.device)
    return inputs, torch.cat(parts + [z[-1]])


def load(path, model_path, device):
    from transformers import AutoModel
    from swift.model import get_model_processor
    from swift.template.register import TEMPLATE_MAPPING
    from swift.template.templates.qwen import Qwen3_5Template

    class Template(Qwen3_5Template):
        def _get_position_ids(self, inputs):
            return {}  # HF AutoModel computes native multimodal position IDs.

    ck = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    if ck["signature"]["schema"] != SCHEMA or ck["signature"]["model"] != model_id(model_path):
        raise ValueError("Mismatched cache schema or base model")
    if (
        ck["policy"] != POLICY
        or ck["mapping"] != GRID_SHA
        or tuple(ck["codes"]) != CODES
        or ck["history_actions"]
        or ck["max_history_images"] != 8
        or ck["action_head"] != "4x4"
        or len(ck["targets"]) != 40 or len(set(ck["targets"])) != 40
    ):
        raise ValueError("Use a Tree4 SimpleVLN checkpoint")
    rank, alpha = checkpoint_lora(ck)
    backbone = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True)
    for name in ck["targets"]:
        parent, attr = name.rsplit(".", 1)
        setattr(
            backbone.get_submodule(parent),
            attr,
            WithLoRA(
                backbone.get_submodule(name),
                ck["adapter"][name + ".lora_A"],
                ck["adapter"][name + ".lora_B"],
                rank, alpha,
            ),
        )
    backbone.to(device).eval()
    projection = nn.Linear(2560, 2560, bias=False)
    projection.load_state_dict(ck["input_projection"])
    head = Head()
    head.load_state_dict(ck["head"])
    head.to(device).eval()
    projection.to(device).eval()
    _, processor = get_model_processor(str(model_path), load_model=False, use_hf=True, model_type="qwen3_5")
    template = Template(
        processor,
        TEMPLATE_MAPPING["qwen3_5"],
        max_length=40960,
        max_pixels=1003520,
        padding_free=False,
        enable_thinking=False,
    )
    template.set_mode("transformers")

    @torch.inference_mode()
    def predict(example):
        batch = template.data_collator([template.encode(example)])
        allowed = {"input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw"}
        inputs = {k: v.to(device) for k, v in batch.items() if k in allowed}
        visual = backbone.visual
        grid = inputs["image_grid_thw"]
        if grid.tolist() != [[1, 30, 40]] * len(example["images"]):
            raise ValueError("Evaluation resized an RGB observation")
        z = visual(inputs["pixel_values"].to(visual.dtype), grid_thw=grid).pooler_output
        inputs, features = compress_online(inputs, z.reshape(len(grid), 300, 2560))
        with patch.object(visual, "forward", lambda *a, **kw: SimpleNamespace(pooler_output=features)):
            mem = backbone(**inputs, use_cache=False).last_hidden_state
        return decode(*head(projection(mem.float()), inputs.get("attention_mask")))

    return predict


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "checkpoint", "socket"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    predict = load(args.checkpoint, args.model, args.device)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(args.socket))
        try:
            server.listen(1)
            conn, _ = server.accept()
            with conn, conn.makefile("rwb") as stream:
                respond(stream, predict)
        finally:
            args.socket.unlink(missing_ok=True)
