"""Validate a 2 + 1 update GPU probe before launching full training."""
import json
import math
from pathlib import Path
import os

from training.progress_events import parse_events
import tuning
from batch_plan import BATCH, MICRO, DP, ACCUMULATION, WARMUP


def check_events(folder):
    data = parse_events((folder / "training-events.jsonl").read_bytes())
    expected = tuning.expected_signature("probe")
    if (data["warnings"] or [s["initial_step"] for s in data["starts"]] != [0, 2]
            or any(s["signature"] != expected for s in data["starts"])
            or [m["step"] for m in data["steps"]] != [1, 2, 3]
            or [s["step"] for s in data["saved"]] != [2, 3]):
        raise ValueError("Probe must show a clean restart at step 2, then completion at 3")
    for i, m in enumerate(data["steps"]):
        if ((m["micro"], m["dp"], m["accumulation"], m["physical_global_batch"],
             m["logical_global_batch"], m["real"]) != (MICRO, DP, ACCUMULATION, BATCH, BATCH, BATCH)
                or not math.isclose(m["lora_lr"], tuning.LORA_LR * i / WARMUP, rel_tol=1e-6)
                or not math.isclose(m["head_lr"], tuning.HEAD_LR * i / WARMUP, rel_tol=1e-6)):
            raise ValueError(f"Step {i + 1} has a different batch or learning rate")
    return data["steps"]


def check_export(folder):
    import torch
    ck = torch.load(folder / "checkpoint-3/nav2.pt", mmap=True, map_location="cpu", weights_only=True)
    if (ck["signature"] != tuning.expected_signature("probe") or ck["update"] != 3
            or ck["physical_cursor"] != 3 * BATCH or ck["valid_samples"] != 3 * BATCH
            or len(set(ck["targets"])) != 40 or len(ck["adapter"]) != 80
            or tuning.checkpoint_lora(ck) != (32, 64)
            or sum(p.numel() for p in ck["adapter"].values()) != tuning.ADAPTER_PARAMS):
        raise ValueError("Exported probe does not match the training recipe")
    for name in ck["targets"]:
        a, b = ck["adapter"][name + ".lora_A"], ck["adapter"][name + ".lora_B"]
        width = 1024 if name.endswith("v_proj") else 8192
        if (a.shape != (32, 2560) or b.shape != (width, 32)
                or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
            raise ValueError(f"Invalid adapter {name}")


if __name__ == "__main__":
    folder = Path(os.environ["NAV2_RUN"])
    steps = check_events(folder)
    check_export(folder)
    print(json.dumps(dict(status="probe-passed", effective_batch=BATCH, resumed_at=2,
                          peak_gib=max(m["peak_reserved_gib"] for m in steps))))
