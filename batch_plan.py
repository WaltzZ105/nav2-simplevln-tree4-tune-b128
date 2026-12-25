"""Fixed Tree4 B128 execution. The original source8 file stays byte-identical."""
import hashlib
import os
import re

BATCH = 128
SAMPLES = 2_892_312
N_STEPS = (SAMPLES + BATCH - 1) // BATCH
LAST_REAL = SAMPLES - (N_STEPS - 1) * BATCH
WARMUP = 75
POLICY = "tree4_source8_order_b128_v2"
PLAN_SHA = "d7214bd29ee3ddc2c07b5a55b742de4b3f2fe3886e9aba1f0dfd18165bcdfd89"
def execution(dp, micro):
    if type(dp) != int or type(micro) != int or min(dp, micro) < 1 or BATCH % (dp * micro):
        raise ValueError("GPU count × microbatch must divide 128 exactly. Select e.g. 1, 2, 4 or 8 GPUs.")
    return dict(dp=dp, micro=micro, accumulation=BATCH // (dp * micro), execution_policy=POLICY,
                logical_global_batch=BATCH, physical_global_batch=BATCH, steps=N_STEPS,
                extra_filler_per_step=0, last_step_valid=LAST_REAL, schedule_i64le_sha256=PLAN_SHA)


def resolve(env):
    """Read explicit visible devices; never pick a subset or change microbatch on OOM."""
    raw = env.get("CUDA_VISIBLE_DEVICES", "")
    ids = raw.split(",") if raw else []
    if len(set(ids)) != len(ids) or any(
            not re.fullmatch(r"0|[1-9][0-9]*|(?:GPU|MIG)-[a-zA-Z0-9/-]+", x) for x in ids):
        raise ValueError("Select unique GPU IDs, separated by commas, without spaces")
    dp = int(env.get("NAV2_NPROC", len(ids) or 4))
    if ids and len(ids) != dp:
        raise ValueError("NAV2_NPROC conflicts with CUDA_VISIBLE_DEVICES. Unset NAV2_NPROC.")
    return execution(dp, int(env.get("NAV2_MICRO", 2)))


# tune.sh resolves device IDs before torchrun. Evaluation subprocesses may mask GPUs.
DP = int(os.environ.get("NAV2_NPROC", 4))
MICRO = int(os.environ.get("NAV2_MICRO", 2))
EXECUTION = execution(DP, MICRO)
ACCUMULATION = EXECUTION["accumulation"]


def real_count(completed):
    if not 0 <= completed < N_STEPS:
        raise ValueError("Invalid training cursor")
    return LAST_REAL if completed == N_STEPS - 1 else BATCH


def physical_schedule(indices):
    """Preserve every real row in order, replacing only the final source padding."""
    import numpy as np
    src = np.asarray(indices)
    if (src.shape != (9039 * 320,) or src.dtype.kind != "i" or
            (src[:SAMPLES] < 0).any() or (src[SAMPLES:] != -1).any()):
        raise ValueError("Invalid Tree4 source8 padding or row order")
    result = np.full(N_STEPS * BATCH, -1, dtype="<i8")
    result[:SAMPLES] = src[:SAMPLES]
    return result


def verified_schedule(indices):
    result = physical_schedule(indices)
    if hashlib.sha256(result).hexdigest() != PLAN_SHA:
        raise ValueError("Unexpected B128 schedule. Check the original source8 file.")
    return result


if __name__ == "__main__":
    layout = resolve(os.environ)
    print(layout["dp"], layout["micro"], layout["accumulation"])
