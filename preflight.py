"""Validate all training prerequisites once, before starting distributed workers."""

import json
import sys
import tuning
import os
from pathlib import Path
from settings import SMOKE, CACHE, WORK, model_id
from index_data import index_meta
from feature_store import identity, validate


def main(inspect_only=False):
    if not __debug__:
        raise RuntimeError("Python optimization disables required input assertions")
    if SMOKE and sum(index_meta()["lengths"]) * 5120 > 1_400_000_000:
        raise ValueError("Smoke index is too large")
    key = identity(model_id())
    run = Path(os.environ["NAV2_RUN"])
    if tuning.MODE:
        from training.tree4_labels import verify_root, order
        from settings import TREE, ORDER
        tuning.check_run(key, WORK, run, tuning.MODE, os.environ["NAV2_RESUME"] == "1", inspect_only)
        if os.environ.get("NAV2_SWITCH_FROM"):
            from training.resume import compatible
            source = Path(os.environ["NAV2_SWITCH_FROM"])
            if (os.environ["NAV2_RESUME"] == "1" or tuning.MODE != "full"
                    or not source.is_absolute() or source.resolve() == run.resolve()
                    or not (source / "resume.pt").is_file() or (source / "COMPLETE.json").exists()):
                raise ValueError("Select a stopped B128 run with resume.pt and a different empty output")
            compatible(json.loads((source / "config.json").read_bytes()),
                       tuning.expected_signature("full"), switch=True)
        verify_root(TREE)
        from batch_plan import verified_schedule
        verified_schedule(order(ORDER))
    if json.loads((CACHE / "ready.json").read_bytes()) != key:
        raise ValueError("Run cache verification for this index and model")
    for i, length in enumerate(index_meta()["lengths"]):
        validate(i, length, key)
    if os.environ["NAV2_EVAL"] == "1":
        from evaluate import check_sim

        check_sim()
    if inspect_only:
        print(json.dumps(dict(verified=key, output=str(run))))
        return
    run.mkdir(parents=True, exist_ok=True)
    if (run / "resume.pt").exists() != (os.environ["NAV2_RESUME"] == "1"):
        raise ValueError(f"Resume flag and existing checkpoint disagree in {run}")
    # Swift requires a dataset identifier even when MegatronSft.run supplies a dataset.
    # This record is never read by the training sampler.
    marker = (run if tuning.MODE else WORK) / "dataset.jsonl"
    marker.write_text(json.dumps({"messages": [{"role": "user", "content": "Tree4"}]}) + "\n")
    print(key["model"])


if __name__ == "__main__":
    main(sys.argv[1:] == ["--check"])
