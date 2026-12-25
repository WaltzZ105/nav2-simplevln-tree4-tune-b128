"""Best-effort, single-write training telemetry and a stdlib-only restart-aware parser."""
import datetime
import json
import os
from pathlib import Path
import time

SCHEMA = "nav2-training-events-v1"
ATTEMPT_ID = os.environ.get("NAV2_ATTEMPT_ID") or f"{os.getpid()}-{time.time_ns()}"


def _warn(error):
    try:
        os.write(2, (f"WARNING: training telemetry failed: {type(error).__name__}: {error}\n").encode())
    except Exception:
        pass


def emit_stdout(line):
    """A leading newline separates the event from an unfinished tqdm display."""
    try:
        data = ("\n" + line + "\n").encode("utf-8")
        if os.write(1, data) != len(data):
            raise OSError("Partial stdout telemetry write")
    except Exception as error:
        _warn(error)


def emit_event(work, event, fields):
    """Call on rank zero only. Neither output channel can terminate training."""
    try:
        if event == "step":
            line = "TREE4 STEP " + json.dumps(fields["metrics"], allow_nan=False)
        elif event == "start":
            line = (f"TREE4 START {fields['signature']} step {fields['initial_step']} "
                    f"cursor {fields['logical_cursor']} physical_cursor {fields['physical_cursor']} until {fields['until']}")
        elif event == "saved":
            line = f"TREE4 SAVED {fields['step']}"
        else:
            raise ValueError(f"Unknown training event: {event}")
        emit_stdout(line)
    except Exception as error:
        _warn(error)
    handle = None
    try:
        value = dict(fields, schema=SCHEMA, event=event, attempt_id=ATTEMPT_ID,
                     timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        data = (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
        handle = os.open(Path(work) / "training-events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o600)
        if os.write(handle, data) != len(data):
            raise OSError("Partial JSONL telemetry write")
    except Exception as error:
        _warn(error)
    finally:
        if handle is not None:
            try:
                os.close(handle)
            except Exception as error:
                _warn(error)


def write_latest_checkpoint(work, fields):
    """Atomic display metadata; the actual resume/checkpoint remains authoritative."""
    handle = None
    try:
        path = Path(work) / "LATEST_CHECKPOINT.json"
        temporary = path.with_suffix(".json.partial")
        value = dict(fields, schema="nav2-latest-checkpoint-v1",
                     timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        data = (json.dumps(value, allow_nan=False) + "\n").encode("utf-8")
        handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC, 0o600)
        if os.write(handle, data) != len(data):
            raise OSError("Partial latest-checkpoint telemetry write")
        os.close(handle)
        handle = None
        os.replace(temporary, path)
    except Exception as error:
        _warn(error)
    finally:
        if handle is not None:
            try:
                os.close(handle)
            except Exception as error:
                _warn(error)


def parse_events(text, initial_steps=()):
    """Fuse complete JSONL lines, optionally seeded with parsed legacy metrics.

    A start at K discards all previous steps/saves above K. Later step events
    replace equal step numbers. Truncated or malformed telemetry is reported,
    never raised; callers independently validate checkpoint/completion identity.
    """
    rows = {int(row["step"]): dict(row) for row in initial_steps}
    starts, saved, warnings = [], {}, []
    cold = None
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        if not line.endswith("\n"):
            warnings.append(f"Ignoring unterminated event line {number}")
            continue
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if event.get("schema") != SCHEMA:
                raise ValueError("Unexpected event schema")
            kind = event["event"]
            if kind == "start":
                step = event["initial_step"]
                if type(step) is not int or step < 0 or not isinstance(event.get("signature"), dict):
                    raise ValueError("Invalid start event")
                rows = {key: value for key, value in rows.items() if key <= step}
                saved = {key: value for key, value in saved.items() if key <= step}
                starts.append(event)
                cold = step + 1
            elif kind == "step":
                metrics = event["metrics"]
                step = event["step"]
                if type(step) is not int or step < 1 or not isinstance(metrics, dict) or metrics.get("step") != step:
                    raise ValueError("Invalid step event")
                rows[step] = dict(metrics, cold_process_first_step=(step == cold))
            elif kind == "saved":
                step = event["step"]
                if type(step) is not int or step < 1:
                    raise ValueError("Invalid saved event")
                saved[step] = event
            else:
                raise ValueError("Unexpected event kind")
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            warnings.append(f"Ignoring event line {number}: {type(error).__name__}: {error}")
    return dict(steps=[rows[key] for key in sorted(rows)], starts=starts,
                saved=[saved[key] for key in sorted(saved)], warnings=warnings)
