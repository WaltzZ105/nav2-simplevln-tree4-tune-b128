"""SimpleVLN Stage 1 RGB history. All step indices are primitive, before STOP."""

from functools import lru_cache

SYSTEM = "You are a visual language navigation model."
PROMPT = (
    "Imagine you are a robot programmed for navigation tasks. "
    "You have been given a video of historical observations{} and an image of the current observation{}. "
    "Your assigned task is: '{}'. Analyze this series of images to decide your next move, "
    "which could involve turning left or right by a specific degree or moving forward a certain distance."
)


@lru_cache(maxsize=4096)
def frame_indices(tick):
    if tick < 0:
        raise ValueError("Negative frame index")
    if tick == 0:
        return (0, 0)
    past = range(tick) if tick <= 8 else [round(i * (tick - 1) / 7) for i in range(8)]
    return (*past, tick)


def messages(instruction, count):
    if not 2 <= count <= 9 or not instruction.strip() or "<image>" in instruction:
        raise ValueError("Invalid SimpleVLN observation")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": PROMPT.format("<image>" * (count - 1), "<image>", instruction)},
    ]


def prefixes(history):
    return tuple(history[:t] for t in frame_indices(len(history)))


def required(trace):
    """Use exact prefixes rather than pose, sibling order or the truncated action history."""
    nodes = {h for h, _ in trace["nodes"]}
    if len(nodes) != len(trace["nodes"]) or any(len(h) % 4 or set(h) - set("FLR") for h in nodes):
        raise ValueError(f"Bad node list for geometry {trace['i']}")
    valid = {p[:t] for p in trace["paths"] for t in range(0, len(p) + 1, 4)}
    if nodes - valid:
        raise ValueError(f"Decision missing from complete paths for geometry {trace['i']}")
    return nodes, {f for h in nodes for f in prefixes(h)} - nodes


class VisualMemory:
    """Online window from SimpleVLN eval/scripts/eval.sh, including the current RGB."""

    def __init__(self):
        self.frames = []

    def reset(self, first_rgb):
        self.frames = [first_rgb.copy()]

    def observe(self, rgb):
        if not self.frames:
            raise RuntimeError("Call reset before observe")
        self.frames.append(rgb.copy())
        if len(self.frames) > 200:
            self.frames.pop(0)

    def example(self, instruction):
        frames = [self.frames[t] for t in frame_indices(len(self.frames) - 1)]
        return {"messages": messages(instruction, len(frames)), "images": frames}
