"""Local socket protocol. Only new RGB frames and the instruction cross the socket."""

import json
import numpy as np
from PIL import Image
from training.memory import VisualMemory


class DecisionStream:
    def __init__(self, stream):
        self.stream = stream

    def reset(self, first):
        self.first = True
        self.pending = []
        self.observe(first)

    def observe(self, rgb):
        rgb = np.asarray(rgb)
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError("Invalid RGB camera")
        self.pending.append(rgb.tobytes())

    def ask(self, instruction):
        n = len(self.pending)
        if n != (1 if self.first else 4):
            raise ValueError("Missing primitive RGB frame before decision")
        row = dict(reset=self.first, count=n, instruction=instruction)
        self.stream.write((json.dumps(row) + "\n").encode())
        for buf in self.pending:
            self.stream.write(buf)
        self.stream.flush()
        self.pending.clear()
        self.first = False
        return json.loads(self.stream.readline())


def respond(stream, predict):
    memory = VisualMemory()
    for line in stream:
        req = json.loads(line)
        if req.get("close"):
            break
        if req.get("finish"):
            memory = VisualMemory()
            continue
        if set(req) != {"instruction", "reset", "count"} or req["count"] != (1 if req["reset"] else 4):
            raise ValueError("Invalid RGB request")
        for _ in range(req["count"]):
            raw = stream.read(640 * 480 * 3)
            if len(raw) != 640 * 480 * 3:
                raise EOFError("Truncated RGB frame")
            image = Image.frombytes("RGB", (640, 480), raw)
            if req["reset"]:
                memory.reset(image)
            else:
                memory.observe(image)
        example = memory.example(req["instruction"])
        reply = dict(predict(example), num_images=len(example["images"]))
        stream.write((json.dumps(reply, allow_nan=False) + "\n").encode())
        stream.flush()
