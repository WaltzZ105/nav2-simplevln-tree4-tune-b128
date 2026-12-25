"""Keep each cached decision as one record. Pack only inside a fixed microbatch."""

import torch
from training.tree4_labels import LabelReader, channel, order, ROWS


class Scheduled:
    def __init__(self, source, schedule):
        if len(source) != ROWS:
            raise ValueError("Cached row count differs from r2. Do not drop long or broken rows.")
        self.source = source
        self.indices = order(schedule)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        idx = int(self.indices[index])
        item = dict(self.source[max(idx, 0)])
        if item.get("channel") != channel(max(idx, 0)):
            raise ValueError(f"Dataset shuffled or substituted the encoded sample at {idx}")
        item["channel"] = channel(idx)
        return item


class TargetCollator:
    def __init__(self, pack, root):
        self.pack = pack
        self.labels = LabelReader(root)

    def __call__(self, rows):
        keys = [r["channel"] for r in rows]
        batch = self.pack(rows)
        if keys != batch.pop("channel", None) or len(keys) != len(batch["seq_lens"]):
            raise ValueError("ms-swift changed the correspondence of labels and hidden states")
        ids = [int(k.rsplit(":", 1)[-1]) for k in keys]
        if keys != [channel(i) for i in ids] or min(ids) < -1:
            raise ValueError("Bad Tree4 lookup key")
        targets = [self.labels(i) for i in ids]
        batch["nav2_targets"] = {
            k: torch.stack([torch.from_numpy(t[k]) for t in targets]) for k in targets[0]
        }
        # ms-swift rolls LM labels as part of prepare_batch. They are never fed to the model.
        batch["labels"] = torch.full_like(batch["input_ids"], -100)
        return batch
