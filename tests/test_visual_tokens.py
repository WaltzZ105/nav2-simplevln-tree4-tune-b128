"""Acceptance checks for fixed 8-sample microbatches, including short histories."""

import unittest
import torch
from visual_tokens import D, unpack, levels, grid_for, pool


class TokenGridTest(unittest.TestCase):
    def test_round_trip(self):
        # Distinct frame labels catch mixing across images, prompts and packed microbatch rows.
        for mode in ("4", "12", "near", "recent4", "48"):
            pieces, grids, expected, raw = [], [], [], []
            for i, n in enumerate([1, 4, 8, 8, 1, 4, 8, 8]):
                plan = levels(mode, n)
                grids.append(grid_for(plan))
                features = [
                    torch.full((k, D), 10 * i + j + 1, dtype=torch.bfloat16) for j, k in enumerate(plan)
                ]
                raw.append(torch.full((1200, 1536), -i - 1, dtype=torch.bfloat16))
                expected.append(torch.cat(features))
                pieces.extend([x.view(-1, 512) for x in features + [raw[-1]]])
            history, current = unpack(torch.cat(pieces), torch.cat(grids))
            self.assertEqual(len(history), len(expected))
            self.assertTrue(torch.equal(current, torch.cat(raw)))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(history, expected)))

    def test_layout(self):
        self.assertEqual(levels("recent4", 8), [12] * 4 + [48] * 4)
        self.assertEqual(levels("near", 8), [12] * 6 + [48] * 2)
        self.assertEqual(levels("near", 1), [48])
        z = torch.arange(300, dtype=torch.float32)[None, :, None].expand(1, 300, D)
        self.assertIs(pool(z, 300), z)
        self.assertTrue(
            torch.equal(
                pool(z, 12)[0, :, 0],
                torch.tensor([42, 47, 52, 57, 142, 147, 152, 157, 242, 247, 252, 257], dtype=torch.float32),
            )
        )
        # Exact shape of the unpooled current observation.
        self.assertEqual(grid_for([12, 48]).tolist(), [[1, 6, 8], [1, 12, 16], [1, 30, 40]])


if __name__ == "__main__":
    unittest.main()
