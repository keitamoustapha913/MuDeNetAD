import unittest

import numpy as np
import torch

from normal_parts.scene_extent import describe, examples, fit, geometry
from normal_parts.scene_extent_results import extend


class SceneExtent(unittest.TestCase):
    def test_learn_scale_and_distinguish_local_loss(self):
        images = np.zeros((12, 24, 40, 3), dtype="f")
        for x in [5, 31]:
            images[:, 9:15, x : x + 4, 0] = 1
        self.assertIsNone(geometry(images * 0))
        level, coords, mass = geometry(images)
        masks = images[..., 0] > level
        x, y = examples(masks, coords, mass, 42)
        state = torch.get_rng_state()
        predict = fit(x, y, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        pts = coords[masks[0]]
        values = predict(
            np.stack([describe(p, mass) for p in (pts, pts[pts[:, 1] > 0], pts * 0.4)])
        )
        self.assertLess(max(values[:2]), 0)
        self.assertGreater(values[2], 0)

    def test_full_frame_and_guard_are_independent_of_truth(self):
        prev = [0, 60]
        base = {"a": (5, [[0, 0], prev]), "b": (0, [[0, 0], [0, 10]])}
        data = {
            "limits": [0.6, 0, 0.1],
            "images": {"a": [5, 100, [0, -1, 0]], "b": [0, 100, [0.45, 3, 0.8]]},
        }
        rows = extend(base, data)
        self.assertEqual(rows["a"][1], [prev, [5, 100], prev, [5, 100], prev])
        self.assertEqual(rows["b"][1][-1], [0, 100])
        data["images"]["a"][2] = [1, -1, 1]
        with self.assertRaises(ValueError):
            extend(base, data)
