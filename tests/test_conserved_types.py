import unittest

import numpy as np

from normal_parts.conserved_types import inventory, learn, peaks, surplus
from normal_parts.conserved_types_results import extend


class ConservedTypes(unittest.TestCase):
    def test_learn_unlabeled_partition_in_arbitrary_order(self):
        rng = np.random.default_rng(42)
        x = np.array([rng.permutation([1.0, 1.0, -1.0]) for _ in range(80)])[:, :, None]
        x = x + rng.normal(0, 0.04, x.shape)
        predict = learn(x, 42)
        p = predict(x)
        target, consistent = inventory(p)
        self.assertIn(target, (1, 2))
        self.assertEqual(consistent, len(x))
        np.testing.assert_allclose(predict(x[:, [2, 0, 1]]), p[:, [2, 0, 1]], atol=1e-5)
        self.assertNotEqual(int((predict(np.ones((3, 1))) > 0.5).sum()), target)

    def test_find_and_isolate_extra_object(self):
        y, x = np.indices((60, 96))
        im = np.ones((60, 96, 3), dtype="f")
        for center in (16, 47, 78):
            im[(x - center) ** 2 + (y - 30) ** 2 <= 100] = [0.1, 0.2, 0.9]
        pts = peaks(im, np.ones_like(x, bool), 10)
        np.testing.assert_allclose(sorted(pts[:3, 1]), [16, 47, 78], atol=1)
        mask = surplus(im, pts, 2, 3, 10)
        self.assertEqual([mask[int(v), int(u)] for _, u, v in pts[:3]], [0, 0, 1])

    def test_preserve_existing_warning_and_check_confirmation(self):
        z = [0, 0]
        opts = [z, [4, 7], [4, 7], [3, 4]]
        record = {
            "train": 10,
            "val": 3,
            "response": 1.1,
            "threshold": 0.3,
            "radius": 8,
            "area": 120,
            "items": 3,
            "target": 2,
            "consistent": 10,
            "cluster_consistent": 6,
            "images": {"a": [4, opts]},
        }
        self.assertEqual(extend({"a": (4, [z])}, record)["a"][1][-1], [3, 4])
        self.assertEqual(extend({"a": (4, [[0, 10]])}, record)["a"][1][-1], [0, 10])
        opts[2] = z
        with self.assertRaises(ValueError):
            extend({"a": (4, [z])}, record)
