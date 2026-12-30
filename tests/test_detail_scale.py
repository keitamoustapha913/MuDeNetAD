import unittest
from pathlib import Path

import numpy as np

from normal_parts.detail_scale import detail, evaluate, outlines
from normal_parts.detail_scale_results import compare


class TestDetailScale(unittest.TestCase):
    def test_texture_can_vanish_when_reduced(self):
        image = np.indices((80, 80)).sum(0) % 2 * 254
        image = np.repeat(image.astype("B")[:, :, None], 3, axis=2)
        self.assertTrue(detail(image, (4, 4)).min() > 0)
        self.assertEqual(detail(np.full((40, 40, 3), 127, "B"), (4, 4)).max(), 0)

    def test_expand_peak_without_detached_noise(self):
        field = np.zeros((8, 8), "f")
        field[1, 2:4] = [1, 0.4]
        field[6, 6] = 0.8
        tight, wide = outlines(field, (16, 24))
        self.assertEqual(tight.sum(), 6)
        self.assertEqual(wide.sum(), 12)
        self.assertTrue((wide | ~tight).all())
        self.assertFalse(wide[18, 12])

    def test_validation_sets_limit_and_test_does_not(self):
        features = {
            Path(p + ".png"): np.full((6, 6), v, "B")
            for p, v in (
                ("train/good/0", 1),
                ("validation/good/0", 3),
                ("test/good/0", 3),
                ("test/good/1", 4),
            )
        }
        r = evaluate(Path("."), features, (24, 24))
        self.assertEqual(set(r["images"]), {"good/1"})
        self.assertEqual(r["images"]["good/1"][2], [[0, 576], [0, 576]])

    def test_no_overwrite(self):
        base = {"a": (7, [(3, 5)]), "b": (7, [(0, 0)])}
        record = {"limit": 1, "images": {k: [2, 7, [[4, 4], [5, 7]]] for k in base}}
        rows = compare(base, {"native": record, "reduced": {"limit": 1, "images": {}}})
        self.assertEqual(rows["a"][1], [(3, 5)] * 7)
        self.assertEqual(rows["b"][1], [(0, 0)] * 3 + [[4, 4], [5, 7], (0, 0), [5, 7]])
        with self.assertRaises(ValueError):
            compare(base, {"native": record})
