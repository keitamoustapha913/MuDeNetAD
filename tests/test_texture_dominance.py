import unittest

import numpy as np

from normal_parts.texture_dominance import interruption, measure, outlines
from normal_parts.texture_dominance_results import extend


class TextureDominance(unittest.TestCase):
    def test_require_texture_and_color(self):
        gray = np.tile(np.arange(64, dtype="B"), (64, 1))
        neutral = np.repeat(gray[..., None], 3, axis=2)
        flat = np.full_like(neutral, [50, 50, 100])
        for im in (neutral, flat):
            self.assertEqual([x[0] for x in measure(im)], [0, 0, 0])

    def test_each_channel_can_trigger(self):
        for j in range(3):
            im = np.zeros((100, 100, 3), "B")
            im[30:70:2, 30:70, j] = 255
            rows = measure(im)
            self.assertGreater(rows[j][0], 0)
            self.assertEqual(sum(r[0] > 0 for r in rows), 1)
            strong, weak = outlines(rows[j])
            self.assertTrue(strong.any())
            self.assertTrue(weak[strong].all())
            self.assertFalse(weak[0, 0])

    def test_outline_clips_at_border(self):
        field = np.ones((80, 80), "f")
        strong, weak = outlines((1, (0, 0), field))
        self.assertTrue(strong[0, 0])
        self.assertFalse(weak[-1, -1])
        self.assertEqual(int(weak.sum()), 25**2)

    def test_isolate_hole_in_dominant_surface(self):
        im = np.zeros((80, 80, 3), "B")
        im[:, :, 0] = 220
        im[36:44, 36:44] = 0
        fallback = np.zeros((80, 80), bool)
        mask = interruption(im, 0, (40, 40), fallback)
        np.testing.assert_array_equal(mask, im[:, :, 0] == 0)
        self.assertIs(interruption(im, 1, (40, 40), fallback), fallback)

    def test_margin_and_existing_predictions(self):
        base = {"a": (10, [[0, 0]]), "b": (10, [[4, 8]]), "c": (10, [[0, 0]])}
        images = {
            k: [1.1 if k == "a" else 1.2, 10, [[3, 6], [4, 9], [2, 2]]] for k in base
        }
        record = {"images": images, "examples": 20, "levels": [2, 4, 8], "limit": 1}
        rows = extend(base, record)
        self.assertEqual(
            [row[1][-1] for row in rows.values()], [[0, 0], [4, 8], [2, 2]]
        )
        images["c"][2][-1] = [4, 3]
        with self.assertRaises(ValueError):
            extend(base, record)
