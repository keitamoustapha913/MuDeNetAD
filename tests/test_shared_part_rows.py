import unittest

import numpy as np

from normal_parts.shared_part_rows import Rows, model, outline, pair, samples, spacing


class RowTests(unittest.TestCase):
    def setUp(self):
        mask = np.zeros((100, 200), bool)
        mask[20:80, 10:50] = True
        mask[20:80, 150:190] = True
        color = np.zeros(mask.shape, "B")
        color[20:80, 30:50] = 200
        color[20:80, 150:170] = 200
        self.regions = pair(mask, color, 5, np.array([1.0, 0.0]))
        self.shape = mask.shape

    def test_learn_spacing(self):
        for pitch in (9, 15, 19):
            waves = [
                np.sin(np.arange(pitch * 4 + 10) * 2 * np.pi / pitch + phase)
                for phase in range(5)
            ]
            self.assertEqual(spacing(waves, 4), pitch)
            self.assertEqual(spacing(waves, 0), pitch)
        self.assertIsNone(spacing([np.ones(70)] * 5, 4))
        self.assertIsNone(spacing([], 4))

    def test_mirror(self):
        groups = samples(self.regions, 15, 0)
        self.assertEqual(groups.shape, (2, 4, 8))
        np.testing.assert_array_equal(groups[0], groups[1])
        self.assertGreater(groups[0, :, 4:].mean(), 0.7)
        self.assertIsNone(samples(self.regions[:1], 15, 0))
        patch, *rest = self.regions[1]
        self.assertIsNone(samples([self.regions[0], (patch[:30], *rest)], 15, 0))

    def test_localize_one_section_only(self):
        error = np.zeros((2, 4))
        error[1, 2] = 0.8
        mask = outline(self.shape, self.regions, error, 0.5, (0.5, 1))
        self.assertTrue(mask[55, 160])
        self.assertFalse(mask[55, 180])
        self.assertFalse(mask[55, 40])
        self.assertEqual(mask.sum(), 300)
        error[0, 2] = 0.7
        self.assertFalse(outline(self.shape, self.regions, error, 0.5, (0.5, 1)).any())

    def test_paired_prediction(self):
        rng = np.random.default_rng(42)
        groups = [np.full((2, 4, 8), v, "f") for v in rng.uniform(0.1, 0.9, 80)]
        paired = model(groups, 7, False)
        shuffled = model(groups, 7, True)
        x = groups[0].copy()
        x[0, 2] = 0
        self.assertGreater(paired(x)[0, 2].mean(), shuffled(x)[0, 2].mean())
        np.testing.assert_allclose(paired(x)[0, 2], groups[0][0, 2], atol=0.04)

    def test_peak_ignores_horizontal_shift(self):
        g = samples(self.regions, 15, 0)

        def shifted(x):
            return np.roll(x, 2, axis=-1)

        np.testing.assert_array_equal(Rows.scores(None, g, shifted, "peak_paired"), 0.0)
