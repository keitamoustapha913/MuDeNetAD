import unittest

import numpy as np

from normal_parts import surface_glint as glint


class GlintTests(unittest.TestCase):
    def test_require_distinct_bright_population(self):
        self.assertIsNone(glint.limits(np.ones((10, 2))))
        self.assertIsNone(glint.limits(np.array([[50, 20], [100, 130]])))
        self.assertEqual(glint.limits(np.array([[180, 20], [100, 130]])), (180, 20))

    def test_keep_separate_supported_islands_and_exclude_background(self):
        material = np.array([[1, 0, 1, 0, 1]], bool)
        score = np.array([[3, 4, 2, 4, 5]])
        np.testing.assert_array_equal(
            glint.supported(score, material, 2), [[1, 0, 0, 0, 1]]
        )

    def test_edge_guard_removes_response_at_dark_neighbor(self):
        image = np.full((64, 64, 3), 200, "B")
        image[:, :32] = 0
        region = np.ones(image.shape[:2], bool)
        raw, _ = glint.field(image, region, (120, 90), guard=False)
        guarded, _ = glint.field(image, region, (120, 90))
        self.assertLess(guarded.max(), raw.max() / 10)

    def test_calibrate_on_both_sets_and_preserve_existing_warning(self):
        image = np.full((96, 96, 3), 180, "B")
        image[:, 20:40] = (0, 0, 200)
        mask = np.ones(image.shape[:2], bool)

        def spike(level):
            im = image.copy()
            im[30:65, 65:68] = level
            return im

        train = [image, spike(190)]
        valid = [spike(200)]
        check = glint.fit(train, valid, mask)
        blank = np.zeros_like(mask)
        for im in train + valid:
            self.assertFalse(check(im, blank).any())
        pred = check(spike(255), blank)
        self.assertTrue(pred[40, 66])
        self.assertFalse(pred[:, 20:40].any())
        self.assertFalse(blank.any())
        prior = blank.copy()
        prior[0, 0] = True
        self.assertIs(check(spike(255), prior), prior)
        self.assertEqual(prior.sum(), 1)

    def test_empty_region(self):
        self.assertIsNone(glint.fit([], [], np.zeros((16, 16), bool)))
