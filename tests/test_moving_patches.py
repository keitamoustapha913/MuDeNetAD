import unittest

import cv2 as cv
import numpy as np

from moving_patches import Discovery, peaks, quality


class MovingPatchesTest(unittest.TestCase):
    def test_rigid_print_has_no_relative_motion(self):
        rows = np.array(
            [
                [[1, 2, 0.97], [9, 2, 0.96], [5, 5, 0.25]],
                [[8, 7, 0.98], [8, 15, 0.95], [9, 9, 0.2]],
            ]
        )
        self.assertEqual(quality(rows, 2), 0)
        rows[1, 1, 1] += 5
        self.assertGreater(quality(rows, 2), 0)
        rows[1, 2, 2] = -1
        self.assertEqual(quality(rows, 2), 0)

    def test_empty_training_signal_abstains(self):
        self.assertIsNone(Discovery.fit(np.zeros((9, 64, 96, 3), "B")))

    def test_recovers_moving_repeats(self):
        rng = np.random.default_rng(42)
        images = rng.integers(0, 30, (15, 96, 192, 3), dtype="B")
        for im in images:
            for x in (24, 87, 152):
                cv.circle(im, (x, int(rng.integers(16, 80))), 5, (255, 255, 255), -1)
        model = Discovery.fit(images[:-1])
        self.assertEqual(model.count, 3)
        xy, confidence = model.locate(images[-1])
        np.testing.assert_allclose(np.sort(xy[:, 0]), [24, 87, 152], atol=2)
        self.assertGreater(confidence[2], confidence[3])

    def test_no_positive_match(self):
        rows = peaks(np.zeros((36, 36), "B"), np.eye(5, dtype="B"))
        self.assertTrue((rows[:, 2] == -1).all())
