import unittest

import numpy as np
import torch

from normal_parts import site_edge_profile as ep
from normal_parts import site_thread


class TestEdgeProfile(unittest.TestCase):
    def test_reverse_edge_flips_cross_section(self):
        image = np.zeros((80, 80, 3), "B")
        image[41:, :, 0] = 255
        lines = np.float32([[8, 40, 70, 40], [70, 40, 8, 40]])
        a, b = ep.profiles(image, lines)
        self.assertEqual(a.shape, (8, 21))
        self.assertGreater(a[0, -1], a[0, 0])
        np.testing.assert_allclose(a, b[:, ::-1], atol=1e-5)

    def test_synthetic_alignment(self):
        lines = np.float32(
            [[0, 40, 60, 40], [60, 41, 0, 41], [30, 40, 30, 70], [0, 50, 60, 50]]
        )
        np.testing.assert_array_equal(
            site_thread.matching(lines, lines[0].reshape(2, 2), 3),
            [True, True, False, False],
        )

    def test_reproducible_fit_and_calibration(self):
        rng = np.random.default_rng(42)
        good = rng.normal(size=(20, 8, 21)).astype("f")
        data = [(good, good + 1), (good, good - 1)]
        state = torch.get_rng_state()
        a, b = [ep.fit_profile(data, 7, steps=3) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(
            ep.response_profile(a, good), ep.response_profile(b, good)
        )
        self.assertEqual(
            ep.calibrate(a, good), max(0, ep.response_profile(a, good).max())
        )
        with self.assertRaises(ValueError):
            ep.calibrate(a, good[:0])

    def test_no_proposals_or_tied_threshold(self):
        image = np.zeros((120, 120, 3), "B")
        lines = np.empty((0, 4), "f")
        self.assertEqual(ep.profiles(image, lines).shape, (0, 8, 21))
        for scores in [np.array([]), np.array([0.5])]:
            self.assertFalse(ep.outline(image, lines, scores, 0.5, None).any())

    def test_simulation_scores_include_misses(self):
        image = np.zeros((80, 80, 3), "B")
        ends = np.int32([[10, 40], [70, 40]])
        mask = np.zeros(image.shape[:2], bool)
        self.assertEqual(ep.measure(image, ends, 2, mask), 0)
        mask[40, 10:71] = True
        self.assertGreater(ep.measure(image, ends, 2, mask), 0)

    def test_edge_bank_uses_matching_synthetic_segments(self):
        from unittest.mock import patch

        image = np.zeros((128, 128, 3), "B")
        edges = np.float32([[10, 40, 70, 40], [10, 70, 70, 70]])
        with (
            patch.object(site_thread, "segments", return_value=edges),
            patch.object(
                site_thread, "insert", return_value=(image, edges[0].reshape(2, 2), 3)
            ),
        ):
            normal, synthetic = ep.training([image, image], np.random.default_rng(42))
        self.assertEqual(normal.shape, (4, 8, 21))
        self.assertEqual(synthetic.shape, (1, 8, 21))
