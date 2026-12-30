import unittest

import numpy as np
import torch

from normal_parts import site_moving_members as moving


class MovingTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.array([[10, 10, 9, 9, 50], [100, 100, 9, 9, 50]], "f")

    def test_alignment_and_unmatched_centers(self):
        ref = moving.arrange([self.ref, self.ref[::-1], self.ref[:1]], 2)
        np.testing.assert_array_equal(ref, self.ref)
        out = moving.locate(ref, self.ref[1:] + 1)
        self.assertEqual(out[0, 4], 0)
        np.testing.assert_array_equal(out[0, :2], ref[0, :2])
        self.assertEqual(out[1, 0], 101)
        np.testing.assert_array_equal(moving.locate(ref, [])[:, 4], [0, 0])

    def test_missing_alarm_only_for_previously_reliable_members(self):
        boxes = np.stack([self.ref] * 5)
        boxes[2, 0, 4] = 0
        boxes[3:, :, 4] = 0
        answers = moving.missing(self.ref, boxes, 1, 2)
        self.assertFalse(answers[:, 10, 10].any())
        self.assertTrue(answers[:, 100, 100].all())

    def test_projection_clips_at_edges_without_wrapping(self):
        centers = np.array([[[0, 0], [127, 127]]])
        result = moving.project_move(self.ref, centers, np.ones((1, 2, 8, 8), bool))
        self.assertEqual(result.sum(), 50)
        self.assertFalse(result[0, 0, 127])

    def test_predictor_excludes_own_vector(self):
        rng = np.random.default_rng(42)
        x = rng.normal(50, 20, (14, 2, 192)).astype("f")
        x[-1] = x[-2]
        x[-1, 0] += 50
        state = torch.get_rng_state()
        _, pred = moving.model_regions(x, 12, 42, steps=4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_allclose(pred[0, 0], pred[1, 0], atol=1e-5)
        self.assertGreater(np.abs(pred[0, 1] - pred[1, 1]).max(), 0.01)

    def test_shared_threshold_and_fallback(self):
        err = np.zeros((3, 2, 192), "f")
        err[0, 0] = 10
        err[1, 1] = 1
        err[2, 1] = 2
        self.assertFalse(moving.warnings(err, 2).any())
        self.assertTrue(moving.warnings(err, 2, True)[0, 1].all())
        prior = np.zeros((2, 4, 4), bool)
        prior[0, 0, 0] = True
        extra = np.ones((2, 3, 4, 4), bool)
        out = moving.fill_empty(prior, extra)
        self.assertEqual(out[0].sum(), 3)
        self.assertTrue(out[1].all())

    def test_distribution_is_invariant_to_pixel_order_within_member(self):
        x = np.random.default_rng(42).normal(size=(3, 2, 64, 3)).astype("f")
        a = moving.distributions(x.reshape(3, 2, -1))
        b = moving.distributions(x[:, :, ::-1].reshape(3, 2, -1))
        for first, second in zip(a, b, strict=True):
            np.testing.assert_array_equal(first, second)
