import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_strand as strand


class StrandTest(unittest.TestCase):
    def setUp(self):
        self.patch = np.full((21, 120, 3), [180, 110, 90], dtype="B")
        self.model = SimpleNamespace(layout=(12, 3, 2), width=10, thick=10, turn=0)

    def test_follow_curved_link_and_bridge_a_gap(self):
        image = np.zeros((80, 170, 3), "B")
        line = np.rint(35 + 6 * np.sin(np.arange(120) / 20)).astype(int)
        for x, y in enumerate(line):
            if not 50 <= x < 54:
                image[y - 5 : y + 6, 25 + x] = self.patch[0, 0]
        mask = image[:, 25:145, 0] > 0
        with (
            patch.object(strand, "supports", return_value=[1, 2]),
            patch.object(strand, "wire", return_value=(mask, 11, (25, 145))),
        ):
            z, left, y = strand.strip(image, self.model)
        self.assertEqual(z.shape, self.patch.shape)
        self.assertEqual(left, 25)
        np.testing.assert_allclose(y[10:-10], line[10:-10], atol=1.5)
        self.assertTrue((z[10, 50:54] == 0).all())

    def test_restore_checks_edges_and_offset(self):
        mask = np.zeros((5, 3), bool)
        mask[:, 0] = True
        mask[2, 1] = True
        mask[:, 2] = True
        result = strand.restore(mask, 2, np.array([0, 2.1, 5]), (6, 7))
        self.assertEqual(result.sum(), 7)
        self.assertTrue(result[2, 3])
        self.assertFalse(result[5, 2])
        self.assertFalse(result[0, 4])

    def test_uniform_light_change_has_no_chroma_component(self):
        z = self.patch.copy()
        z[10, 50:55] += 20
        a = strand.residual(z)
        np.testing.assert_allclose(a[:2], 0, atol=1e-5)
        self.assertAlmostEqual(a[2, 10, 52], 20)

    def test_center_excludes_ends_and_background(self):
        core = strand.center((21, 120), 10)
        self.assertEqual(core.sum(), 5 * 70)
        self.assertTrue(core[10, 25])
        self.assertFalse(core[10, 24])
        self.assertFalse(core[7, 60])

    def test_connected_outline_cannot_recruit_remote_response(self):
        q = np.zeros((10, 20), "f")
        q[3, 1:8] = 2
        q[6, 11:18] = 4
        seeds = np.zeros_like(q, bool)
        seeds[3, 4] = True
        result = strand.grow(q, seeds, 1)
        self.assertEqual(result.sum(), 7)
        self.assertTrue(result[3, 1])
        self.assertFalse(result[6, 11])

    def test_healthy_strip_and_calibration_have_finite_limits(self):
        limit = strand.limits([self.patch], 10)
        self.assertTrue(np.all(limit >= 1))
        x = strand.inputs(self.patch, limit)
        self.assertEqual(x.shape, (7, 21, 120))
        self.assertTrue(np.isfinite(x).all())

    def test_existing_predictions_bypass_link_sampling(self):
        model = strand.Strand(self.model, None, [], None, None, 0, 0)
        prior = np.eye(10, dtype=bool)
        with patch.object(strand, "strip") as extract:
            predictions = model.options(None, prior)
            extract.assert_not_called()
        for result in predictions.values():
            np.testing.assert_array_equal(result, prior)

    def test_repeat_training_preserves_random_state(self):
        limit = strand.limits([self.patch], 10)
        state = torch.get_rng_state()

        def run():
            net = strand.train([(self.patch, limit)], 10, 42)
            return strand.response(net, self.patch, limit)

        np.testing.assert_array_equal(run(), run())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_pooled_alarm_is_only_used_for_silent_network(self):
        limit = np.ones((3, 21, 1), "f")
        model = strand.Strand(
            self.model, np.array([[180, 110, 90]]), [limit], limit, None, 3, 2
        )
        common = np.zeros((3, 21, 120), "f")
        common[:, 10, 40] = 2
        scores = np.zeros((21, 120), "f")
        sample = (self.patch, 0, np.full(120, 10.0))
        with (
            patch.object(strand, "strip", return_value=sample),
            patch.object(strand, "raw", return_value=common),
            patch.object(strand, "response", return_value=scores),
        ):
            prior = np.zeros(scores.shape, bool)
            result = model.options(self.patch, prior)
            self.assertTrue(result["joint"][10, 40])
            self.assertFalse(result["zero"].any())
            scores[10, 80] = 4
            result = model.options(self.patch, prior)
            self.assertTrue(result["joint"][10, 80])
            self.assertFalse(result["joint"][10, 40])
            self.assertFalse(prior.any())
