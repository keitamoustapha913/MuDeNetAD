import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_free_ends as ends


class FreeEndsTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.array(
            [[80, 20, 90, 90, a, 90 + i * 12] for i, a in enumerate((0, np.pi, 0))]
        )
        self.params = (20, 14, 206, 139)
        self.rng = np.random.default_rng(42)

    def test_require_repeated_compatible_segments(self):
        self.assertFalse(ends.segments(self.rows[:2], 20, 26, [115, 171]))
        self.assertFalse(ends.segments(self.rows, 20, 26, [150, 200]))
        pairs = ends.segments(self.rows, 20, 26, [115, 171])
        self.assertEqual(len(pairs), 1)
        np.testing.assert_allclose(pairs[0], [[50, 90], [130, 90]])

    def test_pair_score_independent_of_order(self):
        z = self.rng.integers(256, size=(8, 2, 41, 60), dtype="B")
        np.testing.assert_allclose(
            ends.features(z, *self.params), ends.features(z[:, ::-1], *self.params)
        )

    def test_fit_does_not_change_torch_seed(self):
        z = self.rng.integers(256, size=(8, 2, 41, 60), dtype="B")
        before = torch.get_rng_state()
        nets = [ends.fit(z[:, 1], z, self.params, 42) for _ in range(2)]
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        np.testing.assert_array_equal(
            ends.scores(nets[:1], self.params, z), ends.scores(nets[1:], self.params, z)
        )

    def test_calibration_tie_and_direction_ambiguity(self):
        image = np.zeros((180, 180, 3), "B")
        direction = SimpleNamespace(radius=20, length=26, net=None)
        model = ([115, 171], direction, [], self.params, 1)
        with (
            patch.object(ends.extent_sets, "proposals", return_value=self.rows),
            patch.object(ends, "scores", return_value=np.array([1.0])),
        ):
            self.assertEqual(ends.predict(image, model), {})
            with patch.object(
                ends.site_direction, "rank", return_value=np.array([[0, 1]])
            ):
                masks = ends.predict(image, (*model[:-1], 0))
        np.testing.assert_array_equal(masks["both_ends"], masks["mean_end"])
        self.assertTrue(masks["ranked_end"][90, 145])
        self.assertFalse(masks["ranked_end"][90, 40])

    def test_unqualified_inventory_abstains(self):
        rows = [(True, False, 0, 0, 0)]
        result = ends.extend(None, {7: {"margin": rows}}, {}, None)
        self.assertEqual(result[7], dict.fromkeys(ends.METHODS, rows))
