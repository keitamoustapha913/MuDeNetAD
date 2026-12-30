import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_material_refine as review


class MaterialRefinementTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((60, 80), bool)
        self.mask[20:40, 30:50] = True

    def test_only_new_material_survives(self):
        m = self.mask
        updates = [
            (m, m, m),
            (None, None, None),
            (None, None, ~m & False),
            (None, None, m),
        ]
        captured = {}
        self.assertEqual(list(review.capture(iter(updates), captured)), updates)
        self.assertEqual(list(captured), [3])
        self.assertIs(captured[3], m)
        with patch.object(review, "load_normals") as load:
            self.assertEqual(
                list(review.inspect(None, [], [0] * 4, captured, None, 42)), []
            )
            load.assert_not_called()

    def test_outward_growth_is_local_and_weak_edges_can_recede(self):
        z = np.zeros(self.mask.shape, "f")
        z[20:40, 35:54] = 3
        z[:10] = 30
        refined = review.trace(z, self.mask, 24)
        self.assertTrue(refined[30, 51])
        self.assertFalse(refined[30, 30])
        self.assertFalse(refined[:10].any())
        self.assertIsNone(review.trace(z * 0, self.mask, 24))

    def test_flat_inputs_are_finite_and_training_preserves_random_state(self):
        image = np.full((31, 45, 3), 80, "B")
        roi = np.ones((16, 23), bool)
        self.assertIsNone(review.fit([image], ~roi, 7))
        before = torch.random.get_rng_state()
        model = review.fit([image], roi, 7)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for field in review.scores(image, model):
            self.assertEqual(field.shape, image.shape[:2])
            self.assertTrue(np.isfinite(field).all())
