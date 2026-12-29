import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_insert_boundary as boundary


class InsertionTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-27:28, -27:28]
        self.model = SimpleNamespace(
            pattern=np.uint8(abs(np.hypot(x, y) - 17) < 5) * 180,
            population=SimpleNamespace(radius=9, count=1),
        )
        self.images = np.zeros((2, 160, 160, 3), "B")
        self.images[:, 53:108, 53:108] = self.model.pattern[None, :, :, None]
        self.rows = np.array([[[1, 80, 80]]] * 2)
        self.active = np.zeros((64, 64), bool)
        self.active[5:25, 5:25] = True
        self.active[35:60, 35:60] = True

    def test_seed_repeats_and_masks_match_sample_grid(self):
        a, b = boundary.inserts(self.images, self.rows, self.model, 7, 4)
        c, d = boundary.inserts(self.images, self.rows, self.model, 7, 4)
        self.assertEqual(a.shape, (4, 64, 64, 9))
        self.assertEqual(b.shape, (4, 64, 64))
        self.assertTrue(torch.equal(a, c) and torch.equal(b, d))
        self.assertTrue(torch.all((b.sum((1, 2)) > 0) & (b.sum((1, 2)) < 4096)))

    def test_missing_template_abstains(self):
        self.model.pattern[:] = 0
        self.assertIsNone(boundary.fit(self.images, self.rows, self.model, 7))

    def test_small_input_abstains(self):
        self.assertIsNone(
            boundary.inserts(self.images[:, :95], self.rows, self.model, 7)
        )

    def test_overlap_takes_priority_over_area(self):
        prior = np.zeros_like(self.active)
        prior[:12, :12] = True
        mask = boundary.refine(self.active, prior)
        self.assertTrue(mask[15, 15])
        self.assertFalse(mask[45, 45])

    def test_unrelated_region_abstains(self):
        self.assertIsNone(boundary.refine(self.active, ~self.active))
        self.assertIsNone(boundary.refine(np.zeros_like(self.active), self.active))

    def test_field_shape_and_training_rng(self):
        with patch.object(
            boundary,
            "inserts",
            return_value=boundary.inserts(self.images, self.rows, self.model, 7, 8),
        ):
            state = torch.random.get_rng_state()
            model = boundary.fit(self.images, self.rows, self.model, 7, steps=1)
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        field = boundary.field(model, self.images[0])
        self.assertEqual(field.shape, (80, 80))
        self.assertTrue(np.isfinite(field).all())

    def test_no_model_passes_through(self):
        result = boundary.extend(None, {42: {"deformation": [1]}}, {}, {})
        self.assertEqual(result[42], {key: [1] for key in boundary.METHODS})
