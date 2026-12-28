import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_center_field as field
from normal_parts.peak_set import Population
from normal_parts.site_correspond import embed, fit, fit_shared


class CenterFieldTests(unittest.TestCase):
    def setUp(self):
        self.pop = Population(3, 2, 1, 1.4)
        self.rows = np.array([[5, 12, 16], [4, 32, 28], [0, 40, 4]], float)
        self.boundary = np.ones((48, 48), bool)

    def test_inference_without_gradient_votes(self):
        image = np.zeros((48, 48, 3), "B")
        image[16, 12] = 255
        image[16, 13] = 225
        image[28, 32] = 200
        with patch.object(field, "gradient", side_effect=AssertionError):
            peaks = field.proposals(torch.nn.Identity(), image, self.pop)
        np.testing.assert_array_equal(peaks[:2, 1:], self.rows[:2, 1:])
        self.assertEqual(len(peaks), 5)

    def test_fixed_sites_localize_missing_and_extra(self):
        mapping = field.PopulationMap(self.pop, self.boundary, self.rows[:2, 1:])
        self.assertFalse(mapping.mask(self.rows[::-1], 1).any())
        missing = mapping.mask(self.rows, 4)
        self.assertTrue(missing[28, 32])
        self.assertFalse(missing[16, 12])
        self.assertTrue(mapping.mask(self.rows, -1)[4, 40])
        self.assertTrue(mapping.mask(self.rows, 6)[16, 12])

    def test_mobile_missing_support_and_validation_limit(self):
        mapping = field.PopulationMap(self.pop, self.boundary, None)
        self.assertEqual(field.cutoff(self.rows[None], 2), 2)
        self.assertTrue(mapping.mask(self.rows, 4).all())
        self.assertFalse(mapping.mask(self.rows, 2).any())

    def test_inventory_changes_only_matching_count(self):
        mapping = field.PopulationMap(self.pop, self.boundary, None)
        model = field.NeuralInventory(mapping, None, 2, None, None, np.ones(3), 0.7)
        with (
            patch("normal_parts.site_correspond.embed"),
            patch(
                "normal_parts.site_correspond.compare",
                return_value=np.array([[0, 2, 0]]),
            ) as compare,
        ):
            base, matched = model.options(np.zeros((48, 48, 3), "B"), self.rows)
            self.assertFalse(base.any())
            self.assertTrue(matched.all())
            model.options(None, self.rows[1:])
            compare.assert_called_once()

    def test_shared_fit_preserves_single_group_and_is_repeatable(self):
        rng = np.random.default_rng(42)
        groups = [rng.random((4, k, 24, 24), dtype="f") for k in (2, 3)]
        a = embed(fit(groups[0], 42, steps=2), groups[0])
        b = embed(fit_shared(groups[:1], 42, steps=2), groups[0])
        np.testing.assert_array_equal(a, b)
        c, d = [embed(fit_shared(groups, 42, steps=2), groups[0]) for _ in range(2)]
        np.testing.assert_array_equal(c, d)
        self.assertFalse(np.array_equal(a, c))

    def test_detector_repeatable_across_scales(self):
        rng = np.random.default_rng(7)
        groups = []
        for size in (32, 48):
            x = rng.integers(256, size=(2, size, size), dtype="B")
            groups.append((x, x > 245, None))
        a, b = [field.fit(groups, 7, steps=2) for _ in range(2)]
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))

    def test_complete_calibration_excludes_incomplete_sets(self):
        mapping = field.PopulationMap(self.pop, self.boundary, None)
        validation = np.zeros((3, 48, 48, 3), "B")
        incomplete = self.rows.copy()
        incomplete[1, 0] = 0
        with (
            patch.object(
                field, "proposals", side_effect=[self.rows, self.rows, incomplete]
            ),
            patch(
                "normal_parts.site_correspond_gate.calibrate",
                return_value=(None, None, 0),
            ) as calibrate,
        ):
            field.NeuralInventory.learn(
                mapping, None, None, None, validation, complete_only=True
            )
            self.assertEqual(calibrate.call_args.args[2].shape, (2, 2, 24, 24))
