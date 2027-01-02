import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_shading_confidence as c


class ConfidenceTest(unittest.TestCase):
    def setUp(self):
        self.obj = c.Comparison([], None, {0: np.zeros(3)}, {0: 5}, 10, {0: 1})
        self.image = np.random.default_rng(42).integers(
            256, size=(80, 80, 3), dtype="B"
        )
        self.z = np.zeros((40, 40), "f")
        self.z[16:21, 10:14] = 2

    def test_equal_weight_orders_by_product(self):
        self.assertAlmostEqual(c.scores([2, 8])[10], 4)
        self.assertEqual(c.scores([2, 8])[0], 8)
        self.assertEqual(c.scores([2, 8])[-1], 2)

    def test_unknown_roles_and_ties_abstain(self):
        self.assertFalse(self.obj.accepts(1, [2, 8]))
        self.assertFalse(self.obj.accepts(0, [1, 1]))

    def test_reflection_must_overlap_after_mapping_back(self):
        for other, expected in [(self.z, False), (self.z[:, ::-1], True)]:
            with patch.object(c, "response", return_value=[other]):
                ((_, flags),) = self.obj.decisions(0, self.image, self.z)
                self.assertEqual(flags, (True, True, expected))

    def test_empty_bank_cannot_trigger(self):
        with patch.object(c, "response", return_value=[self.z * 0]):
            index, cuts = c.fit(None, {0: [self.image]}, {0: [self.image]}, 7)
        self.assertEqual(c.WEIGHTS[index], 0.5)
        self.assertEqual(cuts, {})

    def test_fit_prefers_evidence_that_separates_the_edit(self):
        def sample(im, z):
            yield self.z > 0, [z, 1]

        with (
            patch.object(c, "candidates", side_effect=sample),
            patch.object(c, "response", side_effect=[[1], [2], [2]]),
            patch.object(c, "edit", return_value=(self.image, np.ones((80, 80)))),
        ):
            index, limits = c.fit(None, {0: [self.image]}, {0: [self.image]}, 42)
        self.assertGreater(c.WEIGHTS[index], 0)
        self.assertEqual(limits[0], 1)

    def test_existing_warning_skips_diagnostic_search(self):
        prior = self.z > 0
        self.assertEqual(c.diagnose(None, None, prior, ~prior), (1, 0, 0, 0))
