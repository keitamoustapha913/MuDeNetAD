import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_debris as db


class DebrisTests(unittest.TestCase):
    def setUp(self):
        self.im = np.full((120, 160, 3), 50, "B")
        self.empty = np.zeros(self.im.shape[:2], bool)
        self.area = SimpleNamespace(inv=SimpleNamespace(pop=SimpleNamespace(radius=5)))
        self.mask = self.empty.copy()
        self.mask[35:60, 45:65] = True
        self.model = db.Debris(self.area, None, 600, np.array([400, 200]))

    def test_constant_brightness_has_no_detail(self):
        features = db.detail(self.im)
        self.assertEqual(features.shape, (30, 40, 5))
        np.testing.assert_array_equal(features, db.detail(self.im + 90))

    def test_occupied_regions_and_border_are_excluded(self):
        prob = self.mask.astype("f")
        prob[10:20, 10:20] = 1
        region = self.empty.copy()
        region[10:-10, 10:-10] = True
        score, mask = db.candidate(prob, (self.mask, region), 5)
        self.assertEqual(score, 0)
        self.assertFalse(mask.any())

    def test_distance_discount_favors_isolated_material(self):
        prob = self.mask.astype("f")
        prob[35:60, 95:115] = 1
        taken = self.empty.copy()
        taken[35:60, 116:125] = True
        score, mask = db.candidate(prob, (taken, ~self.empty), 5)
        self.assertAlmostEqual(score, 500)
        np.testing.assert_array_equal(mask, self.mask)

    def test_normal_coverage_deficit_discounts_evidence(self):
        with (
            patch.object(db, "detailprob", return_value=self.mask.astype("f")),
            patch.object(db, "candidate", return_value=(420, self.mask)),
        ):
            scores, _ = self.model.inspect(self.im, (self.mask, ~self.empty))
        np.testing.assert_array_equal(scores, [420, 270])

    def test_strict_thresholds_and_either_decision(self):
        for scores, expected in [
            ([401, 20], [True, False, True]),
            ([230, 201], [False, True, True]),
            ([400, 200], [False] * 3),
        ]:
            decisions = self.model.decide(np.array(scores), self.mask, self.empty)
            self.assertEqual([bool(m.any()) for m in decisions], expected)

    def test_preserve_existing_warning_and_skip_missing_geometry(self):
        self.assertIsNone(db.Debris.learn(None, [self.im], [self.im], 42))
        for m in self.model.options(self.im, self.mask):
            np.testing.assert_array_equal(m, self.mask)
        with patch.object(db, "support", return_value=None):
            self.assertFalse(
                any(m.any() for m in self.model.options(self.im, self.empty))
            )
