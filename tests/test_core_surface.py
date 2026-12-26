import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np

from normal_parts.core_surface import (
    CoreInspector,
    CoreSurface,
    spot,
    uncertain_surplus,
    unsupported,
)
from normal_parts.core_surface_results import compare


class CoreTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((120, 120, 3), 150, np.uint8)
        self.row = np.array([[60, 60, 1], [10, 10, 0]])
        self.mask = np.zeros((120, 120), bool)
        self.mask[30:70, 30:70] = True

    def test_ring_finds_off_center_spot(self):
        cv.circle(self.image, (75, 61), 7, (20, 20, 20), -1)
        value, point = spot(self.image, self.row, 40)
        self.assertGreater(value, 50)
        self.assertLess(np.linalg.norm(np.array(point) - [75, 61]), 3)

    def test_shadow_needs_strong_evidence(self):
        local = CoreSurface(
            None, 40, None, np.full(self.mask.shape, 160, "f"), {"dark": 15}
        )
        self.assertIsNone(local.shadow(self.image))
        self.image[20:90, 20:90] = 0
        local.floor[:10] = 150
        self.assertTrue(local.shadow(self.image)[50, 50])

    def test_preserve_other_instances_and_strong_counts(self):
        m = Mock()
        inv = m.inventory
        inv.net.limit = 2
        inv.region = np.ones_like(self.mask)

        def eligible(margin, prior):
            inv.predict.return_value = self.mask, margin
            return uncertain_surplus(m, self.image, self.row, prior)

        self.assertFalse(eligible(2, self.mask))
        self.assertFalse(eligible(0.9, self.mask))
        self.assertFalse(eligible(1, np.roll(self.mask, 1, axis=0)))
        self.assertTrue(eligible(1, self.mask))
        inv.region = self.mask
        self.assertFalse(eligible(1, self.mask))
        inv.predict.return_value = None
        self.assertFalse(uncertain_surplus(m, self.image, self.row, self.mask))

    def test_missing_core_model_keeps_prediction(self):
        self.assertFalse(unsupported(None))
        self.assertFalse(unsupported([True, 0.5]))
        self.assertTrue(unsupported([True, 0.49]))
        self.assertTrue(unsupported([False, 3]))

    def test_local_replacement_cannot_grow_prior(self):
        prior = Mock()
        prior.predict.return_value = self.mask
        local = Mock()
        local.core.return_value = [False, 1]
        model = Mock()
        model.detector.locate.return_value = self.row[:, :2], self.row[:, 2]
        inspector = CoreInspector(prior, model, local)
        other = np.roll(self.mask, 5, axis=0)
        inspector.evidence = Mock(return_value=({"median": other}, True, False))
        np.testing.assert_array_equal(inspector.predict(self.image), other & self.mask)

    def test_check_archive_against_independent_fit(self):
        limits = {"spot": [1, 2, 3, 4], "dark": 1}
        stage = {"limits": limits, "images": {"a": [10, {"median": [8, 9]}]}}
        live = {
            "limits": limits,
            "images": {
                "a": [
                    10,
                    {
                        "median": [8, 9],
                        "local": [8, 9],
                        "before": [9, 12],
                        "selected": [8, 9],
                    },
                ]
            },
            "events": {"a": [True, False]},
        }
        views = {"test/a": [[True, 0.7], [False, 1.0]]}
        prior = {"a": [10, 9, 12]}
        result = compare(prior, stage, live, views)
        self.assertEqual(result["selected"]["a"], [10, 8, 9])
        self.assertEqual(result["clear"]["a"], [10, 0, 0])
        self.assertEqual(result["shadow"], prior)
        live["images"]["a"][1]["selected"] = [7, 9]
        with self.assertRaises(ValueError):
            compare(prior, stage, live, views)
