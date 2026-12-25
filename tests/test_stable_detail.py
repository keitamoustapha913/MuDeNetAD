import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.stable_detail import DetailFallback, StableDetail, narrow
from normal_parts.stable_detail_results import refine_counts


class TestDetail(unittest.TestCase):
    def test_constant_brightness_and_scratch(self):
        images = np.full((8, 64, 80, 3), 100, np.uint8)
        model = StableDetail.learn(images, images)
        changed = images[0].copy() + 15
        self.assertFalse(model.masks(changed)["1.0"].any())
        changed[20:23, 30:54] = 0
        self.assertTrue(model.masks(changed)["1.0"][21, 40])

    def setUp(self):
        self.model = Mock()
        self.region = np.eye(5, dtype=bool)
        self.model.inventory.region = self.region
        self.model.inventory.net.limit = 2
        self.local = np.zeros_like(self.region)
        self.local[0, 0] = True
        self.detail = Mock()
        self.detail.masks.return_value = {"1.0": self.local}

    @patch("normal_parts.material_guard.inspect")
    def test_evidence(self, check):
        check.return_value = (True, 3, 3, None, None)
        self.assertIs(narrow(self.model, None, self.region, self.detail), self.local)
        self.assertIs(narrow(self.model, None, self.local, self.detail), self.local)
        for complete, confidence in ((True, 1), (False, 3)):
            check.return_value = (complete, confidence, 3, None, None)
            self.assertIs(
                narrow(self.model, None, self.region, self.detail), self.region
            )
        check.return_value = (True, 3, 3, None, None)
        for proposal in (np.zeros_like(self.region), np.ones_like(self.region)):
            self.detail.masks.return_value = {"1.0": proposal}
            self.assertIs(
                narrow(self.model, None, self.region, self.detail), self.region
            )

    def test_skip(self):
        prior = Mock()
        prior.predict.return_value = self.region
        self.assertIs(DetailFallback(prior, None, None).predict(None), self.region)

    def test_replay(self):
        prior = {"a": [10, 2, 20]}
        event = [True, 4, 3, [0, 0], None]
        inv = {"images": {"a": [10, [2, 20], event]}, "limit": 3}
        evidence = {"images": {"a": [10, {"1.0": [1, 2]}]}}
        self.assertEqual(refine_counts(prior, inv, evidence)["a"], [10, 1, 2])
        event[3] = [0, 1]
        self.assertEqual(refine_counts(prior, inv, evidence), prior)
        event[3] = [0, 0]
        with self.assertRaises(ValueError):
            refine_counts({"a": [10, 2, 3]}, inv, evidence)
