import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.recolored_parts import (
    VisibleSurplus,
    largest,
    limit_for,
    match,
    recolor,
    templates,
)
from normal_parts.recolored_parts_results import evaluate


class TestSurplus(unittest.TestCase):
    def test_synthetic(self):
        image = np.full((64, 64, 3), 200, np.uint8)
        mask = np.zeros(image.shape[:2], bool)
        mask[24:40, 18:46] = True
        a = recolor(image, mask, np.random.default_rng(42))
        np.testing.assert_array_equal(
            a, recolor(image, mask, np.random.default_rng(42))
        )
        self.assertTrue((a[:10] == 200).all())
        self.assertFalse((a[30, 30] == 200).all())
        self.assertTrue((image == 200).all())

    def test_template(self):
        image = np.zeros((21, 21, 3), np.uint8)
        image[8:13, 3:18] = [100, 200, 230]
        bank = templates(np.stack([image, image[::-1, ::-1]]), steps=4)
        allowed = image[:, :, 0] > 0
        score, mask = match(image, allowed, bank)
        self.assertAlmostEqual(score, 1, places=5)
        np.testing.assert_array_equal(mask, allowed)
        opposite, _ = match(image, ~allowed, bank)
        self.assertLess(opposite, score)

    def test_island(self):
        mask = np.zeros((10, 20), bool)
        self.assertFalse(largest(mask).any())
        mask[4:7, 5:7] = True
        mask[2, 1] = True
        self.assertEqual(largest(mask).sum(), 6)

    def test_protect_prior(self):
        model = VisibleSurplus(None, None, None, [0.9, 0.93, 0.95])
        prior = np.ones((5, 5), bool)
        part = np.eye(5, dtype=bool)
        for a, b, expected in [
            (0.96, 0.92, prior),
            (0.96, 0.6, part),
            (0.8, 0.4, prior),
        ]:
            model.observe = Mock(return_value=(a, b, {"original": prior, "part": part}))
            self.assertIs(model.predict(None, prior), expected)
            self.assertIs(model.predict(None, part), part)
        self.assertAlmostEqual(limit_for(model.limits), 0.85)

    def setUp(self):
        self.prior = {
            "logical_anomalies/a": [5, 5, 7],
            "good/b": [0, 0, 0],
            "structural_anomalies/c": [3, 3, 7],
        }
        options = {
            "original": [3, 7],
            "remaining": [3, 5],
            "largest": [3, 4],
            "neural": [3, 4],
            "part": [3, 3],
        }
        self.data = {
            "limits": [0.9, 0.91, 0.95],
            "images": {
                "logical_anomalies/a": [5, [5, 7], [5, 7], None],
                "good/b": [0, [0, 0], [0, 0], None],
                "structural_anomalies/c": [3, [3, 7], [3, 3], [0.92, 0.72, options]],
            },
        }

    def test_replay(self):
        results = evaluate(self.prior, self.data)
        self.assertEqual(results["part_1.5"]["structural_anomalies"]["dice"], 100)
        self.assertEqual(results["part_1.5"]["changed"], ["structural_anomalies/c"])

    def test_invalid_subset(self):
        self.data["images"]["structural_anomalies/c"][3][2]["part"] = [1, 4]
        with self.assertRaises(ValueError):
            evaluate(self.prior, self.data)

    def test_different_decision(self):
        self.data["images"]["structural_anomalies/c"][2] = [3, 7]
        with self.assertRaises(ValueError):
            evaluate(self.prior, self.data)

    def test_flat_reference_abstains(self):
        self.assertEqual(templates(np.ones((4, 11, 11, 3), np.uint8)), [])

    def test_unrelated_route(self):
        from unittest.mock import patch

        from normal_parts.recolored_parts import SurplusFallback

        with patch("normal_parts.stable_detail.DetailFallback.learn") as fit:
            fit.return_value.composition.route = "context"
            original = np.eye(2, dtype=bool)
            fit.return_value.predict.return_value = original
            self.assertIs(SurplusFallback.learn(None, None, 42).predict(None), original)
