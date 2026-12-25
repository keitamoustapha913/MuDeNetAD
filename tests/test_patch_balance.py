import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.patch_balance import BalancedPatches, balance, moments
from normal_parts.patch_balance_results import compare


class PatchBalanceTests(unittest.TestCase):
    def test_correct_linear_change(self):
        image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3) + 30
        np.testing.assert_allclose(
            balance(image * 2 + 10, moments(image)), image, atol=1e-4
        )

    def test_flat_channels(self):
        image = np.zeros((8, 8, 3), np.uint8)
        out = balance(image, np.array([[1, 2, 3], [20, 30, 40]], dtype="f"))
        np.testing.assert_array_equal(out, np.broadcast_to([1, 2, 3], image.shape))

    def test_alarm_needs_both_views_at_same_pixel(self):
        model = Mock()
        model.baseline = np.zeros((8, 8), np.float32)
        raw = model.baseline.copy()
        changed = raw.copy()
        raw[1, 1] = changed[6, 6] = 5
        raw[3, 3] = changed[3, 3] = 4
        raw[3, 4] = changed[3, 4] = 0.3
        model.model.field.side_effect = [raw, changed]
        detector = BalancedPatches(
            model, np.ones((2, 3)), dict.fromkeys(("raw", "balanced", "both"), 2.0)
        )
        masks = detector.masks(np.zeros((8, 8, 3), np.uint8))
        self.assertEqual(masks["raw"].sum(), 3)
        self.assertEqual(masks["stable"].sum(), 2)
        self.assertEqual(masks["core"].sum(), 1)
        self.assertTrue(masks["core"][3, 3])

    def test_replay_checks_control_and_coverage(self):
        base = {"a": [8, 0, 0], "b": [3, 1, 1]}
        old = {
            "limits": {"0.98": 1},
            "images": {"a": [8, {"0.98": [2, 6]}], "b": [3, {}]},
        }
        data = {
            "limits": dict.fromkeys(("raw", "balanced", "both"), 1),
            "reference": [[1] * 3] * 2,
            "images": {
                "a": [8, {"raw": [2, 6], "stable": [1, 4], "core": [1, 2]}],
                "b": [3, {"balanced": [3, 3]}],
            },
        }
        out = compare(base, old, data)
        self.assertEqual(out["balanced"], base)
        self.assertEqual(out["stable"]["a"], [8, 1, 4])
        data["images"]["a"][1]["core"] = [0, 4]
        with self.assertRaises(ValueError):
            compare(base, old, data)
        data["images"]["a"][1]["core"] = [1, 2]
        data["images"]["a"][1]["raw"] = [3, 6]
        with self.assertRaises(ValueError):
            compare(base, old, data)
        data["images"].pop("a")
        with self.assertRaises(ValueError):
            compare(base, old, data)
