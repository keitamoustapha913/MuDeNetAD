import unittest

import numpy as np

from normal_parts.familiar import accept, distance, limits, predict
from normal_parts.familiar_results import replay


class FamiliarTests(unittest.TestCase):
    def test_motion_changes_only_nearby_match(self):
        field = np.zeros((20, 20, 2), "f")
        field[0, 0] = [3, 4]
        ref = np.zeros_like(field)
        ref[16, 16] = field[0, 0]
        mask = np.zeros((40, 40), bool)
        mask[:2, :2] = True
        self.assertEqual(distance(field, mask, [ref]), [0.0, 5.0])
        self.assertEqual(distance(field, mask, [np.roll(ref, 1, axis=0)]), [5.0, 5.0])

    def test_average_nearest_across_different_photos(self):
        field = np.zeros((20, 20, 2), "f")
        field[0, 0] = [3, 4]
        field[-1, -1] = [7, 0]
        ref = field.copy()
        ref[0, 0] = 0
        mask = field[:, :, 0] > 0
        self.assertEqual(distance(field, mask, [ref]), [2.5, 2.5])
        self.assertEqual(distance(field, mask, [ref, field]), [0.0, 0.0])

    def test_limits_are_strict(self):
        cut = limits([[1, 4], [2, 3]])
        self.assertFalse(accept([2, 5], cut))
        self.assertTrue(accept([2, 5], cut, "fixed"))
        self.assertTrue(accept([2.01, 3], cut))
        for bad in ([], [[np.nan, 1]], [[2, -1]]):
            with self.assertRaises(ValueError):
                limits(bad)

    def test_existing_prediction_preserved(self):
        prior = np.ones((5, 5), bool)
        self.assertIs(predict([], [], [], [], None, prior), prior)

    def test_gate_independent_of_truth(self):
        rows = {
            "a": {"good/0": [0, 0, 0], "damage/1": [8, 0, 0], "damage/2": [8, 0, 0]}
        }
        rec = {
            "a": {
                "images": {
                    k: [t, [1.1, 0.5], [[min(4, t), 6], [min(2, t), 2]]]
                    for k, (t, _, _) in rows["a"].items()
                }
            }
        }
        data = {
            "a": {
                "cal": [[1.0, 5.0]],
                "images": {
                    "good/0": [2.0, 3.0],
                    "damage/1": [2.0, 3.0],
                    "damage/2": [0.5, 6.0],
                },
            }
        }
        self.assertEqual(
            [v[2] for v in replay(rows, rec, data)["a"].values()], [6, 6, 0]
        )
        self.assertEqual(
            [v[2] for v in replay(rows, rec, data, "fixed")["a"].values()], [0, 0, 6]
        )
        del data["a"]["images"]["good/0"]
        with self.assertRaises(ValueError):
            replay(rows, rec, data)

    def test_inference_requires_unusual_features_and_overlapping_regions(self):
        from unittest.mock import patch

        im = np.zeros((8, 8, 3), "uint8")
        prior = np.zeros((8, 8), bool)
        mask = prior.copy()
        mask[:2, :2] = True

        class Net:
            net = None

        with (
            patch("normal_parts.familiar.candidates") as propose,
            patch("normal_parts.familiar.encode", return_value=np.ones((4, 4, 2), "f")),
        ):
            propose.return_value = ([1.1, 0.4], mask, mask)
            args = ([Net(), Net()], [np.zeros((4, 4, 2), "f")], [])
            self.assertTrue(predict(*args, [1.0, 1.0], im, prior).any())
            self.assertFalse(predict(*args, [2.0, 1.0], im, prior).any())
            propose.return_value = ([1.1, 0.4], mask, prior)
            self.assertFalse(predict(*args, [1.0, 1.0], im, prior).any())
