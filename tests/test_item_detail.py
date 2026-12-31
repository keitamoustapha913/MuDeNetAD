import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import item_detail as model
from normal_parts.item_detail_results import combine


class ItemDetailTests(unittest.TestCase):
    def test_require_native_resolution_along_both_axes(self):
        self.assertTrue(model.resolved((192, 256), (96, 128), 24))
        self.assertFalse(model.resolved((191, 256), (96, 128), 24))
        self.assertFalse(model.resolved((192, 255), (96, 128), 24))

    def test_healthy_peak_penalty_and_views_are_separate(self):
        v = np.array([2.0, 1.0, 3.0, 1.0, 2.0])
        self.assertEqual(
            model.decisions(v, np.ones(5)), (True, True, False, True, False)
        )
        v[0], v[1] = 1, 2
        self.assertFalse(model.decisions(v, np.ones(5))[2])

    def test_unavailable_frame_is_ignored(self):
        images = np.zeros((2, 128, 128, 3), "B")
        frames = np.ones((2, 2, 2, 3), "f")
        frames[0] = np.nan
        scores = np.ones((2, 2, 48, 48), "f")
        masks = np.ones((128, 128), bool)
        with (
            patch.object(model, "crops", return_value=(None, frames)),
            patch.object(
                model, "evidence", return_value=(np.ones((2, 5)), scores, [None, None])
            ),
            patch.object(model.dep, "outline", return_value=masks),
        ):
            result = model.proposals(images, [(None, (2, 24), None, None, np.zeros(5))])
        self.assertEqual(result[0], {})
        self.assertEqual(set(result[1]), set(range(5)))

    def test_second_model_fills_only_empty_predictions(self):
        empty = np.zeros((8, 8), bool)
        image = np.zeros((8, 8, 3), "B")
        hit = ~empty
        with (
            patch.object(model, "learn", side_effect=[[42], [7]]),
            patch.object(model, "proposals", side_effect=[[{}], [{2: hit}]]) as calls,
        ):
            predict = model.inspector(None, 42)
            self.assertIs(predict(image, empty), hit)
            self.assertIs(predict(image, hit), hit)
            self.assertEqual(calls.call_count, 2)

    def test_replay_priority_and_validation(self):
        base = {"x": (10, [[0, 0]])}

        def report(pair):
            return {
                "models": [[2, 24, [0] * 5]],
                "test": {"x": [None, None, pair, None, None]},
            }

        a = report([10, 4, 8])
        b = report([10, 6, 9])
        self.assertEqual(combine(base, a, b)["x"][1][-1], [4, 8])
        a["test"].clear()
        self.assertEqual(combine(base, a, b)["x"][1][-1], [6, 9])
        base["x"] = (10, [[0, 12]])
        self.assertEqual(combine(base, a, b)["x"][1][-1], [0, 12])
        with self.assertRaisesRegex(ValueError, "counts"):
            combine(base, a, report([10, 11, 15]))
