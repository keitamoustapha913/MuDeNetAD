import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.junction import (
    Junction,
    JunctionInspector,
    choose,
    displacement,
    observe,
    positions,
)
from normal_parts.junction_results import compare, disagreement


def pair(gap=0):
    image = np.zeros((100, 220, 3), np.uint8)
    image[20:80, 10:60] = image[20:80, 160:210] = 220
    image[55:65, 60 + gap : 160] = (40, 50, 220)
    return image


class TestJunction(unittest.TestCase):
    def test_distance_follows_observed_tip(self):
        full = observe(pair(), (10, 8, 2), 4)
        partial = observe(pair(16), (10, 8, 2), 4)
        self.assertAlmostEqual(partial[0].gap - full[0].gap, 16, delta=1)
        self.assertAlmostEqual(partial[1].gap, full[1].gap)
        np.testing.assert_allclose(displacement(*full, full[0].offset), 0, atol=1)
        self.assertFalse(observe(np.zeros_like(pair()), (10, 8, 2), 4))

    def test_negative_positions_must_be_observed_on_similar_shapes(self):
        end = observe(pair(), (10, 8, 2), 4)[0]
        examples = np.array(
            [[end.box[3], end.offset], [end.box[3] * 2, -end.offset], [end.box[3], -14]]
        )
        self.assertFalse(list(positions(end, 4, examples[:2])))
        self.assertEqual(
            list(positions(end, 4, examples)), [(end.offset, True), (-14, False)]
        )

    def test_rotate_gap_back_to_original_image(self):
        limits = {
            "margin": 0,
            "gap": 5,
            "window": [[0.4, -0.2], [0.5, -0.2], [0.5, 0.2], [0.4, 0.2]],
        }
        model = Junction((10, 8, 2), 0, 4, limits, np.zeros((9, 7)))
        mask = model.masks(pair(16))["gap"]
        self.assertTrue(mask[:, 60:76].any())
        self.assertFalse(mask[:, 110:].any())
        model.turn = 1
        rotated = model.masks(np.rot90(pair(16), -1))["gap"]
        np.testing.assert_array_equal(np.rot90(rotated), mask)

    def test_competing_evidence(self):
        self.assertIsNone(choose(100, 100, {"side", "matched"}))
        self.assertIsNone(choose(10, 100, {"gap"}))
        self.assertEqual(choose(0, 100, {"gap"}), "gap")
        self.assertEqual(choose(20, 100, {"side", "matched"}), "matched")
        self.assertIsNone(Junction.learn([], [], None, 42))
        prior = Mock()
        prior.predict.return_value = np.zeros((20, 30), bool)
        self.assertIs(
            JunctionInspector(prior, None, None).predict(None),
            prior.predict.return_value,
        )

    def test_replay_guards_counts_and_coverage(self):
        limits = {
            "margin": 1,
            "gap": 3,
            "window": [[0.3, -0.2], [0.5, -0.2], [0.5, 0.2], [0.3, 0.2]],
            "envelope": [1] * 64,
        }
        record = {
            "pixels": 100,
            "limits": limits,
            "images": {"a": [20, {"gap": [9, 10]}]},
        }
        loose = {"pixels": 100, "images": {"a": [20, {}]}}
        prior = {"a": [20, 0, 0]}
        self.assertEqual(compare(prior, record, loose)["selected"]["a"], [20, 9, 10])
        with self.assertRaises(ValueError):
            compare({}, record, loose)
        with self.assertRaises(ValueError):
            compare({"a": [14, 0, 0]}, record, loose)
        limits["envelope"][0] = float("nan")
        with self.assertRaises(ValueError):
            compare(prior, record, loose)

    def test_one_run_only_counts_include_missed_predictions(self):
        a = {"g/1": [0, 0, 10], "s/1": [8, 0, 0], "s/2": [8, 0, 10], "s/3": [8, 3, 7]}
        b = {"g/1": [0, 0, 0], "s/1": [8, 3, 6], "s/2": [8, 0, 0], "s/3": [8, 5, 9]}
        counts = disagreement(a, b)
        self.assertEqual(counts["g"]["predicted"], 10)
        self.assertEqual(
            counts["s"], {"one_only": 2, "overlap": 1, "predicted": 16, "correct": 3}
        )
        self.assertEqual(counts, disagreement(b, a))
        with self.assertRaises(ValueError):
            disagreement(a, {})
