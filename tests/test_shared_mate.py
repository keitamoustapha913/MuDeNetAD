import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.shared_mate import Mate, MateReview, choose, midvals
from normal_parts.shared_mate_control import modal


class MateTests(unittest.TestCase):
    def test_inventory(self):
        sets = [[0, 1], [1, 0], [1], [0, 0], [0, 1]]
        self.assertEqual(modal(sets, 2, 2)[0].tolist(), [1, 1])

    def test_duplicate_only_fills_empty(self):
        self.assertEqual(choose(0, {"duplicate": 1}), "duplicate")
        self.assertIsNone(choose(1, {"duplicate": 1}))
        self.assertIsNone(choose(0, {"raw": 1}))
        self.assertEqual(choose(5, {"raw": 1, "vacant": 1}), "vacant")

    def test_inactive(self):
        self.assertIsNone(Mate.learn([], [], 1))
        m = np.ones((4, 4), bool)
        self.assertIs(
            MateReview(SimpleNamespace(predict=lambda im: m), None).predict(None), m
        )

    def test_reference(self):
        images = np.full((1, 80, 80, 3), 130, "B")
        rows = [np.array([[42, 15, 40, 40, 0, level] for level in [90, 100, 110]])]
        np.testing.assert_array_equal(midvals(images, rows, np.array([42, 60])), [130])

    def test_occupied_excluded(self):
        model = Mate(
            7,
            None,
            ({7: ((None, 2, 1), None)}, {7: {"limit": 1}}, np.array([10, 20]), 4, None),
            100,
        )
        m = np.ones((6, 6), bool)
        with (
            patch("normal_parts.shared_mate.lr.short.observe", return_value=None),
            patch("normal_parts.shared_mate.lr.measure", return_value=(2, None)),
            patch(
                "normal_parts.shared_mate.lr.masks", return_value=([1, 0], [0, 1], [m])
            ),
        ):
            self.assertEqual(
                list(dict(model.options(np.full((6, 6, 3), 160, "B")))), ["raw"]
            )

    def test_nonempty_replacement(self):
        m = np.eye(4, dtype=bool)
        prior = SimpleNamespace(predict=lambda im: m)
        model = SimpleNamespace(options=lambda im: [("vacant", ~m)])
        np.testing.assert_array_equal(MateReview(prior, model).predict(None), ~m)
