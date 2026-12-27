import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.recount import Recount, accept
from normal_parts.recount_results import replay


class RecountTests(unittest.TestCase):
    def test_require_complete_familiar_population(self):
        self.assertTrue(accept([True, 0, 0, 0], 0))
        for stats in (
            [False, 1, -1, -1],
            [True, -1, -1, -1],
            [True, 1, 1, -1],
            [True, 1, -1, 1],
        ):
            self.assertFalse(accept(stats, 0))
        self.assertFalse(accept([True, 1, -1, -1], 1))
        self.assertTrue(accept([True, 1, -1, 1], 0, "support"))

    def test_replay_preserves_nonempty_and_rejects_bad_candidates(self):
        rows = {"a": {"a": [5, 0, 0], "b": [5, 1, 2]}}
        entry = [5, [True, 1, -1, -1], {"free": [4, 6], "area": [5, 10]}]
        data = {"a": {"images": dict.fromkeys(rows["a"], entry)}}
        self.assertEqual(replay(rows, data)["a"], {"a": [5, 4, 6], "b": [5, 1, 2]})
        self.assertEqual(replay(rows, data, "area")["a"]["a"], [5, 5, 10])
        entry[2]["area"][0] = 6
        with self.assertRaises(ValueError):
            replay(rows, data)

    def test_same_total_wrong_types_independent_of_order(self):
        points = np.array([[0, 0, 0.9], [0, 0, 0.8], [0, 0, 0.7], [0, 0, 0.1]])
        views = np.zeros((4, 4, 3))
        types = SimpleNamespace(
            expected=np.array([1, 2]), identify=lambda x: (x[:, :, 0].astype(int), None)
        )
        model = SimpleNamespace(
            types=types,
            bank=SimpleNamespace(query=lambda x: (np.zeros(len(x)), None)),
            distance=1,
            observe=lambda im: (points, views),
            floor=0.6,
            spare=0.2,
        )
        inspector = Recount(
            model, SimpleNamespace(extract=lambda im: (np.ones_like(im), None))
        )
        empty = np.zeros((2, 2), bool)
        for labels in ([0, 1, 1], [1, 1, 0], [1, 0, 1]):
            views[:, :, 0] = np.array([*labels, 0])[:, None]
            self.assertIs(inspector.predict(empty, empty), empty)
        views[0] = 0
        self.assertTrue(inspector.predict(empty, empty).all())
