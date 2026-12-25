import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.origin_inventory import OriginInventory
from normal_parts.origin_inventory_results import compare


class OriginInventoryTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((3, 4, 3), np.uint8)
        self.local = np.zeros((3, 4), bool)
        self.local[0] = True
        self.extra = np.zeros_like(self.local)
        self.extra[-1] = True
        self.model = OriginInventory(
            SimpleNamespace(masks=lambda im: {"local": self.local, "both": self.local}),
            SimpleNamespace(locate=lambda im: (np.ones((4, 2)), np.ones(4))),
            SimpleNamespace(
                net=SimpleNamespace(limit=1.0),
                predict=lambda im, row: (self.extra, 0.6),
            ),
            None,
            None,
        )

    def test_inventory_requires_confidence(self):
        m = self.model.masks(self.image)
        np.testing.assert_array_equal(m["strict"], self.local)
        np.testing.assert_array_equal(m["inventory"], self.local | self.extra)
        np.testing.assert_array_equal(m["complete"], m["inventory"])

    def test_substitute_only_on_empty(self):
        self.model.substitution = SimpleNamespace(
            masks=lambda im: {"supported": self.extra}
        )
        self.model.inventory.predict = lambda im, row: None
        np.testing.assert_array_equal(self.model.predict(self.image, None), self.local)
        self.model.origin.masks = lambda im: {}
        np.testing.assert_array_equal(self.model.predict(self.image, None), self.extra)
        self.model.substitution = None
        np.testing.assert_array_equal(
            self.model.predict(self.image, self.local), self.local
        )

    def test_replay_rejects_changed_normal_fit(self):
        candidates = {
            str(k): {"agreement": 0.1, "sizes": [2] * k, "variable": [False] * k}
            for k in range(2, 9)
        }
        base = {"candidates": candidates, "selected": None}
        with self.assertRaises(ValueError):
            compare({"x": [1, 1, 1]}, base, base | {"selected": 4})
