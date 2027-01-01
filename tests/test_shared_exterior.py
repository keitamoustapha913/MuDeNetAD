import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.shared_exterior import (
    Exterior,
    channels,
    connected,
    departure,
    reference,
)


class TestExterior(unittest.TestCase):
    def test_select_only_connected_change(self):
        z = np.zeros((32, 32))
        z[3:7, 5:14] = 2
        z[17:25, 17:25] = 2
        start = np.zeros_like(z, bool)
        start[4, 5] = True
        found = connected(z, start, 1)
        self.assertTrue(found[6, 13])
        self.assertFalse(found[18, 18])
        self.assertFalse(connected(z, ~(z > 0), 1).any())

    def test_darkening_and_color(self):
        x = np.full((6, 6, 3), 100, dtype="f")
        ref = reference(channels(x)[None])
        self.assertFalse(departure(channels(x / 2), ref).any())
        x[:, :, 0] = 0
        self.assertGreater(departure(channels(x), ref).min(), 3)

    @patch("normal_parts.shared_exterior.register")
    def test_template_rejects_replacement(self, register):
        x = np.zeros((30, 30, 3), "f")
        ref = reference(channels(x)[None])
        outside = np.ones((30, 30), bool)
        outside[15:] = False
        model = SimpleNamespace(scores=lambda _: (0, 0, 0, 0, 50), local_limit=5)
        detector = Exterior(
            model, ref, [ref], outside, outside, ~np.zeros_like(outside), 3
        )
        x[7:22, 10:20] = 200
        register.return_value = (x, (0, 0))
        prior = np.zeros((120, 120), bool)
        prior[1, 1] = True
        result = detector.options(None, prior)
        self.assertTrue(result["unverified"][75, 50])
        self.assertIs(result["complete"], prior)
        model.local_limit = 60
        result = detector.options(None, prior)
        self.assertTrue(result["complete"][75, 50])
        self.assertFalse(result["outside"][75, 50])
        self.assertEqual(prior.sum(), 1)

    def test_no_candidate(self):
        self.assertIsNone(Exterior.learn(None, [], []))
        parts = SimpleNamespace(body=np.ones((20, 20), "B"))
        self.assertIsNone(Exterior.learn(parts, [np.zeros((80, 80, 3), "B")], []))
