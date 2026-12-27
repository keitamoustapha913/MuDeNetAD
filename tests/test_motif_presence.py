import unittest

import numpy as np

from normal_parts.motif_presence import place
from normal_parts.motif_presence_results import replay


class TestPresence(unittest.TestCase):
    def test_image_edges(self):
        a = np.ones((5, 5), bool)
        for center in [(0, 0), (9, 9), (0, 9), (9, 0)]:
            out = place((10, 10), center, a)
            self.assertEqual(out.sum(), 9)
        self.assertEqual(place((10, 10), (5, 5), a).sum(), 25)

    def test_limits(self):
        rows = {"a": {"p": [50, 0, 0]}}
        prior = {"a": {"images": {"p": [50, {"short": [40, 100]}]}}}
        records = {
            "a": {"limits": [-1, 1], "images": {"p": [0, {"material": [25, 30]}]}}
        }
        self.assertEqual(
            replay(rows, prior, records, "spare", "material")["a"]["p"], [50, 25, 30]
        )
        self.assertEqual(
            replay(rows, prior, records, "mid", "material")["a"]["p"], [50, 40, 100]
        )
        self.assertEqual(replay(rows, prior, records, "spare", "prior"), rows)
        records["a"]["images"].clear()
        with self.assertRaises(ValueError):
            replay(rows, prior, records, "mid", "material")

    def test_inference_routes(self):
        from unittest.mock import Mock
        from normal_parts.motif_presence import PresenceInspector

        prior, model = Mock(), Mock()
        im = object()
        inspector = PresenceInspector(prior, model)
        model.spare = 0.5
        prior.partition.masks.return_value = {"short": "broad"}
        for score, expected in [(0.5, "broad"), (0.51, "local")]:
            model.inspect.return_value = score, {"material": "local"}
            self.assertEqual(inspector.predict(im), expected)
        prior.partition.masks.return_value = {"layout_confident": "inventory"}
        self.assertEqual(inspector.predict(im), "inventory")
        prior.partition.masks.return_value = {}
        self.assertEqual(inspector.predict(im), prior.prior.predict.return_value)
        self.assertEqual(
            PresenceInspector(prior, None).predict(im), prior.predict.return_value
        )
