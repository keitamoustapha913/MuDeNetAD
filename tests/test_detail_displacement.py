import unittest

import numpy as np
import torch

from normal_parts.detail_displacement import Displacement, nearby, planes
from normal_parts.detail_displacement_results import audit
from normal_parts.fixed_detail import reference


class TestDisplacement(unittest.TestCase):
    def test_jitter(self):
        im = np.zeros((80, 80, 3), np.uint8)
        im[:, 40:45] = 200
        shifted = np.roll(im, 2, axis=1)
        train = np.stack([planes(im), planes(shifted)])
        ref = reference(train)
        low = nearby(train, ref)
        check = Displacement(ref, torch.nn.Linear(8, 1), [im, shifted], low)
        self.assertNotIn("half", check.predict(shifted))
        broken = im.copy()
        broken[20:60, 40:45] = 0
        self.assertTrue(check.predict(broken)["half"][40, 42])

    def test_polarity(self):
        x = np.zeros((40, 60, 3), np.uint8)
        x[:, 20:24] = 255
        a = np.stack([planes(x)])
        b = np.stack([planes(255 - x)])
        self.assertAlmostEqual(
            float(nearby(a, reference(a))[20, 21]),
            float(nearby(b, reference(b))[20, 21]),
            places=4,
        )

    def test_audit(self):
        def row(v):
            return {
                "42": {
                    "product": {
                        "limits": {"learned": 1},
                        "images": {"img": [10, {"learned": [v, 12]}]},
                    }
                }
            }

        audit(row(5), row(5))
        with self.assertRaises(ValueError):
            audit(row(2), row(5))

    def test_preserve_deficit(self):
        from unittest.mock import Mock, patch

        from normal_parts.detail_displacement import DetailInspector

        x = np.zeros((80, 80, 3), np.uint8)
        prior = np.ones((80, 80), bool)
        new = np.eye(80, dtype=bool)
        quantity, detail = Mock(), Mock()
        inspector = DetailInspector(None, quantity, detail)
        with patch("normal_parts.fine_quantities.encode", return_value=[None]):
            quantity.maps.return_value = ({"base_signed": prior}, {"base": True})
            self.assertIs(inspector.predict(x), prior)
            detail.predict.assert_not_called()
            detail.predict.return_value = {"absent_expanded": new}
            for info in ({"base": False}, {}):
                quantity.maps.return_value = ({"base_signed": prior}, info)
                self.assertIs(inspector.predict(x), new)
