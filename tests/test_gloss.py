import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.gloss import Gloss, simulate


class GlossTests(unittest.TestCase):
    def test_requires_both_views(self):
        obj = Gloss()
        m = np.ones((4, 4), bool)
        lights = np.zeros_like(m)
        lights[:2] = True
        obj.lights = Mock(return_value=lights)
        obj.reject = Mock(return_value=True)
        self.assertIs(obj.predict(None, m), m)
        obj.reject.assert_not_called()
        lights[2, 0] = True
        self.assertFalse(obj.predict(None, m).any())
        obj.reject.return_value = False
        self.assertIs(obj.predict(None, m), m)

    def test_empty_vote_skips_scan(self):
        m = np.zeros((4, 4), bool)
        self.assertIs(Gloss().predict(None, m), m)

    def test_paired_examples_reproducible(self):
        images = np.full((2, 128, 128, 3), 70, np.uint8)
        x = np.stack(list(simulate(images, 5, 3)))
        np.testing.assert_array_equal(x, np.stack(list(simulate(images, 5, 3))))
        self.assertEqual(x.shape, (6, 16))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x[::2] != x[1::2]).any())
