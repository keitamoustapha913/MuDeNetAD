import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.radial_profile import RadialInspector, correct, trace
from normal_parts.radial_results import replay


class RadialTest(unittest.TestCase):
    def test_trace_crosses_seam(self):
        signal = np.zeros((128, 160))
        expected = np.rint(48 + 4 * np.sin(np.arange(128) * 2 * np.pi / 128)).astype(
            int
        )
        signal[np.arange(128), expected] = 20
        np.testing.assert_array_equal(trace(signal, 48, 20), expected)

    def test_preserve_center_and_reject_poor_agreement(self):
        outer = np.zeros((80, 80), bool)
        outer[20:40, 20:40] = True
        inner = np.zeros_like(outer)
        inner[26:34, 26:34] = True
        prior = outer.copy()
        prior[20:22] = False
        prior[40:42, 20:40] = True
        with (
            patch(
                "normal_parts.radial_profile.outlines",
                return_value=[(None, 40, inner, outer)],
            ),
            patch("normal_parts.radial_profile.confidence", return_value=0.9),
        ):
            np.testing.assert_array_equal(correct(object(), None, prior), outer)
            self.assertIs(correct(object(), None, inner), inner)
        self.assertIs(correct(None, None, prior), prior)

    def test_inventory(self):
        prior = Mock()
        mask = np.ones((5, 5), bool)
        prior.predict.return_value = mask
        prior.inventory.predict.return_value = mask
        self.assertIs(RadialInspector(prior, object()).predict(None), mask)

    def test_counts_require_real_overlap(self):
        old = {"k": [10, 6, 8]}
        conf = dict.fromkeys(("42", "7", "13", "31"), 0.9)
        record = [40, 0.8, conf, [10, 7, 10], [10, 7, 10], [[10, 7, 10]] * 3]
        self.assertEqual(
            replay(old, {"k": [record]}, "42", 0.6, 40, 2)["k"], [10, 7, 10]
        )
        record[1] = 0.9
        with self.assertRaises(ValueError):
            replay(old, {"k": [record]}, "42", 0.6, 40, 2)
