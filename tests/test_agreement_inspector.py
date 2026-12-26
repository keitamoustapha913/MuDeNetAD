import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.agreement_inspector import STARTS, AgreementInspector, vote
from normal_parts.agreement_weight import analysis
from normal_parts.start_votes import histogram
from normal_parts.warning_cache import score


class AgreementTest(unittest.TestCase):
    def test_histogram_and_direct(self):
        rng = np.random.default_rng(42)
        for rate in (0.0, 0.05, 0.5, 0.9, 1.0):
            masks = rng.random((6, 16, 30)) < rate
            t = rng.random((16, 30)) < 0.25
            rows = analysis({"a": histogram(masks, t)})
            self.assertEqual(score(vote(masks), t), rows["median_0.4"]["a"])
            np.testing.assert_array_equal(vote(masks), vote(masks[::-1]))

    def test_no_agreement_does_not_fill_frame(self):
        masks = np.zeros((6, 8, 8), bool)
        for i, m in enumerate(masks):
            m[i, i] = True
        self.assertFalse(vote(masks).any())

    def test_downweight_disjoint_outliers(self):
        masks = np.zeros((6, 12, 12), bool)
        masks[:3, 2:6, 2:6] = True
        for i in range(3, 6):
            masks[i, 7, i] = True
        np.testing.assert_array_equal(vote(masks), masks[0])

    def test_fits_only_mobile(self):
        with patch("normal_parts.paired_detail.DetailInspector.learn") as fit:
            fit.return_value = Mock(route="material")
            single = AgreementInspector.learn(None, None, 42)
            self.assertEqual(len(single.models), 1)
            fit.reset_mock()
            fit.return_value = Mock(route="mobile")
            multi = AgreementInspector.learn(None, None, 42)
            self.assertEqual(len(multi.models), 6)
            self.assertEqual(tuple(c.args[2] for c in fit.call_args_list), STARTS)

    def test_wrong_inputs(self):
        with self.assertRaises(ValueError):
            vote([np.ones((10, 10), bool)] * 5)
        with self.assertRaises(ValueError):
            AgreementInspector([Mock(route="mobile"), Mock(route="material")])
