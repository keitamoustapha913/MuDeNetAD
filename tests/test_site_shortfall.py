import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_shortfall as sf


class ShortfallTest(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:49, :106]
        self.axes = np.stack([np.stack([x * 2 + 10, y + i * 60], -1) for i in range(2)])
        span = SimpleNamespace(
            weak=1.0,
            limits=(np.array([57, 85]), 7, 2.4),
            dense=(None, None, None, 19, []),
            partner=None,
        )
        self.t = SimpleNamespace(
            span=span, head=(0, 9, 13, 31), bounds=(59, 16, 27, 19)
        )
        self.pop = SimpleNamespace(count=1, radius=10, cutoff=4)
        self.empty = np.zeros((120, 240), bool)

    def test_project_compact_part_on_axis(self):
        peaks = np.array([[7.0, 114, 26]])
        self.assertEqual(sf.obstruction(self.axes[0], 57, self.pop, peaks), 42)
        self.assertEqual(
            sf.obstruction(self.axes[0, ..., ::-1], 57, self.pop, peaks[:, [0, 2, 1]]),
            42,
        )

    def test_reject_beside_beyond_weak_or_degenerate(self):
        for p in ([7, 114, 36], [7, 130, 24], [7, 70, 24], [3, 114, 24]):
            self.assertIsNone(sf.obstruction(self.axes[0], 57, self.pop, np.array([p])))
        self.assertIsNone(
            sf.obstruction(self.axes[0] * 0, 57, self.pop, np.array([[7.0, 114, 26]]))
        )

    def run_pair(self, lengths, learned=(85, 57), scores=(3.0, 2.0, 0.0), prior=None):
        record = np.array(scores), np.array(lengths), self.axes
        with (
            patch.object(sf.extent_dense, "observe", return_value=record),
            patch.object(sf, "align", return_value=(self.axes, np.array(lengths))),
            patch.object(sf, "predict", return_value=learned),
            patch.object(sf.extent_dense, "outline", return_value=self.empty),
        ):
            return sf.options(
                self.t, None, None, self.empty if prior is None else prior
            )

    def test_partner_controls_expected_length(self):
        _, _, c = self.run_pair([39, 57])
        self.assertTrue(c[24, 170])
        self.assertFalse(c[84, 170])
        _, _, c = self.run_pair([39, 85], (57, 85))
        self.assertTrue(c[24, 113])
        self.assertFalse(c[24, 170])

    def test_reject_extrapolation(self):
        _, _, c = self.run_pair([39, 85], (1000, 57))
        self.assertFalse(c[24, 170])
        self.assertFalse(c.any())

    def test_no_repair_when_ambiguous(self):
        for lengths in ([57, 85], [1, 85], [40, 42], [39, 73]):
            self.assertFalse(any(x.any() for x in self.run_pair(lengths)))
        for scores in ((3, 2, 2.5), (3, 0.1, 0)):
            self.assertFalse(
                any(x.any() for x in self.run_pair([39, 85], scores=scores))
            )

    def test_keep_unrelated_alarms(self):
        m = self.empty.copy()
        m[:4, :4] = True
        self.assertTrue(all(x is m for x in self.run_pair([39, 85], prior=m)))
