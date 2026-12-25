import unittest

import numpy as np
import torch

from normal_parts.attachment_layout import AttachmentLayout
from normal_parts.attachment_path import AttachmentPath, contact, learn_window
from normal_parts.compatibility import Compatibility


class PathTests(unittest.TestCase):
    def setUp(self):
        tables = {(0, 1): np.arange(3), (1, 0): np.arange(3)}
        self.layout = AttachmentLayout(
            np.array([3]), np.array([60]), Compatibility(tables, 2), 1.0
        )
        self.boxes = np.array(
            [[20.0, 50.0, 20.0, 70.0, 0.0], [110.0, 50.0, 20.0, 70.0, 0.0]]
        )
        self.mask = np.zeros((100, 130), "uint8")
        self.path = AttachmentPath(np.array([3.0, 7.0, 3.0]), None)
        self.kinds = np.zeros(2, int)

    def test_conflict_only_marks_supported_alternatives(self):
        self.assertTrue(
            self.path.mark(
                self.mask, self.layout, self.boxes, self.kinds, np.array([-20, 20])
            )
        )
        self.assertTrue(self.mask[30, 65] and self.mask[70, 65])
        self.assertFalse(self.mask[50, 65])
        self.assertTrue(self.mask[36, 65])
        self.assertFalse(self.mask[36, 31])

    def test_absence_uses_prediction_in_both_directions(self):
        self.layout.relation.tables[1, 0][1] = -1
        self.assertTrue(self.path.mark(self.mask, self.layout, self.boxes, self.kinds))
        self.assertTrue(self.mask[30, 65] and self.mask[70, 65])
        self.assertFalse(self.mask[50, 65])

    def test_incomplete_or_matching_evidence_leaves_mask_alone(self):
        self.mask[4, 4] = 1
        for offsets in ([0.0, 0.0], [-50.0, 20.0]):
            self.assertFalse(
                self.path.mark(
                    self.mask, self.layout, self.boxes, self.kinds, np.array(offsets)
                )
            )
        self.layout.relation.tables[0, 1][2] = -1
        self.assertFalse(
            self.path.mark(
                self.mask, self.layout, self.boxes, self.kinds, np.array([-20, 20])
            )
        )
        self.assertEqual(self.mask.sum(), 1)

    def test_rotated_contact(self):
        box = np.array([50, 50, 20, 60, 90])
        np.testing.assert_allclose(contact(box, 0, 3, 60, 0), [70, 60])
        np.testing.assert_allclose(contact(box, 1, 3, 60, 0), [70, 40])

    def test_learn_spread_from_curved_normal_examples(self):
        def samples(n):
            for i in range(n):
                im = np.zeros((*self.mask.shape, 3), "uint8")
                membership = np.zeros_like(self.mask, bool)
                y = 30 + (i % 3) * 20
                membership[y - 2 : y + 3, 30:101] = True
                membership[y - 6 : y + 7, 53:78] = True
                yield im, self.boxes, self.kinds, np.full(2, i % 3), membership

        model = AttachmentPath.learn(self.layout, samples(30), samples(6), 42)
        self.assertIsNone(model.window)
        self.assertGreater(model.spread[16], model.spread[1])
        self.assertIsNone(AttachmentPath.learn(self.layout, samples(4), [], 42))

    def test_window_moves_with_the_visual_cue(self):
        for start in (5, 25):
            blank = np.zeros((16, 48, 3), "uint8")
            signal = blank.copy()
            signal[4:12, start : start + 10] = 255
            rows = [(signal, True), (blank, False)] * 18
            state = torch.random.get_rng_state()
            window = learn_window(rows, rows[:10], 42)
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            np.testing.assert_allclose(window.mean(0), [(start + 5) / 48, 0], atol=0.04)
            self.assertIsNone(learn_window(rows, [(blank, False)] * 10, 42))

    def test_equal_color_histograms_still_allow_local_predictions(self):
        # The same two colors exchange positions when the attachment moves.
        a = np.zeros((16, 48, 3), "uint8")
        b = a.copy()
        a[4:12, 5:17] = 220
        b[4:12, 28:40] = 220
        rows = [(a, True), (b, False)] * 18
        window = learn_window(rows, rows[:10], 7)
        self.assertIsNotNone(window)
        self.assertLess(np.ptp(window[:, 0]), 0.35)
        self.assertIsNone(learn_window(rows, [(p, not y) for p, y in rows[:10]], 7))
