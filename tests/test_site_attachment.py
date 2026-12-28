import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_attachment import Attachment, detached


class AttachmentTest(unittest.TestCase):
    def setUp(self):
        self.b = SimpleNamespace(
            orient=lambda x: x,
            cut=100,
            width=6,
            depth=30,
            gap=80,
            pitch=20,
            heights=np.array([40]),
            pairs=[np.array([[0.25, 0.25], [0.75, 0.75]])],
            options=lambda im, span_cut: {},
        )
        self.im = np.zeros((100, 200, 3), "B")
        self.empty = np.zeros(self.im.shape[:2], bool)
        self.boxes = [(25, 30, 15, 40), (160, 30, 15, 40)]
        self.mask = np.zeros((100, 120), bool)
        self.mask[19:24, :24] = True
        self.mask[38:43, 24:] = True

    def test_partner_selects_expected_position(self):
        def draw(pts):
            return detached(
                self.empty.shape, self.b, self.boxes, self.mask, np.asarray(pts)
            )

        self.assertIsNone(draw([40, 40]))
        self.assertIsNone(draw([20, 75]))
        z = draw([20, 40])
        self.assertTrue(z[40, 25])
        self.assertFalse(z[60, 25])
        self.assertTrue(draw([20, 60])[60, 25])

    @patch("normal_parts.site_attachment.ends")
    @patch("normal_parts.site_attachment.measure")
    def test_first_complete_calibration(self, measure, ends):
        ends.return_value = self.boxes
        measure.side_effect = lambda im, boxes, cut: (
            self.mask,
            None if cut > 90 else np.array([40, 40]),
            None,
        )
        mdl = Attachment.learn(SimpleNamespace(bridge=self.b), [self.im])
        self.assertEqual(mdl.cut, 87.5)
        self.assertEqual(mdl.maximum, 5)
        measure.side_effect = lambda *a: None
        self.assertIsNone(Attachment.learn(SimpleNamespace(bridge=self.b), [self.im]))

    @patch("normal_parts.site_attachment.ends")
    @patch("normal_parts.site_attachment.measure")
    def test_small_middle_region_needs_excess_material(self, measure, ends):
        ends.return_value = [self.boxes[0], (95, 40, 20, 10), self.boxes[1]]
        measure.return_value = (self.mask, np.array([40, 40]), None)
        mdl = Attachment(self.b, 100, 5)
        self.assertFalse(mdl.options(self.im, self.empty)[-1].any())
        self.mask[50:55, :] = True
        self.assertEqual(mdl.options(self.im, self.empty)[-1].sum(), self.mask.sum())
        ends.return_value[1] = (95, 40, 20, 40)
        self.assertFalse(mdl.options(self.im, self.empty)[-1].any())

    def test_preserve_nonempty(self):
        self.assertIsNone(Attachment.learn(None, []))
        prior = ~self.empty
        self.assertIs(Attachment(self.b, 100, 5).options(self.im, prior)[-1], prior)
