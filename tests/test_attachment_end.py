import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.attachment_check import controls
from normal_parts.attachment_end import (
    AttachmentEnd,
    footprint,
    project,
    refine,
    segments,
)
from normal_parts.shared_inventory import SharedInventory


class AttachmentEndTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((200, 200, 3), "uint8")
        self.p = np.array([60.0, 100.0])
        self.q = np.array([150.0, 100.0])
        self.model = AttachmentEnd(1.0, 1, 0.9, (1.5, 2.0), 0.25)

    def test_learn_footprint_with_narrow_extension(self):
        v = np.zeros((81, 81), "uint8")
        v[25:55, 30:51] = 240
        v[35:45, 51:] = 180
        self.assertEqual(footprint([v, v, 255 - v]), (21 / 15, 2.0))
        self.assertIsNone(footprint([np.zeros_like(v)]))
        self.assertIsNone(footprint([np.ones_like(v)]))

    def test_neural_support_selects_long_segments(self):
        support = np.full((200, 200), -1.0, "f")
        support[90:111, 60:151] = 1
        support[8:30, 8:30] = 1
        net = Mock()
        net.raw.return_value = support
        (line,) = list(segments(self.image, net, 20))
        np.testing.assert_allclose(
            sorted(line, key=lambda p: p[0]), [self.p, self.q], atol=0.01
        )

    def test_refine_corrects_transverse_and_longitudinal_error(self):
        gray = self.image[:, :, 0]
        gray[91:110, 60:151] = 180
        p, q = refine(gray, self.p + [7, 4], self.q + [4, -3], 1.0)
        np.testing.assert_allclose([p, q], [self.p, self.q], atol=2)

    def test_project_extends_outward_and_clips_at_boundary(self):
        mask = project(self.image.shape[:2], self.p, self.q, 20, (1.5, 2.0))
        self.assertEqual(mask.sum(), 31 * 41)
        self.assertTrue(mask[100, 30])
        self.assertFalse(mask[100, 61])
        mask = project((200, 200), np.array([60.0, 10.0]), self.p, 20, (1.5, 2.0))
        self.assertEqual(mask.sum(), 11 * 41)

    @patch("normal_parts.attachment_end.segments")
    @patch("normal_parts.attachment_end.measurements")
    def test_calibration_learns_direction_and_rejects_unreliable_pairs(
        self, measure, lines
    ):
        lines.return_value = [(self.p, self.q)]
        inventory = Mock(radius=20)
        inventory.model.locate.return_value = np.array([self.p, [0, 0]]), None
        self.image[85:115, 50:71] = 220
        measure.return_value = self.p, self.q, 1.2, 0.25, 0.5
        fit = AttachmentEnd.learn(inventory, None, [self.image] * 16)
        self.assertEqual(fit.direction, -1)
        self.assertEqual(fit.agreement, 1)
        self.assertEqual(fit.contrast, 1.2)
        self.assertIsNone(AttachmentEnd.learn(inventory, None, [self.image] * 15))
        measure.side_effect = [(self.p, self.q, 1.0, a, 1 - a) for a in [0, 1] * 8]
        self.assertIsNone(AttachmentEnd.learn(inventory, None, [self.image] * 16))

    @patch("normal_parts.attachment_end.segments")
    @patch("normal_parts.attachment_end.measurements")
    def test_contrast_width_and_existing_landmark_gates(self, measure, lines):
        lines.return_value = [(self.p, self.q)]

        def predict(point, ratio, left, right):
            measure.return_value = self.p, self.q, ratio, left, right
            return self.model.predict(self.image, None, np.array([point]), 20)

        self.assertIsNone(predict(self.q, 0.8, 0.2, 0.6))
        self.assertIsNone(predict([0, 0], 1.0, 0.2, 0.6))
        self.assertIsNone(predict([0, 0], 0.8, 0.4, 0.4))
        self.assertIsNone(predict([0, 0], 0.8, 0.1, 0.2))
        self.assertTrue(predict([0, 0], 0.8, 0.2, 0.6)[100, 175])
        self.assertTrue(predict([0, 0], 0.8, 0.6, 0.2)[100, 35])

    @patch("normal_parts.attachment_end.segments")
    @patch("normal_parts.attachment_end.measurements")
    def test_direction_control_preserves_the_candidate_and_reverses_the_end(
        self, measure, lines
    ):
        lines.return_value = [(self.p, self.q)]
        measure.return_value = self.p, self.q, 0.8, 0.2, 0.6
        args = (self.image, np.array([[0, 0]]), 20, None, self.model)
        masks = controls(*args)
        self.assertFalse((masks["learned"] & masks["reversed"]).any())
        np.testing.assert_array_equal(
            masks["both"], masks["learned"] | masks["reversed"]
        )
        measure.return_value = self.p, self.q, 1.3, 0.2, 0.6
        self.assertEqual(list(controls(*args)), ["without_contrast"])
        self.assertEqual(self.model.contrast, 1.0)

    def test_only_one_confident_landmark_and_no_previous_alarm(self):
        shared = SharedInventory.__new__(SharedInventory)
        shared.variant = shared.pair = None
        shared.mobile = Mock()
        shared.surface = Mock()
        shared.surface.predict.return_value = None
        shared.inventory = Mock(threshold=1, radius=20)
        shared.attachment_end = Mock()
        mask = np.zeros(self.image.shape[:2], bool)
        shared.attachment_end.predict.return_value = mask
        for scores, event in [
            ([2, 2], "none"),
            ([0.1, 0.1], "none"),
            ([2, 0.1], "extra"),
        ]:
            shared.mobile.predict.return_value = mask, event
            shared.inventory.model.locate.return_value = None, scores
            shared.predict(self.image)
            shared.attachment_end.predict.assert_not_called()
        shared.mobile.predict.return_value = mask, "none"
        self.assertEqual(shared.predict(self.image)[1], ["attachment_end"])
