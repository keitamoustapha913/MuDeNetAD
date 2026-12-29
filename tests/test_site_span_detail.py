import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_span_attachment import Attachment
from normal_parts.site_span_detail import SpanDetail, hue, paint, trace


class SpanDetailTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 180, 3), np.uint8)
        self.image[12:19, 10:150, 0] = 180
        mask = np.zeros((80, 120), bool)
        mask[12:19] = True
        self.boxes = [(10, 20, 20, 40), (150, 5, 20, 40)]
        self.bridge = Mock(
            width=7,
            thick=8,
            gap=100,
            pitch=20,
            depth=25,
            axis=0,
            pairs=[np.array([[0.25, 0.25], [0.75, 0.75]])],
        )
        self.bridge.orient.side_effect = lambda im: im
        self.bridge.net.return_value = torch.tensor([1.0])
        self.link = Attachment(
            self.boxes,
            mask,
            np.array([180.0, 0.0, 0.0]),
            np.array([15.0, 15.0]),
            np.array([30.0, 15.0]),
        )

    def test_equal_slot_indices_can_hide_an_unattached_span(self):
        with (
            patch("normal_parts.site_span_attachment.ends", return_value=self.boxes),
            patch(
                "normal_parts.site_span_attachment.measure",
                return_value=(self.link.mask, self.link.points, self.link.color),
            ),
        ):
            link = Attachment.locate(self.image, self.bridge)
        np.testing.assert_array_equal(link.distance, [15, 0])
        mask = link.outline(self.image, self.bridge)
        self.assertTrue(mask[15, 20])
        self.assertTrue(mask[30, 30])
        self.assertFalse(mask[:, 120:].any())

    def test_horizontal_reversal_moves_the_warning(self):
        self.link.boxes = [(10, 5, 20, 40), (150, 20, 20, 40)]
        self.link.expected = self.link.expected[::-1]
        mask = self.link.outline(self.image[:, ::-1], self.bridge)
        self.assertTrue(mask[15, 160])
        self.assertTrue(mask[30, 150])
        self.assertFalse(mask[:, :60].any())

    def test_brightness_change_and_color_change(self):
        obs = np.full((120, 9, 3), [30, 60, 150], np.uint8)
        obs[30:45] += 40
        self.assertLess(hue(obs)[0].max(), 1e-6)
        obs[60:80, 2:6] = [150, 30, 60]
        score, delta = hue(obs)
        self.assertGreater(score.max(), 10)
        out = np.zeros((32, 150), bool)
        paint(out, 10, np.full(120, 15), score, delta)
        self.assertEqual(out.sum(), 80)
        self.assertTrue(out[15, 77])
        self.assertFalse(out[:, :70].any())

    def test_unreliable_trace_abstains(self):
        self.link.mask[:] = False
        self.assertIsNone(trace(self.image, self.bridge, self.link))
        prior = np.eye(10, dtype=bool)
        self.assertIs(SpanDetail(None, 1, None).predict(None, prior), prior)

    def test_absence_of_pairs_disables_model(self):
        with patch("normal_parts.site_span_attachment.ends", return_value=[]):
            self.assertIsNone(
                SpanDetail.learn(self.bridge, [self.image], [self.image], 42)
            )
