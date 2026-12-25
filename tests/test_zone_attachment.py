import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.zone_attachment import ZoneAttachment, examples, frames, pair, spread


class AttachmentTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((112, 112, 3), "uint8")
        self.image[50:62, 20:60] = 220
        self.image[55:58, 60:92] = 90
        self.mask = self.image[:, :, 0] > 150
        self.body = [
            (self.image, np.zeros_like(self.image), self.image[:, :, 0] > 0, None)
        ]

    def test_select_long_faint_extensions(self):
        rows = examples(self.body)
        self.assertEqual(len(rows), 1)
        self.assertGreaterEqual(spread(rows), 1)
        self.assertIsNone(spread([]))
        self.image[:, 60:] = 0
        self.assertFalse(
            examples([(self.image, np.zeros_like(self.image), self.mask, None)])
        )

    def test_both_ends(self):
        a, b = frames(self.mask)
        np.testing.assert_allclose(a[:, :2], -b[:, :2])
        targets = [
            y.sum() for x, y in pair(examples(self.body)[0], np.random.default_rng(42))
        ]
        self.assertEqual(min(targets), 0)
        self.assertGreater(max(targets), 50)

    def test_retains_weak_or_small_alerts(self):
        model = ZoneAttachment()
        model.side = 112
        model.minimum = 500
        model.limit = 2
        model.proposal = Mock(return_value=(1, None))
        self.assertIs(model.refine(self.image, self.mask), self.mask)
        model.proposal.assert_not_called()
        model.minimum = 100
        self.assertIs(model.refine(self.image, self.mask), self.mask)
        model.proposal.assert_called_once()

    def test_extends_only_supported_pixels(self):
        model = ZoneAttachment()
        model.side = 112
        model.minimum = 100
        model.limit = 2
        mat = np.array([[1.0, 0.0, -50.0], [0.0, 1.0, -40.0]])
        scores = np.zeros((48, 48), "f")
        scores[15:18, 10:42] = 2
        model.proposal = Mock(return_value=(3, (mat, scores)))
        result = model.refine(self.image, self.mask)
        np.testing.assert_equal(result, self.image[:, :, 0] > 0)
