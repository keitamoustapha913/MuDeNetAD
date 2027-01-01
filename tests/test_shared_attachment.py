import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_attachment import (
    Attachment,
    AttachmentReview,
    choose,
    offset,
    scans,
    wire,
)


class AttachmentTests(unittest.TestCase):
    def test_continuous_strength(self):
        q = np.zeros((2, 6, 129), "f")
        q[0, :, 45:52] = 50
        q[1, :, 45:52] = 165
        np.testing.assert_allclose(offset(q, 64), -16)
        self.assertTrue(np.isfinite(offset(q * 0, 64)).all())

    def test_local_coordinates(self):
        b = np.array([[80, 80, 64, 80, 0], [300, 100, 64, 80, 0]], "f")
        im = np.zeros((200, 400, 3), "B")
        im[86:95, 112:180, 0] = 70
        im[106:115, 200:269, 2] = 155
        positions = offset(scans(im, b, 64), 64)
        np.testing.assert_allclose(positions, 10)

    def test_no_corridor(self):
        b = np.array([[3, 5], [8, 5]])
        self.assertIsNone(wire(np.zeros((40, 40, 3), "B"), b, 18))
        self.assertIsNone(Attachment.learn([], [], 7))

    def test_preserve_existing(self):
        prior, model = Mock(), Mock()
        old = np.eye(10, dtype=bool)
        prior.predict.return_value = old
        self.assertIs(AttachmentReview(prior, model).predict(None), old)
        model.options.assert_not_called()
        self.assertIsNone(choose(1, {"extra": old}))

    def test_controls(self):
        self.assertEqual(choose(0, {"extra": 1}), "extra")
        self.assertIsNone(choose(0, {"distance": 1}))
        self.assertEqual(choose(0, {"pair": 1}), "pair")
        self.assertIsNone(choose(0, {"pair": 1}, "extra"))
