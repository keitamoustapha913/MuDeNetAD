import unittest

import numpy as np

from normal_parts import site_variant_envelope as envelope


class TestVariantEnvelope(unittest.TestCase):
    def test_follow_paired_edges(self):
        images = np.zeros((2, 32, 32, 3), "B")
        images[0, 8:16, 5:25] = 200
        images[1, 10:18, 5:25] = 200
        hidden = envelope.covers(images, np.array([[5, 8, 20, 8]]))
        np.testing.assert_array_equal(hidden, images[..., 0] > 0)

    def test_margin_follows_wider_end(self):
        mask = np.zeros((32, 32), bool)
        mask[6:25, 12:20] = True
        mask[15:25, 8:24] = True
        base, expanded = envelope.outline(mask, 4)
        self.assertFalse(base[27, 12])
        self.assertTrue(expanded[27, 12])
        self.assertFalse(expanded[29, 12])
        flipped = envelope.outline(mask[::-1], 4)[1]
        np.testing.assert_array_equal(flipped, expanded[::-1])

    def test_partial_decision_preserved(self):
        images = np.zeros((5, 32, 32, 3), "B")
        means = np.stack([images[0], images[0] + 30]).astype("f")
        boxes = np.array([[8, 8, 12, 6]])
        spread = np.zeros((32, 32), bool)
        spread[4:26, 6:26] = True
        guarded = np.stack([spread, spread, spread])
        supported = guarded.copy()
        supported[0, 12:] = False
        supported[1] = False
        masks = envelope.compare(images, means, boxes, spread, 2, guarded, supported)
        self.assertFalse(masks[0].any())
        self.assertTrue(masks[1:].any((2, 3)).all())
