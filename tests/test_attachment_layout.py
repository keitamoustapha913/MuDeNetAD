import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.attachment_layout import AttachmentLayout
from normal_parts.compatibility import Compatibility


class AttachmentLayoutTests(unittest.TestCase):
    def setUp(self):
        tables = {(0, 1): np.arange(6), (1, 0): np.arange(6)}
        self.layout = AttachmentLayout(
            np.array([2, 4]), np.array([20, 40]), Compatibility(tables, 2), 1.0
        )
        self.boxes = np.array([[20, 40, 16, 20, 0], [80, 40, 16, 40, 0]])
        self.mask = np.zeros((90, 100), "uint8")

    def test_attachment_on_first_row_changes_only_far_edge(self):
        self.assertTrue(
            self.layout.mark(
                self.mask, self.boxes, np.array([-5, -15]), np.array([0, 1]), [{1}, {0}]
            )
        )
        self.assertTrue(self.mask[63, 20] and self.mask[51, 80])
        self.assertFalse(self.mask[:40].any())

    def test_ambiguous_growth_retains_all_minimal_extensions(self):
        changes = self.layout.changes(np.array([1, 1]), [0, 0], [{1}, {1}])
        np.testing.assert_array_equal(changes, [[2, 2], [2, 2]])

    def test_abstention_does_not_change_existing_mask(self):
        self.mask[:, 50] = 1
        old = self.mask.copy()
        for offsets in (None, np.array([0, 30]), np.array([0, -15])):
            self.assertFalse(
                self.layout.mark(
                    self.mask, self.boxes, offsets, np.array([0, 0]), [{1}, {1}]
                )
            )
        np.testing.assert_array_equal(self.mask, old)

    def test_unseen_partner_falls_back(self):
        self.layout.relation.tables[0, 1][0] = -1
        self.assertIsNone(self.layout.changes([0, 2], [0, 1], [{1}, {0}]))

    def test_learn_reversed_correspondence_and_reject_failed_validation(self):
        surface = SimpleNamespace(
            patterns=[SimpleNamespace(regions=range(n)) for n in (2, 4)],
            palette=np.ones(512),
            width=1,
            heights=np.array([20, 40]),
            boxes=lambda im: np.tile(self.boxes[0], (2, 1)),
        )
        images = np.zeros((80, 1, 1, 3), "uint8")
        offsets = [np.array([-5, 5]), np.array([5, -5])] * 40
        for valid, expected in [(offsets[:10], True), ([np.array([5, 5])] * 10, False)]:
            with patch(
                "normal_parts.attachment_layout.attachment_offsets",
                side_effect=offsets + valid,
            ):
                model = AttachmentLayout.learn(
                    surface, images, images[:10], np.zeros(80, int), surface.heights, 42
                )
                self.assertEqual(model is not None, expected)
                if expected:
                    self.assertEqual(model.relation.expected([0, 0], 1), {1})
