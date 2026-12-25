import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.compatibility import Compatibility
from normal_parts.paired_extent import PairedExtent, adjust, aligned, lengths, train
from normal_parts.paired_profiles import PairedProfiles


class TestPairedExtent(unittest.TestCase):
    def setUp(self):
        self.model = PairedExtent(
            Mock(),
            np.array([54, 81]),
            6,
            (53, 15, 30, 18),
            Compatibility({(0, 1): np.array([1, 0])}, 2),
        )
        self.views = np.zeros((2, 49, 106), "uint8")
        y, x = np.mgrid[:49, :106]
        self.grid = np.stack([np.stack([x, y + i], -1) for i in (0, 50)]).astype("f")

    def test_alignment_follows_rotated_feature(self):
        im = np.zeros((250, 250, 3), "uint8")
        for dx, dy in [(90, 0), (0, -90), (-63, 63)]:
            im.fill(0)
            cv.line(im, (125, 125), (125 + dx, 125 + dy), (240,) * 3, 14)
            _, grid = aligned(im, np.array([[125, 125]]), 20)
            np.testing.assert_allclose(grid[0, 24, 50], [125 + dx, 125 + dy], atol=5)

    def test_single_contiguous_segment(self):
        scores = torch.full((2, 1, 1, 106), -3.0)
        scores[0, :, :, :54] = 3
        scores[1, :, :, :81] = 3
        scores[:, :, :, 100] = 1000
        self.assertEqual(
            lengths(Mock(return_value=scores), self.views).tolist(), [[54, 81]]
        )

    @patch("normal_parts.paired_extent.aligned")
    @patch("normal_parts.paired_extent.lengths")
    def test_rank_control_counts_both_substitutions_on_accepted_pairs(
        self, measure, align
    ):
        inventory = Mock(radius=20)
        inventory.model.locate.return_value = np.zeros((3, 2)), None
        align.return_value = np.zeros((3, 49, 106), "uint8"), None
        measure.side_effect = [
            np.array([[54, 81], [54, 54], [81, 54]]),
            np.array([[54, 1], [54, 81], [1, 81]]),
        ]
        self.assertEqual(
            self.model.rank_control([None, None], inventory),
            {
                "images": 2,
                "accepted": 1,
                "substitutions": 2,
                "rejected_substitutions": 1,
                "restored_by_spare": 1,
            },
        )

    @patch("normal_parts.paired_extent.aligned")
    @patch("normal_parts.paired_extent.lengths")
    def test_spare_requires_local_evidence_and_unique_repair(self, measure, align):
        inventory = Mock(radius=20, threshold=1)
        points = np.array([[10, 10], [50, 50], [90, 90]])
        scores = np.array([3.0, 0.1, 0.0])
        inventory.model.locate.return_value = points, scores
        image = np.zeros((120, 120, 3), "uint8")
        mask = np.zeros(image.shape[:2], bool)
        mask[81:100, 81:100] = True
        align.return_value = np.zeros((3, 49, 106), "uint8"), None

        def check():
            return self.model.explains_detail(image, inventory, mask)

        measure.return_value = np.array([[55, 1], [55, 82]])
        self.assertTrue(check())
        scores[1] = 2
        self.assertFalse(check())
        scores[1] = 0.1
        mask[90, 90] = False
        self.assertFalse(check())
        mask[90, 90] = True
        mask[:30, :30] = True
        self.assertFalse(check())
        mask[:30, :30] = False
        measure.return_value = np.array([[55, 80], [55, 82]])
        self.assertFalse(check())
        measure.return_value = np.array([[55, 1], [55, 54]])
        self.assertFalse(check())

    def test_pair_recovery_is_optional_and_preserves_other_alerts(self):
        from normal_parts.shared_inventory import SharedInventory

        detector = SharedInventory.__new__(SharedInventory)
        detector.pair = Mock()
        detector.inventory = Mock()
        detector.primary = Mock()
        image = np.zeros((10, 10, 3), "uint8")
        score = np.ones((10, 10), "f")
        detector.primary.return_value = score, ["unexplained_detail"]
        self.assertIs(detector.predict(image)[0], score)
        detector.recover_pair = True
        self.assertIs(detector.predict(image, relations=False)[0], score)
        detector.primary.return_value = score, ["local_damage"]
        self.assertIs(detector.predict(image)[0], score)
        detector.pair.extent.explains_detail.assert_not_called()
        detector.primary.return_value = score, ["unexplained_detail"]
        new, events = detector.predict(image)
        self.assertFalse(new.any())
        self.assertEqual(events, [])

    def test_intervals(self):
        for pair in [[54, 81], [81, 54], [1, 54], [54, 98], [65, 81], [60, 75]]:
            self.assertEqual(self.model.intervals(np.array(pair)), [])
        for pair in [[54, 54], [81, 81]]:
            self.assertEqual(
                self.model.intervals(np.array(pair)), [(0, 54, 81), (1, 54, 81)]
            )
        for partner, end in [(54, 81), (81, 54)]:
            self.assertEqual(
                self.model.intervals(np.array([37, partner])), [(0, 37, end)]
            )
        self.assertEqual(
            self.model.intervals(np.array([37, 34])), [(0, 37, 81), (1, 34, 81)]
        )

    def test_axis_fit_leaves_blank_pair_member_untouched(self):
        for x in range(60):
            y = 18 + x // 5
            self.views[0, y - 3 : y + 4, x] = 200
        corrected = adjust(self.views, self.grid, [54, 54])
        np.testing.assert_allclose(corrected[0, 24, 80], [80, 34], atol=1)
        np.testing.assert_array_equal(corrected[1], self.grid[1])

    @patch("normal_parts.paired_extent.aligned")
    @patch("normal_parts.paired_extent.lengths")
    def test_project_missing_segment(self, measure, align):
        align.return_value = self.views, self.grid
        measure.return_value = np.array([[37, 81]])
        result = self.model.predict(np.zeros((100, 106, 3)), np.zeros((2, 2)), 20)
        expected = np.zeros_like(result)
        expected[12:37, 37:55] = True
        np.testing.assert_array_equal(result, expected)

    @patch("normal_parts.paired_extent.CountNet.discover")
    def test_training_requires_reliable_complementary_pairs(self, discover):
        views = np.tile(self.views[None], (12, 1, 1, 1))
        views[::, 1, :, 53:83] = 255
        classifier = discover.return_value
        classifier.limit = 0.5
        kinds = np.tile([0, 1], (12, 1))
        classifier.identify.return_value = kinds, np.zeros(12)
        self.assertIsNone(train(views, self.model.box, 42, steps=2))
        classifier.identify.return_value = kinds, np.ones(12)
        a, b = [train(views, self.model.box, 42, steps=2) for _ in range(2)]
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)

    @patch("normal_parts.paired_extent.aligned")
    @patch("normal_parts.paired_extent.train")
    @patch("normal_parts.paired_extent.lengths")
    def test_calibration_rejects_overlapping_normal_ranges(self, measure, fit, align):
        inv = Mock(radius=20)
        inv.model.locate.return_value = np.zeros((2, 2)), None
        align.return_value = self.views, self.grid
        measure.return_value = np.array([[81, 54], [55, 82], [53, 80]] * 10)
        model = PairedExtent.learn(inv, self.model.box, [None] * 30, [None] * 30, 42)
        self.assertEqual(model.expected.tolist(), [54, 81])
        self.assertEqual(model.tolerance, 6)
        measure.return_value = np.array([[54, 81], [55, 56], [53, 80]])
        self.assertIsNone(
            PairedExtent.learn(inv, self.model.box, [None] * 30, [None] * 30, 42)
        )
        fit.return_value = None
        measure.reset_mock()
        self.assertIsNone(
            PairedExtent.learn(inv, self.model.box, [None] * 30, [None] * 30, 42)
        )
        measure.assert_not_called()

    def test_requires_two_confident_anchors(self):
        inv = Mock(threshold=1, radius=20)
        pair = PairedProfiles(inv, Mock(), self.model.box, 1, 0.5, Mock(), Mock())
        inv.model.locate.return_value = np.zeros((3, 2)), [2, 0.9, 0.8]
        self.assertIsNone(pair.predict(None))
        pair.extent.predict.assert_not_called()
        inv.model.locate.return_value = np.zeros((3, 2)), [2, 1.8, 1.1]
        self.assertIs(pair.predict(None), pair.extent.predict.return_value)
