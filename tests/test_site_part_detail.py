import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_part_detail import PartDetail, evidence, outline


class PartDetailTests(unittest.TestCase):
    def test_connected_change_outweighs_isolated_peak(self):
        score = np.zeros((20, 20), np.float32)
        score[2, 2] = 500
        score[8:11, 8:11] = 2
        score[10:15, 10] = 1
        score[17, 17] = 1.5
        weights, labels = evidence(score)
        self.assertEqual(weights[labels[2, 2]], 1)
        self.assertEqual(weights[labels[8, 8]], 4)
        mask = outline(score, 3)
        self.assertEqual(mask.sum(), 13)
        self.assertTrue(mask[14, 10])
        self.assertFalse(mask[2, 2])
        self.assertFalse(outline(score, 4).any())

    def test_inverse_mapping_and_unknown_type(self):
        reg = Mock()
        tile = np.zeros((8, 8, 3), np.uint8)
        transform = np.float32([[-1, 0, 9], [0, 1, 1]])
        reg.aligned.return_value = [(1, tile, transform), (2, tile, transform)]
        net = Mock()
        score = np.zeros((8, 8), np.float32)
        score[1:4, 2:4] = 3
        net.score.return_value = score
        model = PartDetail(reg, {1: net}, "aligned", 2)
        bridge = Mock(axis=1)
        bridge.orient.side_effect = lambda im: im.transpose(1, 0, 2)
        im = np.zeros((14, 10, 3), np.uint8)
        expected = np.zeros((14, 10), bool)
        expected[6:8, 2:5] = True
        found = model.predict(bridge, im, np.zeros_like(expected))
        np.testing.assert_array_equal(found, expected)
        net.score.assert_called_once()
        self.assertIs(model.predict(bridge, im, expected), expected)

    def test_abstain_without_repeated_validation_tiles(self):
        reg = Mock()
        reg.aligned.return_value = [(1, None, None)]
        self.assertIsNone(
            PartDetail.learn(Mock(), [None], [None], 42, registration=reg)
        )

    def test_calibration_uses_largest_region_per_photo(self):
        reg = Mock()
        reg.aligned.return_value = [(1, None, None), (1, None, None)]
        net = Mock()
        net.score.return_value = np.full((2, 3), 3, np.float32)
        with patch("normal_parts.site_part_detail.FineChange.learn", return_value=net):
            model = PartDetail.learn(Mock(), [None], [None], 7, registration=reg)
        self.assertAlmostEqual(model.limit, 7.2)
