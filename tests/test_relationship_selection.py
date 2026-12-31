import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import torch

from normal_parts import relationship_selection as rs
from normal_parts import role_histogram_pairs as hp
from normal_parts.area_landmarks import thumbnail
from normal_parts.live_inventory import pair_detector
from normal_parts.relationship_selection_check import synthetic


class SelectionTests(unittest.TestCase):
    def test_require_both_directions_and_more_conflicts(self):
        for row in [(1, 1, 0, 0, 0), (2, 0, 1, 0, 0), (2, 0, 0, 1, 0), (2, 0, 0, 0, 1)]:
            self.assertEqual(rs.select({(0, 1): row}), [])
        self.assertEqual(rs.select({(1, 2): (2, 1, 0, 0, 0)}), [(1, 2)])

    def test_weak_signal_and_decoy(self):
        torch.set_num_threads(1)
        for peer, link in [(True, (0, 1)), (False, (0, 2))]:
            result = synthetic(42, 0.25, True, peer)
            self.assertEqual(result["links"], [link])
            self.assertEqual(result["old"], [])
            self.assertEqual(result["original"], [0, 0])
            self.assertEqual(result["changed"], [0, 180])
        self.assertEqual(synthetic(42, 0.25, False, True)["links"], [])

    def test_single_prediction_matches_calibration_and_marks_both_endpoints(self):
        torch.set_num_threads(1)
        seed = 7
        rng = np.random.default_rng(seed)
        points = np.array([[160, 160], [480, 160]], float)
        det = Mock()
        det.locate.return_value = (np.vstack([points[::-1], np.zeros(2)]), None)

        def image(a, b):
            im = np.zeros((320, 640, 3), "B")
            for i, t in enumerate((a, b)):
                color = np.eye(3, dtype=int)[t] * 255
                cv.circle(
                    im, tuple(points[i].astype(int)), 54, tuple(map(int, color)), -1
                )
            return im

        labels = rng.integers(3, size=180)
        images = np.stack([thumbnail(image(j, j)) for j in labels])
        x = hp.features(images, np.tile(points, (len(labels), 1, 1)), 8, points)
        tr, v = x[:120], x[120:]
        net = hp.fit(tr, seed)
        g = hp.gains(tr, v, net)
        selected = rs.select(rs.evaluate(g, net(v), v, seed))
        check = pair_detector(
            det, points, 8, images[:120], images[120:], tr, v, net, selected
        )

        self.assertEqual(selected, [(0, 1)])
        for i in range(3):
            self.assertFalse(check(image(i, i)).any())
            mask = check(image(i, (i + 1) % 3))
            self.assertTrue(mask[160, 160] and mask[160, 480])
            self.assertFalse(mask[160, 320])

    def test_degenerate_context_cannot_qualify(self):
        valid = np.ones((32, 3, 2), "f")
        pred = np.ones((32, 3, 3, 2), "f")
        records = rs.evaluate(np.ones((3, 3)), pred, valid, 7)
        self.assertEqual(rs.select(records), [])
