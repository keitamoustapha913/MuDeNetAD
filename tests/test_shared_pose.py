import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_pose import Memory, PoseReview, choose, encode
from normal_parts.shared_pose_report import apply


class PoseTest(unittest.TestCase):
    def test_constant_dark_frame(self):
        image = np.zeros((80, 120, 3), "B")
        _, rows = encode(image, np.ones((40, 60), bool))
        self.assertEqual(rows.shape, (0, 243))
        self.assertEqual(len(Memory([image] * 3).bank), 0)

    def test_rotated_edge_samples(self):
        image = np.full((100, 100, 3), 45, "B")
        image[:, 50:] = 180
        area = np.zeros((50, 50), bool)
        area[24, 24] = True
        a = encode(image, area)[1]
        b = encode(image.transpose(1, 0, 2).copy(), area)[1]
        np.testing.assert_allclose(a, b, atol=0.01)

    def test_support(self):
        self.assertIsNone(choose(0, {"1_65": (2, 100)}))
        self.assertIsNone(choose(0, {"7_65": (1.02, 1200)}))
        self.assertEqual(choose(0, {"7_65": (1.02, 6000)}), "7_65")
        self.assertEqual(choose(0, {"7_65": (1.02, 1200), "1_65": (1.1, 900)}), "7_65")

    def test_replacement(self):
        options = {"7_65": (1.1, 7000), "1_65": (1.1, 6200)}
        self.assertIsNone(choose(2000, options))
        options["2_65"] = (1.15, 7000)
        self.assertEqual(choose(2000, options), "7_65")
        self.assertIsNone(choose(6000, options))

    def test_live_and_replay(self):
        prior = Mock()
        mask = np.zeros((128, 128), bool)
        prior.predict.return_value = mask
        self.assertIs(PoseReview(prior, None).predict(None), mask)
        model = Mock()
        proposed = ~mask
        model.proposals.return_value = [("7_65", (1.1, proposed))]
        self.assertIs(PoseReview(prior, model).predict(None), proposed)
        base = {"product": {"photo": [5, 0, 0]}}
        rows = {"photo": [5, {"7_65": [1.1, 5, mask.size]}]}
        result = apply(base, "product", rows, choose)
        self.assertEqual(result["product"]["photo"], [5, 5, mask.size])
        self.assertEqual(base["product"]["photo"], [5, 0, 0])
