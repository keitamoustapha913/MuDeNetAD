import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.strand import Strand, StrandInspector, corridor, prefer_local, trace
from normal_parts.strand_results import compare


class TestStrand(unittest.TestCase):
    def test_follow_offset_and_turn(self):
        image = np.zeros((100, 220, 3), np.uint8)
        image[20:80, 10:60] = image[20:80, 160:210] = 220
        image[55:65, 60:160] = (40, 50, 220)
        net = Mock()

        def mark(path, obs, mask):
            self.assertTrue(np.allclose(path, 59.5, atol=1))
            self.assertGreater(obs.max(), 200)
            mask[60, len(path) // 2] = 1
            return True

        net.localize.side_effect = mark
        for turn in (0, 1):
            model = Strand((10, 8, 2), turn, 4, net)
            result = model.masks(np.rot90(image, -turn))["local"]
            restored = np.rot90(result, turn)
            y, x = np.where(restored)
            self.assertEqual(y.tolist(), [60])
            self.assertAlmostEqual(x.item(), 110, delta=2)

    def test_abstain_without_stable_pair_or_path(self):
        image = np.zeros((100, 220, 3), np.uint8)
        self.assertIsNone(Strand.learn(np.stack([image] * 12), [], 42))
        self.assertIsNone(corridor(image, (10, 8, 2), 0))
        self.assertIsNone(
            trace((0, image, np.zeros(image.shape[:2], bool), np.zeros(3)), 4)
        )

    def test_protect_small_and_global_alarms(self):
        self.assertFalse(prefer_local(0, 0, 10000))
        self.assertTrue(prefer_local(0, 10, 10000))
        self.assertTrue(prefer_local(1000, 90, 10000))
        self.assertFalse(prefer_local(1000, 100, 10000))
        self.assertFalse(prefer_local(400, 10, 10000))
        self.assertFalse(prefer_local(10000, 10, 10000))

    def test_preserve_prediction_without_route(self):
        inspector = StrandInspector(Mock(), None)
        self.assertIs(inspector.predict(None), inspector.prior.predict.return_value)

    def test_replay_and_reject_corrupt_evidence(self):
        record = {
            "pixels": 10000,
            "limits": {"radius": 4, "thresholds": [1] * 4, "turn": 1},
            "images": {"a": [20, {"local": [10, 15]}]},
        }
        prior = {"a": [20, 0, 1000]}
        rows = compare(prior, record)
        self.assertEqual(rows["empty"], prior)
        self.assertEqual(rows["selected"]["a"], [20, 10, 15])
        with self.assertRaises(ValueError):
            compare({}, record)
        with self.assertRaises(ValueError):
            compare({"a": [21, 0, 1000]}, record)
        record["images"]["a"][1]["local"] = [16, 15]
        with self.assertRaises(ValueError):
            compare(prior, record)
