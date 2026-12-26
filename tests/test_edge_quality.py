from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.edge_quality import proposals
from normal_parts.edge_quality_results import replay
from normal_parts.outline_delta import example
from normal_parts.outline_delta import proposals as delta


class QualityTests(TestCase):
    def test_learned_selection_respects_direction(self):
        image = np.zeros((80, 80, 3), np.uint8)
        prior = np.zeros(image.shape[:2], bool)
        prior[32:48, 32:48] = True
        changed = prior.copy()
        changed[32:48, 32:34] = False
        changed[32:48, 48:50] = True
        net = torch.nn.Linear(20, 1)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.fill_(1)
        model = (net, np.zeros(20, "f"), np.ones(20, "f"), 1)
        with patch("normal_parts.edge_quality.refine", return_value=changed):
            for trim, expected in [(False, prior | changed), (True, prior & changed)]:
                result = proposals(model, image, prior, 7, trim=trim)
                np.testing.assert_array_equal(result[0.5], expected)
                np.testing.assert_array_equal(result[0.9], prior)

    def test_training_target_excludes_prompt(self):
        tile = np.full((112, 112, 4), 80, np.uint8)
        tile[40:70, 40:70, 3] = 255
        data, target = example(tile, np.random.default_rng(42))
        self.assertFalse(target[data[:, :, 3] > 0].any())
        self.assertEqual(
            list(delta(None, data[:, :, :3], np.zeros(target.shape, bool))), []
        )

    def test_reject_changes_beyond_raw_proposals(self):
        old = {"k": [10, 4, 8]}
        fits = {
            "images": {
                "k": {
                    f"{w}_{q}": [10, 4, 8] for w in (3, 7, 14) for q in (0.9, 0.75, 0.5)
                }
            }
        }
        self.assertEqual(replay(old, old, {"k": {}}, fits)["3_0.5"], old)
        for trim, area in [(False, 9), (True, 7)]:
            fits["images"]["k"]["3_0.5"] = [10, 4, area]
            with self.assertRaises(ValueError):
                replay(old, old, {"k": {}}, fits, trim=trim)
