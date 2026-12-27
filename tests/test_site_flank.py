import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_flank import Flank, describe, fit, outline, sample
from normal_parts.site_flank_results import replay


class TestFlank(unittest.TestCase):
    def setUp(self):
        self.b = SimpleNamespace(
            pitch=10,
            depth=8,
            width=2,
            cut=5,
            orient=lambda a: a,
            heights=np.array([20, 30]),
            pairs=[
                np.array([[0.25, 0.25], [0.75, 0.75]]),
                np.array([[1 / 6, 1 / 6], [0.5, 0.5], [5 / 6, 5 / 6]]),
            ],
        )
        self.boxes = [(2, 10, 8, 30), (40, 20, 8, 20)]

    def test_attachment_relative_to_each_end(self):
        x, l, s = describe(self.b, self.boxes, [35, 35])
        np.testing.assert_array_equal(x, [[2.5, 0.5], [1.5, 0.5]])
        np.testing.assert_array_equal(l, [4, 1])
        self.assertEqual(s, [1, 0])

    def test_only_top_edges_disagree(self):
        mask = np.zeros((60, 30), bool)
        mask[35] = True
        out = outline(self.b, (60, 50), self.boxes, mask, [4, 1], [1, 4])
        self.assertTrue(out[15, 5] and out[15, 45])
        self.assertFalse(out[36:].any())
        np.testing.assert_array_equal(out[:, 10:40], mask)

    def test_network_predicts_opposite_label(self):
        x = np.array([[0.5, 2.5], [1.5, 0.5]], "f")
        rows = [(x, np.array([1, 0]), None)] * 8
        rng = torch.get_rng_state()
        net = fit(rows, 2, 42)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(net(torch.from_numpy(x)).argmax(1).tolist(), [0, 1])

    @patch(
        "normal_parts.site_flank.ends", return_value=[(2, 10, 8, 30), (6, 20, 8, 20)]
    )
    def test_overlapping_supports_abstain(self, _):
        self.assertIsNone(sample(self.b, np.zeros((60, 50, 3))))

    def test_blank_warning_is_preserved(self):
        prior = np.zeros((3, 4), bool)
        self.assertIs(Flank(None, None, None, None).refine(None, prior), prior)

    def test_control_requires_same_photos(self):
        with self.assertRaises(ValueError):
            replay({}, [{}, {"nearest": {}, "neural": {"a": [4, 3, 5]}}], "neural")
