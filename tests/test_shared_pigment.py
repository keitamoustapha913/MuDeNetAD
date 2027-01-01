import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts import shared_pigment as p
from normal_parts.shared_pigment_report import recount


class ColorTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((24, 36, 3), "B")
        self.image[4:10, 5:14] = [0, 0, 255]
        self.ref = p.palette([np.zeros_like(self.image)])

    def test_no_channel_overflow(self):
        extreme = np.array(
            [[[0, 0, 0], [255, 255, 255], [4, 0, 0], [0, 4, 0], [0, 0, 4]]], "B"
        )
        self.assertEqual(p.colors(extreme).tolist(), [[0, 64**3 - 1, 4096, 64, 1]])

    def test_distance_in_quantized_color_space(self):
        distance = p.evidence(self.ref, self.image)
        self.assertEqual(distance[6, 7], 63)
        self.assertEqual(distance[-1, 0], 0)
        self.assertTrue(np.isfinite(p.features(self.ref, self.image)).all())

    def test_only_components_with_unusual_color_survive(self):
        net = Mock()
        z = torch.zeros(1, 1, 24, 36)
        z[:, :, 3:12, 4:15] = 2
        z[:, :, 17:23, 25:30] = 2
        net.return_value = z
        options = dict(p.Detail(self.ref, 3, net).options(self.image))
        self.assertTrue(options["network"][3, 4])
        self.assertFalse(options["network"][19, 27])
        self.assertTrue(options["raw"][6, 7])

    def test_no_network_mask_when_all_predictions_rejected(self):
        net = Mock(return_value=torch.zeros(1, 1, 24, 36))
        self.assertEqual(
            set(dict(p.Detail(self.ref, 3, net).options(self.image))), {"raw"}
        )

    def test_healthy_limit_is_strict(self):
        net = Mock()
        self.assertEqual(list(p.Detail(self.ref, 63, net).options(self.image)), [])
        net.assert_not_called()

    def test_clean_examples_remain_unmodified(self):
        rng = np.random.default_rng(42)
        tile = np.full((48, 48, 3), 97, "B")
        rows = [p.simulate(tile, rng) for _ in range(20)]
        self.assertTrue(any(m.any() for _, m in rows))
        self.assertTrue(any(not m.any() for _, m in rows))
        for im, m in rows:
            if not m.any():
                np.testing.assert_array_equal(im, tile)
        self.assertTrue((tile == 97).all())

    def test_fusion_retains_earlier_warning(self):
        base = np.zeros((3, 4), bool)
        base[0, 0] = True
        detail = base[::-1]
        prior = Mock()
        prior.predict.return_value = base
        model = Mock()
        model.options.return_value = [("network", detail)]
        self.assertEqual(p.Inspector(prior, model).predict(None).sum(), 2)

    def test_health_masks_count_against_both_dice_scores(self):
        rows = [
            ("good", 0, 0, 2),
            ("logical_anomalies", 3, 3, 3),
            ("structural_anomalies", 1, 1, 1),
        ]
        self.assertEqual(recount(rows), "75.000 1 50.000 1 80.000 1")
