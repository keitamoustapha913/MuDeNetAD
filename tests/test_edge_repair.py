import unittest
from unittest.mock import Mock

import numpy as np
import torch

from localization_metrics import BIN
from normal_parts.edge_repair import EdgeRepair, gray, simulate
from normal_parts.shared_inventory import SharedInventory


class EdgeRepairTests(unittest.TestCase):
    def setUp(self):
        self.images = np.random.default_rng(42).integers(
            110, 150, size=(12, 65, 81, 3), dtype=np.uint8
        )

    def test_repeatable_fit_and_clean_calibration(self):
        prior = torch.get_rng_state()
        train, val = self.images[:10], self.images[10:]
        a, b = [EdgeRepair.learn(train, val, 7, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(prior, torch.get_rng_state()))
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-7)
        self.assertEqual(a.limit, max(a.score(gray(im)).max() for im in val))
        for im in val:
            self.assertIsNone(a.predict(im))

    def test_unknown_scale_or_missing_validation_disables_repair(self):
        flat = np.zeros_like(self.images)
        self.assertIsNone(EdgeRepair.learn(flat, flat, 42))
        self.assertIsNone(EdgeRepair.learn(self.images, [], 42))
        self.assertIsNone(EdgeRepair.learn(self.images[:, :48], self.images, 42))

    def test_simulation_preserves_clean_pixels(self):
        source = np.full((48, 48), 128, dtype="f")
        damaged, mask = simulate(source, np.random.default_rng(7))
        self.assertTrue(np.all(source == 128))
        self.assertGreater(mask.max(), 0)
        self.assertTrue(np.all(damaged[mask == 0] == 128))
        self.assertTrue(np.any(damaged != source))

    def test_no_growth_away_from_seed_and_network_can_veto(self):
        shape = (33, 41)
        model = EdgeRepair(np.zeros(shape, "f"), np.ones(shape, "f"))
        model.limit = 1
        score = np.zeros(shape, "f")
        score[16, 20] = 2
        model.score = Mock(return_value=score)
        for parameter in model.parameters():
            parameter.data.zero_()
        mask = model.predict(self.images[0])
        self.assertEqual(mask.shape, (65, 81))
        self.assertEqual(mask[32, 40], 1)
        self.assertEqual(mask[5, 5], 0)
        model.net[-1].bias.data.fill_(-5)
        self.assertIsNone(model.predict(self.images[0]))

    def test_existing_predictions_have_priority_even_without_events(self):
        model = SharedInventory.__new__(SharedInventory)
        model.edge_repair = Mock()
        model.primary = Mock()
        image = self.images[0]
        score = np.zeros(image.shape[:2], "f")
        for value, events in [(0, ["prior"]), (BIN, [])]:
            score[0, 0] = value / 255
            model.primary.return_value = (score, events)
            self.assertIs(model.predict(image)[0], score)
        model.edge_repair.predict.assert_not_called()
        score[0, 0] = (BIN - 1) / 255
        model.edge_repair.predict.return_value = score.copy()
        self.assertEqual(model.predict(image)[1], ["edge_repair"])
        model.edge_repair.predict.return_value = None
        self.assertIs(model.predict(image)[0], score)
