import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_residual_count as inv
from normal_parts import shared_residual_count_report as report
from normal_parts import shared_residual_lengths as length


def match(x, y, label):
    return 0.9, label, np.array([x, y], float), 0, None


class InventoryTests(unittest.TestCase):
    def test_keep_searching_for_additional_matches(self):
        rng = np.random.default_rng(42)
        ts = [rng.normal(110, 25, (12, w)).astype("f") for w in (32, 46)]
        im = np.zeros((110, 160), np.float32)
        im[36:48, 50:82] = ts[0]
        im[48:60, 50:96] = ts[1]
        im[60:72, 50:82] = ts[0]
        mask = (im > 0).astype("f")
        self.assertEqual(len(length.scan(im, mask, ts)), 2)
        found = length.scan(im, mask, ts, limit=None)
        self.assertEqual(sorted(row[1] for row in found), [0, 0, 1])

    def test_learn_arbitrary_count_and_keep_expected_mix(self):
        self.assertEqual(inv.mode([3, 3, 4, 2, 3]), 3)
        labels = inv.assign(np.array([0.88, 0.8, 0.67, 0.95]), (2, 1))
        self.assertEqual(labels.tolist(), [1, 0, 0, 1])
        labels = inv.assign(np.array([0.11, 0.07, 0.29, 0.12]), (1, 2))
        self.assertEqual(labels.tolist(), [0, 0, 1, 1])

    def test_localize_all_members_of_surplus_group_only(self):
        ds = [match(30, 20, 0), match(70, 50, 1), match(100, 80, 0)]
        m = inv.draw((110, 160), ds, [22, 36], [0, 1, 0], (1, 1))
        self.assertTrue(m[20, 30] and m[80, 100])
        self.assertFalse(m[50, 70])

    def test_frequency_follows_surface(self):
        im = np.zeros((440, 640), np.uint8)
        m = match(80, 55, 0)
        for period in (4, 8):
            im[208:236] = np.uint8(
                120 + 99 * np.sin(2 * np.pi * np.arange(640) / period)
            )
            v = inv.spectrum(im, m, [32, 46])
            self.assertEqual(v.shape, (258,))
            self.assertEqual(np.argmax(v[:129]), 256 // period)
            self.assertEqual(inv.spectrum(im, m, [32, 46], 1).max(), 0)
            band = inv.bands([v] * 10)
            self.assertTrue(band[256 // period])
            self.assertFalse(band[0])

    def test_deterministic_network_and_dark_input(self):
        pos = [np.ones(258, dtype="f")] * 4
        neg = [np.zeros(258, dtype="f")] * 3
        state = torch.get_rng_state()
        a, mean = inv.train(pos, neg, 42, steps=4)
        b, _ = inv.train(pos, neg, 42, steps=4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(a(mean), b(mean)))
        self.assertTrue(torch.isfinite(inv.normalize(torch.zeros(2, 258))).all())

    def test_existing_warning_takes_precedence(self):
        model = inv.Inventory(None, [], [], 0, 42)
        model.nets = {"original": None}
        prior = np.eye(2, dtype=bool)
        with patch.object(length, "observe") as obs:
            options = model.options(None, None, prior)
            obs.assert_not_called()
            self.assertTrue(all(v is prior for v in options.values()))

    def test_reject_drift_in_reference(self):
        with (
            patch.object(
                report.Path, "read_text", return_value="test 7 4 separate 80\n"
            ),
            patch.object(report, "run", return_value=["test 7 4 separate 81"]),
            patch("builtins.print"),
            self.assertRaisesRegex(ValueError, "Earlier length"),
        ):
            report.report([])
