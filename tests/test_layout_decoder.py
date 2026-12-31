import unittest

import numpy as np
import torch

from normal_parts.layout_decoder import fit_decoder, prefer, upgrade
from normal_parts.live_composition_check import decoder_rows
from normal_parts.shared_completion import LayoutMemory


def curved_layouts():
    def layout(u):
        return np.stack(
            [
                np.column_stack([x, np.zeros_like(x)])
                for x in [20 + u, 100 + u, 200 + u**2]
            ],
            axis=1,
        )

    train = layout(np.linspace(-4, 4, 91))
    held = layout(np.linspace(-3.9, 3.9, 32))
    return train, held


class LayoutDecoderTests(unittest.TestCase):
    def test_curved_motion_and_unordered_inputs(self):
        train, held = curved_layouts()
        state = torch.get_rng_state()
        predict = fit_decoder(LayoutMemory.learn(train), 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        actual = predict(held[:, :2])
        np.testing.assert_allclose(actual, predict(held[:, 1::-1].copy()), atol=1e-4)
        self.assertLess(np.abs(actual - held[:, 2]).mean(), 0.5)
        with self.assertRaises(ValueError):
            predict(held)

    def test_one_outlier_or_ties_cannot_enable(self):
        self.assertFalse(prefer(np.r_[np.zeros(60), 1000.0]))
        self.assertFalse(prefer(np.zeros(50)))
        self.assertFalse(prefer(np.r_[np.ones(50), -1000.0]))
        self.assertTrue(prefer(np.r_[np.ones(50), -1.0]))
        self.assertIsNone(upgrade(None, None, 42))

    def test_replay_rejects_replaced_vacancies(self):
        rows = {"demo": {"photo": (100, [[56, 90]])}}
        report = {"demo": {"changes": {"photo": [[100, 60, 90], [100, 65, 91]]}}}
        with self.assertRaises(ValueError):
            decoder_rows(rows, report)
        rows["demo"]["photo"] = (100, [[60, 90]])
        self.assertEqual(decoder_rows(rows, report)["demo"]["photo"][1][-1], [65, 91])

    def test_destroying_context_increases_curved_motion_error(self):
        train, held = curved_layouts()
        for seed in (42, 7):
            visible = held[:, :2]
            target = held[:, 2]
            memory = LayoutMemory.learn(train)
            shuffled = LayoutMemory.learn(train, shuffle=seed)

            def error(prediction, target=target):
                return np.linalg.norm(prediction - target, axis=1).mean()

            actual = error(fit_decoder(memory, seed)(visible))
            self.assertLess(actual, error(memory.query(visible).linear) / 4)
            self.assertLess(actual, error(fit_decoder(shuffled, seed)(visible)) / 4)
