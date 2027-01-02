import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_cut_texture as study


class CutTextureTest(unittest.TestCase):
    def test_equal_counts_and_renaming_do_not_change_sampler(self):
        rng = np.random.default_rng(42)
        a, b = rng.integers(0, 256, (2, 4, 80, 80, 3), dtype="B")
        first = {1: list(a), 2: list(b)}
        second = {8: list(b), 5: list(a)}
        np.testing.assert_array_equal(study.content(first), study.content(second))
        for bank in [first, second]:
            ordered = [bank[r] for r in study.ordered(bank)]
            if bank is first:
                saved = ordered
            else:
                np.testing.assert_array_equal(ordered, saved)
        # Reproduce optimization, including the association between each edit and crop.
        nets = []
        for bank in [first, second]:
            crops = study.content(bank)
            nets.append(
                study.cut.surface.train(crops, crops, 7, steps=4, edit=study.cut.slit)
            )
        for u, v in zip(
            nets[0].state_dict().values(), nets[1].state_dict().values(), strict=True
        ):
            self.assertTrue(torch.equal(u, v))

    def test_shape_and_texture_can_accept_independently(self):
        c = np.zeros((80, 80, 3), "B")
        m = np.zeros((80, 80), bool)
        m[10:20, 10:20] = True
        gate = study.Gate(lambda _: 0, 0, 0.5)
        self.assertEqual(
            gate.accept(c, m), {"texture": False, "compact": True, "joint": True}
        )
        m[10:20, 20:70] = True
        self.assertFalse(gate.accept(c, m)["joint"])
        gate.limit = -1
        self.assertEqual(
            gate.accept(c, m), {"texture": True, "compact": False, "joint": True}
        )

    def test_texture_is_finite_on_constant_crops(self):
        d = study.texture(np.full((80, 80, 3), 100, "B"), np.ones((80, 80), bool))
        self.assertEqual(len(d), 16)
        self.assertTrue(np.isfinite(d).all())

    def test_no_examples_disable_filter(self):
        self.assertIsNone(study.Gate.learn(None, {}, {}, {}, {}, 42))

    def test_existing_prediction_is_preserved(self):
        prior = np.eye(10, dtype=bool)
        with patch.object(study.cut, "groups") as groups:
            self.assertIs(study.Check(None, None).options(None, prior)["joint"], prior)
            groups.assert_not_called()
