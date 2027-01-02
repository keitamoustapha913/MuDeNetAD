import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_cut_silhouette as study


class SilhouetteTest(unittest.TestCase):
    def test_translation_and_proportions(self):
        mask = np.zeros((80, 80), bool)
        mask[0:4, 0:16] = True
        tile = study.thumbnail(mask)
        np.testing.assert_array_equal(
            tile, study.thumbnail(np.roll(mask, (42, 18), (0, 1)))
        )
        self.assertEqual(tile.shape, (16, 16))
        self.assertEqual(tile.sum(), 64)
        self.assertTrue(tile[6:10].all())

    def test_training_separates_examples_without_advancing_rng(self):
        narrow = np.zeros((80, 80), bool)
        narrow[12:16, 15:31] = True
        square = np.zeros_like(narrow)
        square[12:28, 15:31] = True
        state = torch.get_rng_state()
        net = study.train([study.thumbnail(narrow)], [study.thumbnail(square)], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertLess(study.response(net, narrow), 0)
        self.assertGreater(study.response(net, square), 0)
        self.assertAlmostEqual(
            study.response(net, narrow), study.response(net, np.rot90(narrow)), places=5
        )

    def test_gate_never_uses_axis_ratio(self):
        with (
            patch.object(study.previous, "roundness", side_effect=AssertionError),
            patch.object(study, "response", return_value=1),
        ):
            c = np.zeros((80, 80, 3), "B")
            m = np.ones((80, 80), bool)
            gate = study.Gate(lambda _: 0, 0, object())
            self.assertEqual(
                gate.accept(c, m), {"texture": False, "silhouette": True, "joint": True}
            )
            gate.shape = None
            self.assertFalse(gate.accept(c, m)["joint"])
            gate.limit = -1
            self.assertTrue(gate.accept(c, m)["joint"])

    def test_no_healthy_proposals_and_prior_preservation(self):
        self.assertIsNone(study.Gate.learn(None, {}, {}, {}, {}, 42))
        prior = np.eye(10, dtype=bool)
        with patch.object(study.previous.cut, "groups") as groups:
            result = study.Check(None, None).options(None, prior)
            self.assertIs(result["joint"], prior)
            self.assertIn("silhouette", result)
            self.assertNotIn("compact", result)
            groups.assert_not_called()

    def test_challenge_applies_generator_to_both_groups(self):
        from io import StringIO
        from types import SimpleNamespace

        from normal_parts import shared_cut_texture_report as report

        image = np.zeros((80, 80, 3), "B")
        bank = {0: [image], 1: [image]}
        base = SimpleNamespace(
            parts=[], net=None, calibration=SimpleNamespace(mean=bank)
        )
        check = SimpleNamespace(
            base=base, methods=("prior", "joint"), patches=lambda *args: []
        )
        stream = StringIO()
        with (
            patch.object(report.cut, "collect", return_value=bank),
            patch.object(report.cut, "scores", return_value=[np.zeros((40, 40))]),
            patch.object(report.sys, "stderr", stream),
        ):
            report.challenge(
                check, [], 42, edit=study.pit, label="dents", trial_seed=816
            )
        self.assertEqual(stream.getvalue().strip(), "42 dents joint 2 0 0 0.000")
