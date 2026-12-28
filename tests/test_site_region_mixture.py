import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_region_mixture as mix


class TestMixture(unittest.TestCase):
    def setUp(self):
        self.model = mix.Mixture.__new__(mix.Mixture)
        parts = [
            SimpleNamespace(mask=np.array([[True, False]])),
            SimpleNamespace(mask=np.array([[False, True]])),
        ]
        self.model.box = SimpleNamespace(groups={"learned": parts})
        self.blank = np.zeros((2, 4), bool)

    def test_batch_and_single_agree_and_ignore_absent_groups(self):
        bank = np.array([[0.4, 0.6, 0], [0.6, 0.4, 0]])
        checks = [[(None, bank)] * 2] * 2
        samples = np.array(
            [[[0.1, 0.9, 0], [0.5, 0.5, 0]], [[0.5, 0.5, 0], [0.9, 0.1, 0]]]
        )
        with patch.object(mix, "measure", side_effect=lambda model, x: x):
            flags = mix.evaluate(checks, samples)
            self.assertEqual(flags.shape, (2, 2, 2, 2))
            np.testing.assert_array_equal(flags[0, 0], np.eye(2, dtype=bool))
            for i in range(2):
                np.testing.assert_array_equal(
                    flags[:, :, i : i + 1], mix.evaluate(checks, samples[i : i + 1])
                )

    def test_consensus_and_surplus_are_distinct(self):
        self.model.checks = []
        self.model.seed = 42
        self.model.masks = []
        flags = np.array([[[[1, 0]], [[0, 0]]], [[[1, 1]], [[0, 1]]]], bool)
        with (
            patch.object(mix, "collect"),
            patch.object(mix, "evaluate", return_value=flags),
        ):
            raw, balanced, surplus, consensus, refined = self.model.options(
                None, self.blank
            )
        self.assertTrue(balanced.all())
        np.testing.assert_array_equal(raw, consensus)
        np.testing.assert_array_equal(refined, consensus)
        np.testing.assert_array_equal(surplus, ~consensus)
        self.assertTrue(consensus[:, :2].all())
        self.assertFalse(consensus[:, 2:].any())

    def test_existing_warning_only_changes_with_contrast(self):
        prior = ~self.blank
        self.model.shrink = lambda im: {"contrast": self.blank}
        with patch.object(self.model, "flags", side_effect=AssertionError):
            options = self.model.options(None, prior)
        self.assertTrue(all(v is prior for v in options[:-1]))
        self.assertIs(options[-1], self.blank)
