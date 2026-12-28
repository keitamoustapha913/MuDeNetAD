import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_partial_component as partial


class PartialComponentTests(unittest.TestCase):
    def test_synthetic_batch_retains_clean_and_background_controls(self):
        fg = torch.rand(6, 1, 24, 24)
        bg = torch.rand(6, 1, 24, 24)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x, alpha = partial.simulate(fg, bg, 8)
        self.assertEqual(x.shape, (24, 1, 24, 24))
        self.assertEqual(alpha.shape, (8, 1, 24, 24))
        self.assertTrue(torch.isfinite(x).all())
        self.assertTrue((alpha.flatten(1).amax(1) > 0.5).all())

    def test_project_uses_column_then_row(self):
        m = partial.project((20, 30), (19, 5), 6, np.ones((24, 24), "f"))
        self.assertEqual(m.sum(), 36)
        self.assertTrue(m[2:8, 16:22].all())

    def test_all_three_checks_must_agree_on_same_candidate(self):
        model = SimpleNamespace(
            pattern=np.zeros((13, 13)), population=SimpleNamespace(count=2)
        )
        check = partial.PartialComponent(None, None, 3.0, 0.5, 0.4)
        prior = np.ones((32, 32), bool)
        rows = np.array([[[4, 8, 8], [1, 21, 21]]])
        maps = np.ones((1, 2, 24, 24), "f")
        margin = np.array([[1.0, 0.1]])
        with (
            patch.object(partial, "candidates", return_value=(rows, maps)),
            patch.object(partial, "scores", return_value=(margin, maps)),
        ):
            self.assertIs(check.predict(model, None, prior), prior)
            margin[0, 1] = 1.0
            maps[0, 1] = 0.0
            self.assertIs(check.predict(model, None, prior), prior)
            maps[0, 1] = 1.0
            result = check.predict(model, None, prior)
            self.assertTrue(result[21, 21])
            self.assertFalse(result[8, 8])
            self.assertEqual(result.sum(), 144)
