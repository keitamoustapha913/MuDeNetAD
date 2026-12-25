import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.span_support import SupportDetector, fit, traces
from normal_parts.span_support_check import quartile_rule
from normal_parts.span_support_results import changes


class SupportTests(unittest.TestCase):
    def test_learned_interval_only(self):
        gap = SimpleNamespace(span=SimpleNamespace(bounds=(1, 3)), width=2)
        masks = np.ones((1, 2, 4), bool)
        masks[0, 0, 1] = False
        self.assertEqual(traces(gap, masks).tolist(), [[0.5, 1.0]])

    def test_gap_and_absence_share_median(self):
        train = torch.ones(8, 80)
        before = torch.random.get_rng_state()
        net = fit(train, 7)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        x = train[:4].clone()
        x[1, 16:64] = 0
        x[2] = 0
        x[3] *= 2
        self.assertEqual(x[1].median(), x[2].median())
        self.assertEqual(quartile_rule(x).tolist(), [0, 1, 2, 3])
        self.assertEqual(net(x[:, None]).argmax(1).tolist(), [0, 1, 2, 3])

    def test_disagreement_preserves_previous_mask(self):
        model = SupportDetector(Mock(), Mock(), Mock())
        model.detector.locate.return_value = ([[1, 2]], [3])
        mask = np.ones((3, 4), bool)
        for kind in ("absent", "gap"):
            model.support.inspect.return_value = (kind, "gap", mask)
            result = model.predict(None)
            self.assertIs(
                result, mask if kind == "gap" else model.prior.predict.return_value
            )
        model.prior.predict.assert_called_once()

    def test_replay_controls(self):
        images = {"a": [10, 5, 8], "b": [3, 0, 0]}
        archive = {
            "images": {
                "a": [10, ["single", "single", [10, 9, 10]]],
                "b": [3, ["multiple", "gap", [3, 1, 2]]],
            }
        }
        relaxed, accepted = changes(images, archive)
        self.assertEqual(set(relaxed), {"a", "b"})
        self.assertEqual(accepted, {"a": [10, 9, 10]})
        archive["images"]["a"][0] = 11
        with self.assertRaises(ValueError):
            changes(images, archive)
        del archive["images"]["a"]
        with self.assertRaises(ValueError):
            changes(images, archive)
