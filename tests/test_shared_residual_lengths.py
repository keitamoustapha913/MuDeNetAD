import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_residual_lengths as study


class LengthTests(unittest.TestCase):
    def test_require_two_supported_modes(self):
        image = np.zeros((20, 64), np.uint8)
        examples = [(24, image)] * 9 + [(42, image)] * 7
        self.assertEqual(study.templates(examples), [])
        examples.append((42, image))
        self.assertEqual([t.shape[1] - 8 for t in study.templates(examples)], [24, 42])

    def test_orient_isolated_patch_toward_textured_end(self):
        z = np.zeros((110, 160), np.float32)
        z[20:53, 40:51] = 1
        im = np.zeros_like(z)
        im[20:26, 40:51] = 1
        ((length, crop),) = study.isolated([(im, z, im)])
        self.assertEqual(length, 32)
        self.assertGreater(crop[:, :32].sum(), crop[:, 32:].sum())

    def test_separate_two_patterns_inside_one_connected_region(self):
        rng = np.random.default_rng(42)
        ts = [rng.normal(110, 25, (12, w)).astype("f") for w in (32, 46)]
        im = np.zeros((110, 160), np.float32)
        im[36:48, 50:82] = ts[0]
        im[48:60, 50:96] = ts[1]
        found = study.scan(im, (im > 0).astype("f"), ts)
        self.assertEqual(sorted(row[1] for row in found), [0, 1])
        self.assertEqual(study.scan(im, np.zeros_like(im), ts), [])

    def test_ignore_unlike_pairs_and_reverse_profile(self):
        x = torch.rand(4, 2, 2, 4, 80)
        y = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
        state = torch.get_rng_state()
        net = study.fit(x, y, 7, steps=3)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        c = study.confidence(net, x, y)
        self.assertTrue(torch.equal(c, study.confidence(net, x.flip(2), y)))
        self.assertTrue((c[:2] == 0).all())
        self.assertTrue((c[2:] > 0).all())

    def test_interval_rotates_and_scales(self):
        d = [(1, 1, np.array([50, 55]), 90, None)]
        mask = study.endpoints((220, 320), d, [24, 44])
        self.assertTrue(mask[145, 101])
        self.assertFalse(mask[110, 101])
        self.assertFalse(mask[145, 130])

    def test_preserve_existing_alarm(self):
        model = study.Lengths(None, [], [], 0, 42)
        model.nets = {"complete": (None, 0)}
        prior = np.eye(2, dtype=bool)
        with patch.object(study, "observe") as obs:
            options = model.options(None, None, prior)
            obs.assert_not_called()
            self.assertTrue(all(v is prior for v in options.values()))
