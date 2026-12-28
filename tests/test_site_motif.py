import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_motif import Motif, envelope, learn_pixels, select


class MotifTest(unittest.TestCase):
    def test_silhouette_transposes(self):
        template = np.ones((12, 8))
        template[:, 0] = 0
        material = np.zeros_like(template, bool)
        material[3:9, 3:5] = True
        region = envelope(material, template, False)
        self.assertEqual(region.sum(), 42)
        np.testing.assert_array_equal(region.T, envelope(material.T, template.T, True))

    def test_reject_edge_signal(self):
        a = np.zeros((2, 12, 12))
        a[:, 0:2, :] = 1
        a[:, 5:7, 5:7] = 1
        m, _ = select(a, np.arange(2), 2)
        self.assertEqual(m.sum(), 4)
        self.assertTrue(m[5, 5])

    def test_learn_local_signal_despite_brightness(self):
        y = np.arange(30) % 3
        images = np.full((30, 12, 12, 3), 120, dtype="f")
        images += np.arange(30)[:, None, None, None]
        for i, k in enumerate(y):
            images[i, 5:8, 5:8, k] += 90
        state = torch.get_rng_state()
        for m, _ in learn_pixels(images, y, 24, 42):
            np.testing.assert_array_equal(m, images[0, :, :, 0] > 120)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    @patch("normal_parts.site_motif.aligned")
    @patch("normal_parts.site_motif.observe")
    def test_only_restore_identity_pixels_for_familiar_material(self, observe, aligned):
        prior = np.ones((10, 10), bool)
        obj = SimpleNamespace(core=prior, centers=np.zeros((1, 3)))
        motif = np.eye(3, dtype=bool)
        inner = SimpleNamespace(obj=obj, part=object(), variable=motif)
        blend = SimpleNamespace(
            imprint=SimpleNamespace(inner=inner),
            material=prior,
            frames=[(inner.part, (np.ones_like(motif), 0))],
        )
        model = Motif()
        model.move = SimpleNamespace(
            blend=blend, floor=0.4, identities=lambda _: [0, 0]
        )
        model.region = prior.copy()
        model.mask = model.direct = motif
        model.limit = 1
        observe.return_value = (None, 1, (2, 3), 0.9, (0, 0))
        for value, expected in [(0, 94), (10, 91)]:
            aligned.return_value = (None, (0, 0), np.full((10, 10, 3), value))
            masks = model.options(None, prior)
            self.assertEqual(masks[0].sum(), 91)
            self.assertEqual(masks[-1].sum(), expected)
        self.assertTrue(prior.all())
