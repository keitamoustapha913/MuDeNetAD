import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.role_texture import METHODS, classifier, learn, proposals, targets
from normal_parts.role_texture_results import separate


class TestTexture(unittest.TestCase):
    def test_classifier_learns_landmark_appearance(self):
        images = np.zeros((8, 48, 48, 3), dtype="B")
        images[:, 16:32, 16:32, 1] = 200
        points = np.full((8, 1, 2), 24)
        state = torch.get_rng_state()
        score = classifier(images, points, 5, 7)(images[0])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertGreater(score[8, 8], score[0, 0])

    def test_crop_scale_and_axis_order(self):
        field = np.zeros((40, 60), "f")
        field[7:14, 37:44] = 1
        v = SimpleNamespace(coords=np.array([[[-24, -24]]]))
        out = targets(v, field, np.array([[120, 30], [30, 120]]), 6)
        self.assertEqual(out.shape, (2, 32, 32))
        self.assertEqual(out[0, 16, 16], 1)
        self.assertFalse(out[1].any())

    def test_inactive_roles_reuse_exact_fallback(self):
        self.assertEqual(learn(None, None, None, None, [(None, None, 0.5)], 7), {})
        fallback = np.eye(2)
        for mask in proposals(None, {}, None, None, 0, None, fallback):
            self.assertIs(mask, fallback)

    @patch("normal_parts.role_texture.descriptors", return_value=None)
    def test_recenter_preserves_predicted_shape(self, _):
        yy, xx = np.mgrid[-32:33:2, -32:33:2]
        v = SimpleNamespace(
            coords=np.stack([xx, yy], -1),
            scale=np.ones(2),
            score=lambda _: np.zeros((64, 64), "f"),
            project=lambda shape, c, m: (c, m),
        )
        prior = np.zeros((32, 32), "f")
        pred = prior.copy()
        pred[12:20, 19:29] = 1
        c = np.array([32, 32])
        mean, (a, m), (b, n) = proposals(
            v, {0: (lambda x: pred[None], prior)}, np.zeros((64, 64)), [c], 0, c, None
        )
        self.assertIsNone(mean)
        np.testing.assert_array_equal(m, n)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_allclose(b + v.coords[n].mean(0), c)

    def test_audit_controls(self):
        names = ("inset_endpoint", *METHODS)
        masks = {k: [3, 6, 0.1] for k in names}
        record = {
            "p": {
                "images": {"i": [7, masks]},
                "limits": dict.fromkeys(names, 0.2),
                "explained": [0.6],
            }
        }
        masks[METHODS[0]][0] = 4
        controls, changes = separate(record)
        self.assertEqual(changes["p"]["i"][0], [4, 6])
        self.assertEqual(set(controls["p"]["limits"]), {"inset_endpoint"})
        for invalid in ([4, 3, 0.1], [4, 6, 0.2]):
            masks[METHODS[0]] = invalid
            with self.assertRaises(ValueError):
                separate(record)
