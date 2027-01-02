import unittest

import numpy as np
import torch

from normal_parts.shared_predictive_groups import (
    SIDE,
    Detector,
    Normal,
    describe,
    fit,
    links,
    reconstruct,
)
from normal_parts.shared_predictive_groups_report import auc, controls


class PredictiveGroupsTests(unittest.TestCase):
    def test_exact_self_exclusion(self):
        gen = torch.Generator().manual_seed(7)
        w = torch.rand((16, 4), generator=gen).softmax(-1)
        x = torch.randn((5, 16, 6), generator=gen)
        expected = links(w) @ x
        torch.testing.assert_close(reconstruct(x, w), expected)
        x[:, 3] += 17
        torch.testing.assert_close(
            reconstruct(x, w)[:, 3], expected[:, 3], atol=2e-6, rtol=1e-5
        )
        self.assertFalse(links(w).diag().any())

    def test_no_neighbor_leak_in_input(self):
        image = np.zeros((96, 96, 3), "B")
        a = describe(image)
        image[4:8, 8:12] = 255
        changed = (describe(image) != a).any(1).nonzero().flatten().tolist()
        self.assertEqual(changed, [SIDE + 2])

    def test_nonlocal_links_exclude_whole_neighborhood(self):
        w = torch.ones((SIDE**2, 36)) / 36
        m = controls(w, 7)
        for key, v in m.items():
            self.assertFalse(v.diag().any(), key)
        self.assertFalse(m["distant"][SIDE + 1].reshape(SIDE, SIDE)[:3, :3].any())
        self.assertTrue(m["distant"][SIDE + 1, 3] > 0)

    def test_recovers_nonadjacent_pairs(self):
        gen = torch.Generator().manual_seed(7)
        x = torch.randn((128, 4, 3), generator=gen).repeat(1, 2, 1)
        w = fit(x[:96], 42, 4, 150)
        score = (x[96:] - links(w) @ x[96:]).square().mean()
        self.assertLess(float(score), 0.05)
        torch.testing.assert_close(w, fit(x[:96], 42, 4, 150))

    def test_constant_background_and_calibration(self):
        x = torch.zeros((4, SIDE**2, 6))
        normal = Normal.learn(x)
        self.assertTrue(normal.apply(x).isfinite().all())
        model = Detector.calibrate(x, x, torch.zeros(SIDE**2, SIDE**2))
        self.assertFalse(model.mask(model.scores(x[0]), (96, 96)).any())
        y = x[0].clone()
        y[0] = 1
        self.assertEqual(model.mask(model.scores(y), (96, 96)).sum(), 16)

    def test_auroc_handles_ties_and_excludes_other_class(self):
        labels = np.array(["good", "good", "bad", "bad", "other"])
        self.assertEqual(auc(np.array([1, 2, 2, 3, 7]), labels, "bad"), 87.5)

    def test_connected_evidence_accumulates_only_touching_cells(self):
        from normal_parts.shared_predictive_groups import regions

        v = torch.ones(SIDE * SIDE)
        v[[0, 1, -1]] = 2
        out = regions(v, torch.ones_like(v))
        np.testing.assert_allclose(out[[0, 1, -1]], np.log([4, 4, 2]))
        self.assertEqual(np.count_nonzero(out), 3)

    def test_inspector_on_constant_images_is_silent(self):
        from unittest.mock import patch

        from normal_parts.shared_predictive_groups import Inspector

        im = np.full((96, 96, 3), 80, "B")
        with patch(
            "normal_parts.shared_predictive_groups.fit",
            return_value=torch.ones((SIDE**2, 4)) / 4,
        ):
            inspector = Inspector.learn([im] * 6, [im] * 2, 42)
        self.assertFalse(inspector.predict(im).any())
        changed = im.copy()
        changed[:15, :15] = 220
        self.assertTrue(inspector.predict(changed)[:15, :15].any())
