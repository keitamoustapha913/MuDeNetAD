import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.shared_bridge import visible_link, windows
from normal_parts.shared_face import SIDE, FaceReview, project, synth


class TestAppearance(unittest.TestCase):
    def test_patch_centers(self):
        image = np.arange(36).reshape(6, 6)
        np.testing.assert_array_equal(windows(image)[:, :, 5, 10], image)

    def test_link_must_be_continuous_and_low_color(self):
        self.assertTrue(visible_link(0.95, 0.01))
        self.assertFalse(visible_link(0.4, 0.01))
        self.assertFalse(visible_link(0.99, 0.4))

    def test_mirror_back(self):
        m = np.zeros((SIDE, SIDE), "f")
        m[:, : SIDE // 2] = 1
        a, b = [project(m, [40, 40, 40, 40, 0], side, (80, 80)) for side in (0, 1)]
        self.assertGreater(a[40, 30], a[40, 50])
        self.assertLess(b[40, 30], b[40, 50])

    def test_synthetic_changes(self):
        x = torch.rand(12, 3, SIDE, SIDE)
        y, m = synth(x)
        self.assertFalse(m[:4].any())
        self.assertTrue(m[-4:].all())
        self.assertFalse(((x != y) & ~m[:, None]).any())

    def test_unrelated_route(self):
        prior = Mock()
        im = np.ones((5, 5, 3))
        self.assertIs(FaceReview(prior).predict(im), prior.predict.return_value)
        prior.predict.assert_called_once_with(im)

    def test_two_seed_counts(self):
        from normal_parts.shared_face_report import metrics, read, replay, report

        for seed, hits in [(42, 44), (7, 38)]:
            data = read(seed)
            base, p, faces, links = data
            self.assertEqual(len(faces), 312)
            self.assertEqual(
                sum(
                    event == "absent" and k.startswith("logical")
                    for k, (event, _, _) in links.items()
                ),
                12,
            )
            revised = replay(*data)
            for product, rows in base.items():
                for k, v in rows.items():
                    if product != p or not k.startswith("structural"):
                        self.assertEqual(revised[product][k], v)
            r = report(revised)
            self.assertEqual(r["passed"], 11)
            after = metrics(r["products"][p])
            self.assertEqual(after[5], hits)
            self.assertEqual(after[-1], 0)
            for bridge in (None, "plain5"):
                control = metrics(report(replay(*data, bridge=bridge))["products"][p])
                self.assertGreater(after[3], control[3])
