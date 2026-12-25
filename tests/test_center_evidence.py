import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.center_evidence import (
    CenterEvidence,
    CenterVacancy,
    center_targets,
    density,
)


class CenterTests(unittest.TestCase):
    def test_grid_correspondence(self):
        y, x = np.mgrid[-15:16:2, -15:16:2]
        model = SimpleNamespace(coords=np.dstack([x, y]), completion=Mock())
        points = np.array(
            [
                [[10, 10, 1], [50, 70, 1], [0, 0, 0]],
                [[50, 70, 1], [10, 10, 1], [0, 0, 0]],
            ]
        )
        model.completion.predict.return_value = np.tile([[10, 10], [48, 74]], (2, 1))
        targets = center_targets(model, points)
        np.testing.assert_allclose(targets, np.tile([[7.5, 7.5], [8.5, 5.5]], (2, 1)))
        visible = model.completion.predict.call_args.args[0]
        np.testing.assert_array_equal(
            visible[:, 0], np.tile([[50, 70], [10, 10]], (2, 1))
        )

    def test_normalized_roles_and_invisible_mass(self):
        p = density([[2, 4], [12, 4]])
        torch.testing.assert_close(p.sum((1, 2, 3)), torch.ones(2))
        model = CenterEvidence(torch.nn.Identity(), p, 2.25)
        a = np.zeros((2, 16, 16), np.uint8)
        a[0, 4, 2] = 255
        scores = model.scores(a, 0)
        self.assertAlmostEqual(scores["spatial"], 2.25, places=5)
        self.assertAlmostEqual(scores["neutral"], 1, places=5)
        self.assertEqual(scores["zero"], 0)
        a[1] = 255
        near, far = [model.scores(a, i) for i in range(2)]
        self.assertGreater(near["spatial"], far["spatial"])
        self.assertEqual(near["pooled"], far["pooled"])
        self.assertEqual(near["spatial"], near["zero"])
        with self.assertRaises(ValueError):
            model.scores(a, -1)

    def test_fit_repeated_without_rng_leak(self):
        data = np.random.default_rng(42).integers(
            256, size=(12, 2, 16, 16), dtype=np.uint8
        )
        p = np.tile([[3, 6], [12, 6]], (6, 1))
        before = torch.get_rng_state()
        a, b = [CenterEvidence.fit(data, p, 2, 7, steps=4) for _ in range(2)]
        torch.testing.assert_close(before, torch.get_rng_state())
        self.assertEqual(a.scores(data[0], 0), b.scores(data[0], 0))
        torch.testing.assert_close(a.prior, density(p[:2]))
        with self.assertRaises(ValueError):
            CenterEvidence.fit(data[:-1], p[:-1], 2, 7, steps=1)

    @patch("normal_parts.center_evidence.registered_sample")
    def test_calibration_and_earlier_alarm(self, sample):
        model = Mock()
        evidence = Mock()
        evidence.observe.side_effect = [{"spatial": 0.2}, {"spatial": 0.3}]
        policy = CenterVacancy.calibrate(model, evidence, [1, 2], [3, 4])
        self.assertEqual(policy.limits, {"spatial": 0.2})
        model.candidate.return_value = False
        image = np.zeros((4, 5, 3))
        self.assertIsNone(policy.predict(image, None))
        model.candidate.return_value = True
        self.assertIs(policy.predict(image, None), model.predict.return_value)
        sample.assert_not_called()
        model.predict.return_value = None
        model.registered.return_value = ((2, 3), 1)
        model.vacancy.masks = ["a", "b"]
        evidence.scores.return_value = {"spatial": 0.2}
        self.assertIsNone(policy.predict(image, None))
        evidence.scores.return_value = {"spatial": 0.1}
        self.assertIs(policy.predict(image, None), model.vacancy.project.return_value)
        model.vacancy.project.assert_called_once_with((4, 5), (2, 3), "b")
