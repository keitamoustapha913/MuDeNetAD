import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.inner_contact import (
    ContactDetector,
    estimate,
    fit,
    location,
    reliable,
    render,
    response,
    track,
)
from normal_parts.inner_contact_results import audit, run
from normal_parts.material_span import Span


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.frame = Span(np.array([20, 40]), np.array([160, 0]), np.array([0, 1]), 40)
        self.gap = Mock(width=6)
        self.gap.span.bounds = (15, 146)

    def test_reflection(self):
        x = torch.linspace(-1, 1, 2 * 3 * 65 * 25).reshape(2, 3, 65, 25)
        net = fit(x, torch.tensor([13.0, 27.0]), 42, steps=1)
        self.assertTrue(
            torch.allclose(response(net, x), response(net, x.flip(2)).flip(1))
        )

    def test_partner_offset(self):
        self.assertEqual(location([4, 8], 0, 18), 14)
        samples = np.array([[80, 10, 14], [80, 11, 14], [80, -10, -14], [80, -11, -14]])
        self.assertEqual(estimate(samples, 80, 10), 14)
        self.assertEqual(estimate(samples, 80, -10), -14)

    def test_inner_masks_face_outward_for_negative_extent(self):
        left, right = [
            render(self.frame, i, 4, [-15, -4], 6, (81, 201)) for i in [0, 1]
        ]
        np.testing.assert_array_equal(left, right[:, ::-1])
        self.assertTrue(left[44, 10])
        self.assertFalse(left[44, 30])

    def test_bridge_only_when_material_present(self):
        a = np.zeros((81, 161), bool)

        def project(side):
            return track(self.gap, self.frame, a, side, 0, (81, 201))

        self.assertFalse(project(0).any())
        a[25:55, :15] = True
        a[37:44, 23:] = True
        mask = project(0)
        self.assertTrue(mask[40, 39])
        self.assertFalse(mask[40, 46])
        a = a[:, ::-1]
        np.testing.assert_array_equal(mask, project(1)[:, ::-1])

    def test_validation_requires_coverage_and_precision(self):
        self.assertTrue(reliable({"negative": 1, "total": 120, "median_error": 1.5}))
        self.assertFalse(reliable({"negative": 10, "total": 120, "median_error": 1.5}))
        self.assertFalse(reliable({"negative": 1, "total": 120, "median_error": 8}))

    def test_preserve_nonempty_masks(self):
        prior = Mock()
        mask = np.eye(10, dtype=bool)
        prior.predict.return_value = mask
        detector = ContactDetector(prior, Mock(), Mock())
        self.assertIs(detector.predict(None), mask)
        detector.detector.locate.assert_not_called()

    def test_missing_image_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete contact"):
            audit({"a": [1, 0, 0]}, {"images": {}})

    def test_archive(self):
        result = run(Path(__file__).resolve().parents[1])
        for checks in result["controls"]["splicing_connectors"].values():
            prior = checks["prior"]
            change = checks["expected_track"]
            self.assertTrue(
                all(
                    k.startswith("structural_anomalies/") and v[1] > 0
                    for k, v in change["changes"].items()
                )
            )
            self.assertGreaterEqual(len(change["changes"]), 7)
            self.assertEqual(
                prior["logical_anomalies"], change["metrics"]["logical_anomalies"]
            )
            for key in ("mean", "dice"):
                self.assertGreater(
                    change["metrics"]["structural_anomalies"][key],
                    prior["structural_anomalies"][key],
                )
