import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.shared_relief import Inspector, pit
from normal_parts.shared_relief_report import Comparison, ceiling
from normal_parts.shared_surface_swap import train


class ReliefTest(unittest.TestCase):
    def test_texture_stays_local_and_donor_independent(self):
        image = np.full((80, 80, 3), 120, "B")
        a, mask = pit(image, image, np.random.default_rng(42))
        b, repeat = pit(image, np.zeros_like(image), np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(mask, repeat)
        self.assertTrue((image == 120).all())
        self.assertTrue(mask.any())
        self.assertFalse(mask.all())
        self.assertGreater(np.abs(a.astype(float) - 120)[mask].mean(), 5)
        self.assertGreater(np.mean((a == image).all(-1)), 0.75)

    def test_alarm_ceiling_requires_positive_evidence_at_damage(self):
        truth = np.zeros((20, 20), bool)
        truth[5, 5] = True
        outside = (10, 10, 10, None)
        inside = (0, 0, 10, None)
        z = np.ones((10, 10), "f")
        self.assertEqual(ceiling(truth, [(outside, z)]), "outside")
        self.assertEqual(ceiling(truth, [(inside, -z)]), "no_positive_overlap")
        self.assertEqual(ceiling(truth, [(inside, -z), (inside, z)]), "reachable")

    def test_training_uses_supplied_edit_and_repeats(self):
        image = np.full((80, 80, 3), 120, "B")
        edit = Mock(wraps=pit)
        a = train([image], [image], 7, steps=2, edit=edit)
        self.assertEqual(edit.call_count, 24)
        b = train([image], [image], 7, steps=2, edit=pit)
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_inspector_keeps_previous_alarms_and_ineligible_photos(self):
        prior = np.eye(10, dtype=bool)
        base = Mock()
        base.predict.return_value = prior
        surface = Mock()
        self.assertIs(Inspector(base, surface).predict(None), prior)
        surface.options.assert_not_called()
        prior[:] = False
        self.assertIs(Inspector(base, None).predict(None), prior)

    def test_report_and_inspector_use_same_relative_response(self):
        prior = np.zeros((10, 10), bool)
        base = Mock()
        base.predict.return_value = prior
        surface, patch = Mock(), Mock()
        mask = np.eye(10, dtype=bool)
        surface.options.return_value = {"raw": prior, "wide": prior, "relative": mask}
        patch.options.return_value = {"relative": prior}
        metrics = Comparison(surface, patch).options(None, prior)
        self.assertIs(metrics["joint"], Inspector(base, surface).predict(None))
        self.assertIs(metrics["joint"], mask)
        self.assertIs(metrics["patch"], prior)
