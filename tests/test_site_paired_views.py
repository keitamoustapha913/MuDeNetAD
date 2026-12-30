import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_paired_views as views


class PairedTests(unittest.TestCase):
    def test_require_both_directions_and_reject_constant_offsets(self):
        x = np.arange(24).reshape(12, 2)
        good = np.zeros(len(x))
        with patch.object(
            views.attachment, "errors", side_effect=[good, good + 100]
        ) as errors:
            self.assertFalse(views.predictable(x, 8, 42))
            np.testing.assert_array_equal(errors.call_args.args[0], x[:, ::-1])
        with patch.object(views.attachment, "errors", return_value=good):
            self.assertTrue(views.predictable(x, 8, 42))
            self.assertFalse(views.predictable(x * 0, 8, 42))

    def test_unqualified_skips_full_resolution(self):
        with (
            patch.object(views, "qualifies", return_value=False),
            patch.object(views, "load_normals", side_effect=AssertionError),
        ):
            self.assertIsNone(views.inspect(None, None, None, None, None, 7))

    def test_gray_limits_learned_from_validation(self):
        path = np.eye(4, dtype=bool)
        extra = np.zeros_like(path)
        extra[0, 0] = True
        prior = np.ones_like(path)
        with (
            patch.object(views.gray, "samples", return_value=True),
            patch.object(views.gray, "fit", return_value=True),
            patch.object(
                views.gray, "components", return_value=(0.95, path, extra)
            ) as components,
        ):
            model = views.Intensity.learn(SimpleNamespace(width=1.2), [], range(8), 42)
            self.assertAlmostEqual(model.area, 1.44)
            self.assertIs(model.revise(None, None, True, prior), path)
            self.assertIs(model.revise(None, None, False, prior), prior)
            components.return_value = (0.94, path, path)
            self.assertIs(model.revise(None, None, True, prior), prior)
            components.return_value = (1, path, path)
            self.assertIs(model.revise(None, None, False, prior), path)
            components.return_value = None
            self.assertIsNone(views.Intensity.learn(None, [], range(8), 42))
