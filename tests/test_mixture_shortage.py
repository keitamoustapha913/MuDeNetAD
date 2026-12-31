import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import mixture_shortage as model
from normal_parts import mixture_shortage_results as audit


class ShortageTests(unittest.TestCase):
    def test_validation_changes_bound_only(self):
        x = np.array([[0.4, 0.6], [0.6, 0.4], [0.2, 0.8]])
        mean, scale, limit = model.reference(x, 2)
        m, s, b = model.reference(x[:2], 2)
        np.testing.assert_array_equal(m, mean)
        np.testing.assert_array_equal(s, scale)
        self.assertGreater(limit, b)
        self.assertTrue((model.shortage(x, mean, scale) <= limit).all())
        self.assertGreater(
            model.shortage(np.array([[0.0, 1.0]]), mean, scale)[0], limit
        )

    def test_both_checks_must_agree_on_region(self):
        labels = np.array([[1, 2, 3]])
        parts = [(None, None, 1, (0, 1, 1))] * 3
        with (
            patch.object(
                model.md.regions,
                "thumbnail",
                return_value=np.zeros((1, 3, 3), np.uint8),
            ),
            patch.object(
                model.md,
                "fractions",
                side_effect=[np.array([[v]]) for v in (0.8, 0.1, 0.1)],
            ),
            patch.object(model.md, "scores", side_effect=[[2], [1], [2]]),
        ):
            self.assertEqual(
                model.decisions(None, (labels, parts)), ({1, 3}, {2, 3}, {3})
            )

    def test_prior_mask_wins(self):
        items = {"x": (8, [[4, 6]])}
        data = {"x": [[8, 5, 7], [8, 6, 9], [8, 4, 5]]}
        self.assertEqual(audit.replace(items, data, 2)["x"][1][-1], [4, 6])
        items["x"] = (8, [[0, 0]])
        self.assertEqual(audit.replace(items, data, 2)["x"][1][-1], [4, 5])
        data["x"][-1] = [8, 4, 7]
        with self.assertRaisesRegex(ValueError, "outside"):
            audit.replace(items, data, 2)

    def test_reset_after_failed_replay(self):
        with (
            patch.object(audit, "read", side_effect=ValueError("test")),
            self.assertRaisesRegex(ValueError, "test"),
        ):
            audit.replay({}, 42, {}, 2)
        self.assertIsNone(audit.mixture_source.get())
