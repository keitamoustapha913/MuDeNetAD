from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.dim_conflict import confident, resolve
from normal_parts.dim_conflict_results import policies


class ConflictTests(TestCase):
    def test_require_joint_evidence_on_same_component(self):
        image = np.zeros((30, 30, 3), np.uint8)
        model = Mock()
        model.limits = {"train": [3, 9, 1], "val": [4, 8, 2]}
        model.parts.return_value = [
            ((np.s_[i : i + 3, 4:7], np.ones((3, 3), bool)), scores)
            for i, scores in ((1, [20, 10, 1.9]), (8, [10, 8.5, 4]), (18, [6, 10, 3]))
        ]
        result = confident(model, image)
        self.assertEqual(result.sum(), 9)
        self.assertTrue(result[18:21, 4:7].all())

    def test_prior_preserved_on_overlap(self):
        old = np.array([True, True, False])
        self.assertIs(resolve(old, np.array([False, True, True])), old)
        self.assertIs(resolve(old, np.zeros_like(old)), old)
        new = ~old
        self.assertIs(resolve(old, new), new)

    def test_replay_validates_overlap(self):
        old = {"k": [10, 0, 9]}
        proposal = [10, 4, 4]
        report = {
            "k": {"candidate": proposal, "shared": [10, 0, 0], "resolved": proposal}
        }
        runs = policies(old, report)
        self.assertEqual(runs["compact"]["k"], proposal)
        self.assertEqual(runs["silent"], old)
        report["k"]["shared"] = [10, 0, 1]
        with self.assertRaises(ValueError):
            policies(old, report)

    def test_confirmation_retains_only_supported_components(self):
        from normal_parts.confirmed_dim import confirm

        first = np.zeros((100, 100), bool)
        first[10:20, 10:20] = True
        first[55:60, 70:75] = True
        second = np.zeros_like(first)
        second[15:30, 15:30] = True
        result = confirm(first, second)
        self.assertEqual(result.sum(), 100)
        self.assertTrue(result[10:20, 10:20].all())

    def test_inactive_route_does_not_fit(self):
        from normal_parts.confirmed_dim import DimInspector

        prior = Mock(route="context")
        with (
            patch(
                "normal_parts.confirmed_dim.DensityInspector.learn", return_value=prior
            ),
            patch("normal_parts.confirmed_dim.ConfirmedDim.learn") as fit,
        ):
            inspector = DimInspector.learn(None, None, 42)
            fit.assert_not_called()
            self.assertIs(inspector.predict(None), prior.predict.return_value)
