from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from scipy.special import expit

from normal_parts.end_profile import Profile, features, orientation, runs
from normal_parts.profile_inspector import ProfileInspector
from normal_parts.profile_progress import fallback


class EndProfileTests(TestCase):
    def test_paired_differences_reverse_the_prediction(self):
        w = np.array([[2, 6, 2], [2, 4, 2], [3, 5, 4], [3, 3, 4]], float)
        x = features(w)
        weight = orientation(x[::2])
        scores = expit(x @ weight)
        self.assertTrue((scores[::2] > 0.5).all())
        np.testing.assert_allclose(scores[::2] + scores[1::2], 1)

    def test_dark_runs_include_boundaries(self):
        self.assertEqual(runs([]), (0, 0))
        self.assertEqual(runs([True, True, False, True]), (2, 0))
        self.assertEqual(runs([False, True, True]), (2, 1))
        self.assertEqual(runs([False, False]), (0, 0))

    def test_unstructured_training_set(self):
        im = np.full((64, 64, 3), 120, np.uint8)
        self.assertIsNone(Profile.learn([im], [im]))

    def test_another_route_does_not_fit(self):
        prior = Mock(route="other")
        with (
            patch(
                "normal_parts.profile_inspector.CutInspector.learn", return_value=prior
            ),
            patch.object(Profile, "learn") as fit,
        ):
            model = ProfileInspector.learn([], [], 7)
        fit.assert_not_called()
        self.assertIs(model.predict(None), prior.predict.return_value)

    def test_empty_output_uses_first_nonempty_check(self):
        prior, profile = Mock(), Mock()
        empty = np.zeros((4, 4), bool)
        prior.predict.return_value = empty
        mask = np.eye(4, dtype=bool)
        profile.masks.return_value = {
            "cap_all_2": empty,
            "rim_all_2": mask,
            "paired_all_2": ~mask,
        }
        self.assertIs(ProfileInspector(prior, profile).predict(None), mask)

    def test_thickness_requires_broad_warning_and_spatial_agreement(self):
        prior, profile, width = Mock(), Mock(), Mock()
        profile.anchor = SimpleNamespace(area=3)
        mask = np.zeros((5, 5), bool)
        mask[:2] = True
        prior.predict.return_value = mask
        model = ProfileInspector(prior, profile, width)
        width.masks.return_value = {"agreement_0.7": ~mask}
        self.assertIs(model.predict(None), mask)
        small = mask.copy()
        small[1] = False
        width.masks.return_value = {"agreement_0.7": small}
        self.assertIs(model.predict(None), small)
        prior.predict.return_value = small
        width.reset_mock()
        self.assertIs(model.predict(None), small)
        width.masks.assert_not_called()

    def test_replay_preserves_nonempty_misses_and_rejects_bad_counts(self):
        rows = {"a": [4, 0, 2], "b": [4, 0, 0]}
        record = {"images": {k: [4, {"mode": [2, 3]}] for k in rows}}
        self.assertEqual(
            fallback(rows, record, ["mode"]), {"a": [4, 0, 2], "b": [4, 2, 3]}
        )
        record["images"]["a"][0] = 5
        with self.assertRaises(ValueError):
            fallback(rows, record, ["mode"])
