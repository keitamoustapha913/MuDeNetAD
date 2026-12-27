import unittest

import numpy as np

from normal_parts.mode_tracks import Track, locate, rectangle
from normal_parts.mode_tracks_results import replay


class TestModeTracks(unittest.TestCase):
    def test_find_displaced(self):
        ref = np.random.default_rng(42).standard_normal((12, 10)).astype("f")
        im = np.zeros((80, 80), "f")
        im[50:62, 40:50] = ref
        x, y, s = locate(im, ref, (10, 10, 10, 12), True)
        self.assertEqual((x, y), (40, 50))
        self.assertGreater(s, 0.99)

    def test_contrast_control(self):
        ref = np.random.default_rng(42).standard_normal((12, 10)).astype("f")
        im = np.zeros((80, 80), "f")
        im[10:22, 10:20] = ref
        part = Track([im, im], [im], (10, 10, 10, 12))
        row = part.find(im * 0.1)
        self.assertGreater(row[2], 0.99)
        self.assertLess(part.strength(im * 0.1, row), part.floor)

    def test_clipping(self):
        m = np.zeros((10, 20), bool)
        rectangle(m, [-4, 3], [6, 12])
        self.assertEqual(m.sum(), 42)
        rectangle(m, [-8, 1], [-1, 10])
        self.assertEqual(m.sum(), 42)

    def test_replay(self):
        old = {"x": {"a": [10, 5, 50]}, "y": {}}
        controls = {"x": {}, "y": None}
        records = {"x": {"images": {"a": [10, {"both": [8, 9]}]}}}
        self.assertEqual(replay(old, controls, records, "both")["x"]["a"], [10, 8, 9])
        self.assertEqual(replay(old, controls, records, "fixed"), old)
        records["x"]["images"].clear()
        with self.assertRaises(ValueError):
            replay(old, controls, records, "both")

    def test_patch_identity(self):
        from normal_parts.track_identity import Identity

        patch = (12, 12, 8, 8)
        im = np.zeros((32, 32, 3), "uint8")
        im[12:20, 12:20] = 255
        model = Identity([im] * 6, [im], patch, np.ones((32, 32), bool), 42)
        self.assertFalse((model.scores(im) > model.limit).any())
        self.assertTrue((model.scores(im * 0) > model.limit).all())

    def test_predict(self):
        from unittest.mock import Mock

        from normal_parts.mode_tracks import TrackInspector

        prior, model = Mock(), Mock()
        inspector = TrackInspector(prior, model)
        model.options.return_value = {}
        self.assertIs(inspector.predict(None), prior.predict.return_value)
        mask = np.ones((4, 4), bool)
        model.options.return_value = {"clear": mask}
        self.assertIs(inspector.predict(None), mask)

    def test_confirm_only_borderline_absences(self):
        from unittest.mock import Mock, patch

        from normal_parts.mode_tracks import Tracks

        model = Tracks.__new__(Tracks)
        part = Mock()
        part.center = np.array([5, 5])
        part.box = (5, 5, 4, 4)
        part.extent = np.array([1, 1])
        part.dims = np.array([4, 4])
        part.low = part.floor = 0.8
        identity = Mock()
        identity.limit = np.ones(2)
        identity.scores.return_value = np.zeros(2)
        model.parts = [part]
        model.identities = [identity]
        model.template = None
        im = np.zeros((20, 20, 3), "uint8")
        row = np.array([5, 5, 0.9])
        part.find.return_value = row
        with (
            patch("normal_parts.mode_tracks.pose", return_value=(0, 0)),
            patch("normal_parts.mode_tracks.locate", return_value=row),
        ):
            part.strength.return_value = 0.7
            self.assertNotIn("confirm", model.options(im))
            identity.scores.return_value = np.array([0, 2])
            self.assertIn("confirm", model.options(im))
            self.assertNotIn("clear", model.options(im))
            identity.scores.return_value = np.zeros(2)
            part.strength.return_value = 0.4
            self.assertIn("confirm", model.options(im))
            full = model.options(im)["clear"]
            model.identities = [None]
            np.testing.assert_array_equal(model.options(im)["clear"], full)
