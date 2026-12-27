import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.filament import (
    FilamentInspector,
    SpatialFilament,
    agree,
    filament,
    strongest,
)
from normal_parts.filament_results import replay
from normal_parts.warning_cache import score


class FilamentTest(unittest.TestCase):
    def test_examples_are_reproducible_and_local(self):
        image = np.full((64, 64, 3), 120, np.uint8)
        altered, label = filament(image, np.random.default_rng(42))
        copy, other = filament(image, np.random.default_rng(42))
        np.testing.assert_array_equal(altered, copy)
        np.testing.assert_array_equal(label, other)
        self.assertTrue((altered != image).any())
        self.assertTrue(0 < label.sum() < image.shape[0] * image.shape[1])
        self.assertTrue(np.all((label >= 0) & (label <= 1)))
        self.assertTrue((image == 120).all())

    def test_strongest_region_uses_total_evidence(self):
        field = np.full((20, 20), -1.0, dtype="f")
        self.assertFalse(strongest(field)[1].any())
        field[0, 0] = 9
        field[12:15, 5:7] = 2
        value, mask = strongest(field)
        self.assertEqual(value, 12.0)
        self.assertEqual(mask.sum(), 6)
        self.assertFalse(mask[0, 0])

    def test_repeated_edge_suppressed_and_rare_signal_kept(self):
        normal = np.full((32, 32), -1.0, dtype="f")
        normal[2, 2] = 5
        new = normal.copy()
        new[20, 20] = 3
        net = Mock()
        net.raw.side_effect = lambda im: im.copy()
        with patch("normal_parts.filament.SurfaceNet.learn", return_value=net):
            model = SpatialFilament.learn([normal] * 20, [normal], 2)
        self.assertEqual(model.limit, 0.0)
        self.assertFalse(model.predict(normal).any())
        np.testing.assert_array_equal(model.predict(new), new != normal)

    def test_silent_fallback_preserves_existing_predictions(self):
        original = np.eye(16, dtype=bool)
        prior = Mock()
        prior.predict.return_value = original
        models = [Mock(), Mock()]
        detector = FilamentInspector(prior, models)
        self.assertIs(detector.predict(None), original)
        models[0].predict.assert_not_called()

    def test_replay_matches_direct_prediction(self):
        a = np.eye(10, dtype=bool)
        b = np.fliplr(a)
        truth = a.copy()
        for other in (b, a | b):
            joint = a & other
            counts = [score(m, truth) for m in (a, other, joint)]
            old = {"key": [10, 0, 0]}
            record = {"images": {"key": [[3, 4], *counts]}, "limits": [2, 3]}
            rows = replay(old, record, "union")
            self.assertEqual(rows["key"], score(agree(a, other), truth))
            record["limits"][1] = 4
            self.assertEqual(replay(old, record, "union"), old)
            record["images"]["key"][-1] = [10, 12, 12]
            with self.assertRaises(ValueError):
                replay(old, record, "union")
