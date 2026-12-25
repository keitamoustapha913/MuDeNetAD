"""Check candidate geometry, simulated normal-only training, and paired decisions."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.film import Film, candidates, features, patches, project, simulate
from normal_parts.film_layers import overlay


class TestFilm(unittest.TestCase):
    def setUp(self):
        self.image = np.full((220, 230, 3), [35, 85, 200], dtype="B")
        self.rows = np.array([[110, 100, 70]])
        self.truth = np.zeros(self.image.shape[:2], bool)
        self.truth[80:120, 36:185] = True

    def test_surface_band(self):
        self.assertEqual(candidates(self.image, self.rows).shape, (0, 8))
        for im, rows, truth in [
            (self.image, self.rows, self.truth),
            (self.image.transpose(1, 0, 2), np.array([[100, 110, 70]]), self.truth.T),
        ]:
            im = overlay(im, truth, 0.3)
            poses = candidates(im, rows)
            self.assertGreater(len(poses), 0)
            m = project(truth.shape, poses[0])
            self.assertGreater((m & truth).sum() / m.sum(), 0.94)
            self.assertGreater((m & truth).sum() / truth.sum(), 0.82)
            self.assertEqual(features(patches(im, poses)).shape, (len(poses), 36))

    def test_training_is_repeatable(self):
        rng = np.random.default_rng(42)
        z = rng.uniform(5, 210, (16, 2, 13, 53, 3)).astype("f")
        a = features(z)
        fake = simulate(z, rng)
        self.assertGreater(np.mean(fake[:, :, 10:] - z[:, :, 10:]), 0)
        state = torch.get_rng_state()

        def run():
            model = Film.fit(None, a, features(fake), 42, steps=8)
            return model.score(a)

        np.testing.assert_array_equal(run(), run())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_both_checks_must_select_the_same_band(self):
        inventory = Mock()
        inventory.components.return_value = (self.rows, [0])
        model = Film(inventory, None, None, None, np.array([0.6, 1.0]))
        poses = np.array(
            [[0.7, 0, 0, -20, 20, 110, 100, 70], [0.5, 90, 0, -20, 20, 110, 100, 70]],
            dtype="f",
        )
        with patch("normal_parts.film.candidates", return_value=poses):
            with patch.object(model, "score", return_value=np.array([0.0, 2.0])):
                self.assertIsNone(model.predict(self.image))
            with patch.object(model, "score", return_value=np.array([1.5, 2.0])):
                np.testing.assert_array_equal(
                    model.predict(self.image), project(self.truth.shape, poses[0])
                )
        inventory.components.return_value = None
        self.assertIsNone(model.predict(self.image))
        self.assertIsNone(Film.learn(inventory, [self.image], [self.image], 42))

    def test_learned_foreground_recovers_faded_component(self):
        from types import SimpleNamespace

        from normal_parts.film_recovery import Foreground

        y, x = np.ogrid[:128, :128]
        disk = (x - 64) ** 2 + (y - 64) ** 2 <= 40**2
        image = np.full((128, 128, 3), [200, 210, 220], dtype="B")
        image[disk] = [45, 115, 200]
        inventory = SimpleNamespace(
            part=np.ones_like(disk), level=150, count=1, lower=36
        )
        rng = torch.get_rng_state()
        model = Foreground.learn(inventory, [image] * 4, 42, steps=150)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        recovered = model.locate(overlay(image, disk, 0.3))
        self.assertIsNotNone(recovered)
        np.testing.assert_allclose(recovered[0], [64, 64, 40], atol=2)
        self.assertIsNone(model.locate(np.full_like(image, 210)))

    def test_recovery_replaces_only_the_location_source(self):
        inventory = Mock()
        model = Film(inventory, None, None, None, np.ones(2), foreground=Mock())
        model.foreground.locate.return_value = self.rows
        with patch.object(
            model, "at_positions", return_value=iter([("joint", self.truth)])
        ) as evaluate:
            self.assertIs(model.predict(self.image), self.truth)
            evaluate.assert_called_once_with(self.image, self.rows)
        model.foreground.locate.return_value = None
        self.assertIsNone(model.predict(self.image))
        inventory.components.assert_not_called()
