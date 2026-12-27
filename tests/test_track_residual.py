import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.mode_band import Band, fit
from normal_parts.track_residual import Profile, scales


class BandTest(unittest.TestCase):
    def model(self):
        m = Band()
        m.axis = False
        m.reverse = False
        m.inside = m.cover = np.ones((40, 10), bool)
        m.coord = np.zeros((40, 10, 2), "f")
        m.parts = []
        m.net = lambda x: torch.stack([x[:, 0], -x[:, 0]], 1) * 10
        return m

    def test_partial_change_ignores_occluded_pixels(self):
        m = self.model()
        mask = m.cover.copy()
        mask[3:7, 3:6] = False
        m.valid = Mock(return_value=mask)
        z = np.full((40, 10, 3), 255, "uint8")
        z[:16] = 0
        actual = m.options(z, 0)["band_0.5"]
        mask[16:] = False
        np.testing.assert_array_equal(actual, mask)

    def test_full_and_consistent(self):
        m = self.model()
        z = np.full((40, 10, 3), 255, "uint8")
        self.assertEqual(m.options(z, 0), {})
        self.assertTrue(m.options(z, 1)["band_0.5"].all())

    def test_zero_visible(self):
        m = self.model()
        m.valid = Mock(return_value=np.zeros_like(m.cover))
        self.assertEqual(m.options(np.zeros((40, 10, 3), "uint8"), 0), {})

    def test_fit_separates_colors(self):
        x = np.array([[-1, -1, 1, 0, 0], [1, 1, -1, 0, 0]], "f")
        net = fit(x, [0, 1], 42)
        self.assertEqual(net(torch.from_numpy(x)).argmax(1).tolist(), [0, 1])


class ProfileTest(unittest.TestCase):
    def test_unavailable_template(self):
        p = Profile.__new__(Profile)
        p.icons = np.zeros((2, 10, 12, 3), "f")
        self.assertEqual(p.recognize(np.zeros((12, 10, 3), "uint8")), (0, 0))

    def test_displaced_symbol(self):
        p = Profile.__new__(Profile)
        z = np.zeros((48, 48, 3), "uint8")
        z[12:22, 16:30] = 200
        p.icons = scales(z)[8:26, 11:35, :3][None].copy()
        similarity, _ = p.recognize(np.roll(z, 7, axis=0))
        self.assertGreater(similarity, 0.99)

    def test_reference_choice_and_local_change(self):
        p = Profile.__new__(Profile)
        x = np.full((60, 65, 3), 190, "uint8")
        p.mean = np.stack([scales(x * 0), scales(x)])
        p.std = np.zeros_like(p.mean)
        x[20:35, 20:35] = 0
        group, _, field = p.match(x)
        self.assertEqual(group, 1)
        self.assertGreater(field[27, 27], 10)
        self.assertEqual(field[50, 50], 0)


class InspectorTest(unittest.TestCase):
    def test_inactive_without_tracks(self):
        from normal_parts.track_residual import ResidualInspector

        prior = Mock()
        inspector = ResidualInspector.learn(prior, None, None, None, 7)
        self.assertIs(inspector.predict(None), prior.predict.return_value)

    def test_keep_movement_and_extent(self):
        from normal_parts.track_residual import ResidualInspector

        prior, model, layer = Mock(), Mock(), Mock()
        inspector = ResidualInspector(prior, model, layer)
        model.options.return_value = ([], {"1.5_2": "local"})
        for movement, extent in [({"clear": True}, {}), ({}, {"change": True})]:
            model.tracks.options.return_value = movement
            layer.options.return_value = extent
            self.assertIs(inspector.predict(None), prior.predict.return_value)
        model.tracks.options.return_value = {}
        layer.options.return_value = {}
        self.assertEqual(inspector.predict(None), "local")
