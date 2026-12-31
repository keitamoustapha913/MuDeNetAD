import unittest
from unittest.mock import Mock

import numpy as np
import torch

from divider_presence import (
    LearnedGrid,
    Presence,
    contrastive,
    install,
    neighbors,
    normalized,
)
from normal_parts.live_grid import Grid
from normal_parts.live_scene import Scene


class PresenceTests(unittest.TestCase):
    def test_synthetic_gap_gain_and_shift(self):
        raw = np.full((24, 6, 4, 33), 20, dtype="f")
        raw[:, :, :, 12:20] = 140
        adjacent = np.full_like(raw, 20)
        state = torch.get_rng_state()
        predict = contrastive(raw, [adjacent], 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        example = raw[0].copy()
        example[2] = 20
        expected = np.arange(6) == 2
        for array in (example, example * 0.5 + 10, np.roll(example, 5, axis=-1)):
            np.testing.assert_array_equal(predict(array), expected)
        np.testing.assert_array_equal(predict(raw), False)

    def test_batch_is_independent(self):
        raw = np.random.default_rng(42).random((8, 5, 4, 33), dtype="f") * 100
        batch = normalized(raw, raw)
        np.testing.assert_array_equal(batch, np.stack([normalized(a, a) for a in raw]))

    def test_outside_neighbors_are_rejected(self):
        regions = [(1, slice(1, 10), slice(2, 7))]
        self.assertIsNone(neighbors(regions, (10, 20), -1))
        self.assertIsNone(neighbors(regions, (10, 20), 1))
        self.assertEqual(neighbors(regions, (12, 20), 1)[0][-1], slice(7, 12))

    def test_legacy_warning_cannot_override_network(self):
        image = np.zeros((100, 640, 3), np.uint8)
        prior = np.zeros(image.shape[:2], bool)
        prior[3, 4] = True
        obj = np.zeros((50, 320), np.uint8)
        infer = Mock(return_value=(obj, obj, obj, np.ones_like(obj)))
        old = Grid((infer, {}), None, None, None)
        detector = Mock()
        detector.predict.return_value = np.zeros_like(prior)
        model = LearnedGrid(old, detector)
        np.testing.assert_array_equal(model.predict(image, prior), prior)
        obj[1, 2] = 1
        detector.predict.return_value[4, 10] = True
        result = model.predict(image, prior)
        self.assertTrue(result[4, 10])
        self.assertEqual(result.sum(), 5)
        self.assertEqual(infer.call_count, 2)

    def test_non_grid_scene_is_unchanged(self):
        scene = Scene(None, None, None)
        self.assertIs(install(scene, None, None, 7), scene)

    def test_no_gap_does_not_decode(self):
        image = np.zeros((20, 40, 3), np.uint8)
        decode = Mock()
        model = Presence(
            [(0, slice(0, 20), slice(2, 35))], lambda raw: np.array([False]), decode
        )
        self.assertFalse(model.predict(image).any())
        decode.assert_not_called()


class ExposureTests(unittest.TestCase):
    def test_reference_is_not_a_label(self):
        from divider_gain_check import changes

        before = np.array([[True, False], [True, False], [False, False]])
        after = np.array([[False, True], [True, False], [False, True]])
        self.assertEqual(
            changes(before, after),
            {"changed_views": 2, "added_interfaces": 2, "lost_interfaces": 1},
        )

    def test_relative_reference(self):
        from divider_gain_check import relative

        data = (
            np.random.default_rng(42).uniform(10, 160, size=(3, 8, 4, 33)).astype("f")
        )
        np.testing.assert_allclose(relative(data), relative(data * 0.5 + 5), rtol=1e-5)
