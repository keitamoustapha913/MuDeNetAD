import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_link_profile import (
    Profiles,
    describe,
    detached,
    errors,
    fit,
    interpolate,
    paint,
    project,
)


class ProfileTest(unittest.TestCase):
    def setUp(self):
        self.pixels = np.full((41, 81, 3), 60, dtype=np.uint8)
        self.pixels[18:23] = [180, 90, 30]
        self.normal = describe(self.pixels, 5)
        self.pixels[:, 40] = 60
        self.cut = describe(self.pixels, 5)

    def test_hidden_slice_does_not_change_its_neighbors(self):
        np.testing.assert_array_equal(self.normal.context[35], self.cut.context[35])
        self.assertGreater(self.normal.target[35].sum(), 0)
        self.assertFalse(self.cut.target[35].any())

    def test_interpolation_detects_gap(self):
        np.testing.assert_allclose(errors(self.normal, interpolate), 0)
        self.assertEqual(errors(self.cut, interpolate).argmax(), 35)

    def test_neural_prediction_generalizes_to_missing_section(self):
        predict = fit([self.normal], 7)
        self.assertGreater(errors(self.cut, predict)[35], 1)
        self.assertLess(errors(self.normal, predict).max(), 0.1)

    def test_orientation_and_boundary(self):
        y, x = np.indices((81, 41))
        p = SimpleNamespace(along=y - 40, across=20 - x)
        scores = np.zeros(len(self.cut.center))
        scores[35] = 1
        self.assertIsNone(paint(p, self.cut, scores, 1, 5))
        mask = paint(p, self.cut, scores, 0.5, 5)
        self.assertEqual(mask.sum(), 25)
        self.assertTrue(mask[38:43, 18:23].all())

    def test_skip_short_and_uncolored(self):
        self.assertIsNone(describe(self.pixels[:, :10], 5))
        self.assertIsNone(describe(self.pixels * 0, 5))

    def test_preserve_previous_warning(self):
        study = Profiles.__new__(Profiles)
        study.methods = {"neural_profile": None}
        self.assertEqual(study.locate(None, None, np.ones(1)), {"neural_profile": None})

    def test_requires_learned_spacing(self):
        study = Profiles([], [], 0, None, SimpleNamespace(step=None), 7)
        self.assertFalse(study.methods)

    def test_follow_main_path_past_a_distant_object(self):
        image = self.pixels.copy()
        image[18:23, 40] = [180, 90, 30]
        image[2:7, 36:45] = [180, 90, 30]
        self.assertGreater(abs(describe(image, 5).center).max(), 3)
        local = describe(image, 5, True)
        np.testing.assert_allclose(local.center, self.normal.center, atol=1e-6)
        np.testing.assert_allclose(errors(local, interpolate), 0)

    def test_no_training_pairs(self):
        study = Profiles(
            [], [], 0, SimpleNamespace(methods=True), SimpleNamespace(step=5), 7
        )
        self.assertEqual(study.locate(None, None, None), {})

    def test_isolate_material_when_one_path_is_intact(self):
        mask = np.zeros((15, 31), bool)
        mask[4:6] = True
        mask[10:12, 8:15] = True
        extra = detached(mask)
        self.assertEqual(extra.sum(), 14)
        self.assertTrue(extra[10:12, 8:15].all())
        mask[:, 16] = False
        self.assertFalse(detached(mask).any())

    def test_two_full_paths_are_ambiguous(self):
        mask = np.zeros((15, 31), bool)
        mask[[4, 9]] = True
        self.assertFalse(detached(mask).any())

    def test_project_onto_rotated_pair(self):
        y, x = np.indices((41, 41))
        p = SimpleNamespace(along=y - 20, across=20 - x)
        mask = np.zeros((15, 31), bool)
        mask[8, 19] = True
        result = project(p, mask)
        self.assertEqual(result.sum(), 1)
        self.assertTrue(result[24, 19])
