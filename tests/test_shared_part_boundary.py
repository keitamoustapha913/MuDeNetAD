import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_part_boundary import (
    Boundary,
    Study,
    appearance,
    centroid,
    draw,
    edges,
    fit,
    perturb,
    pitch_outline,
    split,
)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.center = np.array([25.0, 25.0])
        self.size = np.array([24.0, 16.0])
        self.basis = np.eye(2)
        self.im = np.zeros((100, 100, 3), "B")
        self.im[35:67, 27:75] = 180

    def test_outward_samples(self):
        a = edges(self.im, self.center, self.basis, self.size, 4)
        self.assertEqual(a.shape, (4, 17, 4))
        self.assertTrue((a[:, 0, 0] > 0.6).all())
        self.assertFalse(a[:, -1, 0].any())
        self.assertTrue((abs(a[:, :, 2].argmax(1) - 8) <= 1).all())

    def test_perturbation_and_inverse_shift(self):
        line = np.arange(13, dtype="f")[None, :, None]
        x, y = perturb(line, 3)
        np.testing.assert_array_equal(x[:, 3] + 2 * y, 6)
        np.testing.assert_array_equal(x[0], np.arange(7))
        np.testing.assert_array_equal(x[-1], np.arange(6, 13))

    def test_learning_on_synthetic_edges(self):
        a = edges(self.im, self.center, self.basis, self.size, 4)
        predict = fit(a, 4, 42)
        x, y = perturb(a, 4)
        self.assertLess(abs(predict(x) - y).mean(), 0.2)

    def test_offsets_follow_part_orientation(self):
        basis = np.array([[0.0, -1.0], [1.0, 0.0]])
        a = draw((100, 100), self.center, basis, self.size, np.zeros(4))
        b = draw(a.shape, self.center, basis, self.size, np.array([2, 0, 0, 0]))
        self.assertEqual(np.where(a)[0].min() - np.where(b)[0].min(), 4)
        self.assertEqual(np.where(a)[1].min(), np.where(b)[1].min())

    def test_reflection(self):
        self.im[:, :45] = 100
        box = (None, self.center, self.basis, self.size)
        np.testing.assert_allclose(
            appearance(self.im, box, 0), appearance(self.im, box, 1)[::-1]
        )

    def test_learn_start_from_brightness_or_color(self):
        profile = np.array([[0, 40, 20]] * 3 + [[40, 0, 20]] * 5)
        self.assertEqual(split(profile), 3 / 8)
        self.assertEqual(split([1, 1, 1, 3]), 0.75)

    def test_reject_partial_overlap(self):
        model = Boundary.__new__(Boundary)
        model.methods = {"test": None}
        model.body = SimpleNamespace(locate=lambda *args: (np.ones((2, 2), bool), None))
        old = np.eye(4, dtype=bool)
        self.assertIs(model.locate(None, None, old)["test"], old)

    def test_skip_missing_repeated_structure(self):
        model = Study([], [], 0, None, SimpleNamespace(limits={}), 42)
        self.assertEqual(model.locate(None, None, None), {})

    def test_do_not_overwrite_prior_experiment_methods(self):
        with open(Study.archive) as f:
            names = {
                line.split()[2]
                for line in f
                if line.startswith("splicing_connectors net42 ")
            }
        self.assertIn(Study.baseline, names)
        self.assertFalse(any(name.startswith("boundary_") for name in names))

    def test_centroid_not_affected_by_lighting_scale(self):
        rows = np.array([[0, 1, 1, 0], [0, 2, 2, 0], [0, 0, 0, 0]], "f")
        np.testing.assert_array_equal(centroid(rows), [1.5, 1.5, np.inf])

    def test_pitch_mirrors_sites_and_preserves_repeat_distance(self):
        boxes = [(None, self.center, self.basis, self.size)] * 2
        means = []
        for i in [0, 1, 3]:
            scores = np.zeros((2, 3))
            scores.flat[i] = 1
            mask = pitch_outline((100, 100), boxes, scores, 5, 0.25)
            y, x = np.where(mask)
            means.append([x.mean(), y.mean()])
        self.assertAlmostEqual(means[1][1] - means[0][1], 10)
        self.assertAlmostEqual(means[0][0] - means[2][0], 12)

    def test_prior_is_required(self):
        model = Study.__new__(Study)
        model.methods = ("boundary_pitch",)
        self.assertIsNone(model.locate(None, None, np.zeros(1))["boundary_pitch"])
