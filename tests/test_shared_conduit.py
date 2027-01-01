import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_conduit import Conduit, Inspector, association, observe, trace


class ConduitTest(unittest.TestCase):
    def setUp(self):
        self.pair = SimpleNamespace(
            points=lambda im: np.array([[20.0, 40.0], [140.0, 40.0]])
        )
        self.img = np.zeros((80, 160, 3), "B")
        self.img[35:46, 28:132] = [40, 100, 180]

    def test_association_ignores_constant_appearance(self):
        colors = np.random.default_rng(42).integers(0, 200, (30, 3))
        patches = np.full((30, 5, 7, 3), 40, dtype="B")
        patches[:, 2, 4] = colors
        scores = association(colors, patches)
        self.assertAlmostEqual(scores[2, 4], 1)
        self.assertAlmostEqual(scores.sum(), 1)

    def test_trace_both_orientations(self):
        for im in [self.img, np.rot90(self.img).copy()]:
            points = (
                np.array([[20.0, 40.0], [140.0, 40.0]])
                if im is self.img
                else np.array([[40.0, 20.0], [40.0, 140.0]]) * 2
            )
            pair = SimpleNamespace(points=lambda _, p=points: p)
            obs = observe(im, pair)
            np.testing.assert_array_equal(obs[0], [40, 100, 180])
            self.assertEqual(obs[1], 1)
            raw, line = trace(im, obs, 5)
            self.assertGreater((line & raw).sum(), 0.7 * raw.sum())

    def test_insufficient_evidence(self):
        obs = observe(self.img, self.pair)
        self.assertIsNone(trace(np.zeros_like(self.img), obs, 5))
        self.assertIsNone(observe(self.img, SimpleNamespace(points=lambda _: [])))
        self.assertIsNone(Conduit.learn(None, [self.img], [self.img]))

    def test_expected_color_and_large_alarm(self):
        model = Conduit(self.pair, np.array([[40, 100, 180]]), 20, None, 5, None)
        prior = np.zeros(self.img.shape[:2], bool)
        self.assertIs(model.options(self.img, prior)["complete"], prior)
        model.colors[:] = 0
        prior[:] = True
        self.assertIs(model.options(self.img, prior)["complete"], prior)
        self.assertIs(
            Inspector(SimpleNamespace(predict=lambda im: prior), None).predict(
                self.img
            ),
            prior,
        )
