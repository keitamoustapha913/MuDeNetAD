import unittest

import numpy as np

from normal_parts.shared_material_edge import Boundary, Edge, Inspector, Scene, crossing


class MaterialEdgeTest(unittest.TestCase):
    def setUp(self):
        self.mass = np.zeros((32, 24), dtype="f")
        self.mass[8:25, 4:18] = 1
        self.edge = Edge.learn(self.mass[None], [[0, 0]], 0, True)

    def test_short_runs_are_ignored(self):
        rows = np.array([[1] * 5 + [0] + [1] * 6, [0] * 12])
        np.testing.assert_array_equal(crossing(rows, 1), [6, 12])

    def test_no_material(self):
        self.assertIsNone(
            Boundary.select(None, np.zeros((3, 32, 24)), np.zeros((3, 2)))
        )
        self.assertIsNone(self.edge.predict(self.mass * 0, (0, 0), self.mass.shape))

    def test_reference_choice(self):
        shifts = np.array([[-2, 1], [0, 0], [2, -1]])
        moved = np.stack([np.roll(self.mass, s, axis=(0, 1)) for s in shifts])
        check = Boundary.select(None, moved, shifts)
        self.assertTrue(check.chosen.camera)
        self.assertEqual(check.chosen.base, 8)
        fixed = Boundary.select(None, np.stack([self.mass] * 3), shifts)
        self.assertFalse(fixed.chosen.camera)

    def test_rotated_and_shifted_strip(self):
        shifted = np.roll(self.mass, (5, -1), axis=(0, 1))
        expected = np.zeros_like(self.mass, dtype=bool)
        expected[8:11, 5:19] = True
        for rotation, shift in enumerate([(2, -1), (-1, -2), (-2, 1), (1, 2)]):
            edge = Edge.learn(
                np.rot90(self.mass, -rotation)[None], [[0, 0]], rotation, True
            )
            field = np.rot90(shifted, -rotation)
            mask = edge.predict(field, shift, field.shape)
            np.testing.assert_array_equal(mask, np.rot90(expected, -rotation))

    def test_margin_and_prior(self):
        check = Boundary(None, self.edge, self.edge)
        prior = np.zeros_like(self.mass, dtype=bool)
        near = check.decide(np.roll(self.mass, 1, axis=0), (0, 0), prior)
        self.assertTrue(near["strict"].any())
        self.assertFalse(near["joint"].any())
        far = np.roll(self.mass, 3, axis=0)
        prior[0, 0] = True
        out = check.decide(far, (0, 0), prior)
        self.assertEqual(out["joint"].sum(), 43)
        self.assertTrue(out["joint"][0, 0])
        self.assertIs(out["empty"], prior)
        prior[0] = True
        self.assertIs(check.decide(far, (0, 0), prior)["joint"], prior)

    def test_no_wraparound(self):
        moved = np.roll(self.mass, 3, axis=0)
        mask = self.edge.predict(moved, (0, 10), moved.shape)
        self.assertFalse(mask[:, 8:].any())

    def test_scene_motion_tracks_both_axes(self):
        image = np.random.default_rng(42).integers(
            0, 256, (160, 192, 3), dtype=np.uint8
        )
        for axis in (0, 1):
            scene = Scene.learn([image], [image], axis)
            self.assertEqual(scene.limit, 0)
            for shift in (-3, 3):
                self.assertEqual(
                    scene.motion(np.roll(image, shift * 4, axis=axis)), shift
                )

    def test_ineligible_product(self):
        class Base:
            def predict(self, image):
                return image

        self.assertIs(Inspector(Base(), None).predict(self.mass), self.mass)
