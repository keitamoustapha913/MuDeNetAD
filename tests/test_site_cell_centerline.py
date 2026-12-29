import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_cell_centerline as line
from normal_parts import site_cell_extensions as extensions


class CenterlineTest(unittest.TestCase):
    def setUp(self):
        self.patches = np.zeros((32, 55, 53, 3), "B")
        self.patches[:, 28:31, 10:44] = (70, 90, 110)

    def test_offsets_and_distal_masking(self):
        ok, values = line.targets(self.patches)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(values, 2)
        flipped = self.patches[:, ::-1]
        np.testing.assert_allclose(line.targets(flipped)[1], -values)
        hidden = self.patches.copy()
        hidden[:, :, 16:] = 0
        torch.testing.assert_close(line.inputs(hidden), line.inputs(self.patches))
        self.assertIsNone(line.fit(hidden, 42))

    def test_repeatable_training_and_reflection_symmetry(self):
        before = torch.random.get_rng_state()

        def infer():
            model = line.fit(self.patches, 7, steps=4)
            self.assertEqual(line.offsets(model, self.patches[0], 56).shape, (34,))
            z = line.estimate(model, self.patches)
            np.testing.assert_allclose(
                line.estimate(model, self.patches[:, ::-1]), -z, atol=1e-6
            )
            return z

        np.testing.assert_allclose(infer(), infer())
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_reflection_scores_are_invariant_and_optional(self):
        def asymmetric(_, a):
            return a[:, 29, 12, 2].astype("f")

        with patch.object(extensions, "predict", side_effect=asymmetric):
            scores = extensions.score_views(None, self.patches, True)
            np.testing.assert_array_equal(
                scores, extensions.score_views(None, self.patches[:, ::-1], True)
            )
            np.testing.assert_allclose(scores, 55)
            np.testing.assert_allclose(
                extensions.score_views(None, self.patches, False), 110
            )

    def test_predicted_shift_rotates_with_the_component(self):
        base = self.patches[0].copy()
        base[:, 20:] = 0
        center = np.array([70.0, 70.0])
        bank = extensions.paths()
        with patch.object(line, "offsets", return_value=np.full(34, 3.0)):

            def draw(axis):
                return extensions.outline(
                    (base, center, np.array(axis)),
                    (141, 141),
                    1,
                    bank,
                    56,
                    centerline=True,
                )

            horizontal = draw([1.0, 0.0])
            self.assertTrue(horizontal[73, 116])
            self.assertFalse(horizontal[69, 116])
            np.testing.assert_array_equal(np.rot90(horizontal), draw([0.0, -1.0]))
