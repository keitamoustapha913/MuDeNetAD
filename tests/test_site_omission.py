import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_omission as om


class OmissionTest(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((80, 80, 3), "B")
        self.empty = np.zeros(self.im.shape[:2], bool)
        self.left = np.indices((20, 20))[1] < 10
        self.ref = SimpleNamespace(
            masks=[self.left, ~self.left], model=None, mean=np.zeros((20, 20, 3), "f")
        )
        self.model = om.Omission(
            self.ref, None, np.zeros((2, 2, 6)), 2, np.array([0.7, 0.7])
        )

    def test_preserve_nonempty_masks(self):
        m = ~self.empty
        self.assertTrue(all(v is m for v in self.model.options(None, m)))

    def test_no_regions(self):
        self.assertIsNone(om.Omission.learn(None, [self.im], [self.im], 42))

    def test_simulation_is_repeatable_and_keeps_uniform_regions(self):
        x = om.omissions([self.im], self.ref.masks, 42, 5)
        np.testing.assert_array_equal(x, om.omissions([self.im], self.ref.masks, 42, 5))
        self.assertEqual(x.shape, (5, 7, 6))
        self.assertFalse(x.any())

    def test_transfer_requires_matching_origin(self):
        prob = self.ref.mean.copy()
        prob[:, :, 0] = 1
        with (
            patch.object(om, "probabilities", return_value=prob),
            patch.object(om, "score", return_value=np.array([5, 1])),
        ):
            z = self.model.options(self.im, self.empty)
            self.assertFalse(z[-2].any())
            self.assertTrue(z[-1][:, 60:].all())
            self.assertFalse(z[-1][:, :30].any())
        with (
            patch.object(om, "probabilities", return_value=prob),
            patch.object(om, "score", return_value=np.array([1, 5])),
        ):
            self.assertFalse(self.model.options(self.im, self.empty)[-1].any())

    def test_multiple_changes_do_not_imply_single_omission(self):
        with (
            patch.object(om, "score", return_value=np.array([5, 1])),
            patch.object(om, "probabilities", return_value=self.ref.mean),
        ):
            z = self.model.options(self.im + 100, self.empty)
            self.assertTrue(z[1].all())
            self.assertFalse(z[-1].any())
