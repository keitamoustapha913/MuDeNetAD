import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.site_surface_patch import SurfacePatch, examples


class SurfacePatchTests(unittest.TestCase):
    def setUp(self):
        self.mass = SimpleNamespace(weights=np.arange(512), threshold=1)
        self.unseen = SimpleNamespace(table=np.arange(32768) == 32767, limit=1)
        self.image = np.zeros((25, 30, 3), "B")
        self.image[5:17, 5:17] = 128
        self.image[8:13, 8:13] = 255
        self.image[20:23, 20:23] = 255
        self.prior = np.ones(self.image.shape[:2], bool)
        self.model = SurfacePatch(Mock(return_value=torch.tensor(1.0)))

    def test_only_refine_supported_warning(self):
        empty = ~self.prior
        self.assertIs(self.model.predict(None, None, None, empty), empty)
        self.unseen.limit = 17
        self.assertIs(
            self.model.predict(None, self.unseen, self.image, self.prior), self.prior
        )
        self.model.net.assert_not_called()

    def test_keep_largest_patch_and_exclude_it_from_material_fraction(self):
        result = self.model.predict(self.mass, self.unseen, self.image, self.prior)
        self.assertTrue(result[10, 10])
        self.assertFalse(result[21, 21])
        features = self.model.net.call_args.args[0]
        np.testing.assert_allclose(features.numpy(), np.array([144 - 25, 25]) / 750)
        self.model.net.return_value = torch.tensor(-1.0)
        self.assertIs(
            self.model.predict(self.mass, self.unseen, self.image, self.prior),
            self.prior,
        )

    def test_no_erasure_from_scattered_specks(self):
        image = np.zeros_like(self.image)
        image[::6, ::6] = 255
        self.assertIs(
            self.model.predict(self.mass, self.unseen, image, self.prior), self.prior
        )

    def test_synthetic_examples_are_repeatable(self):
        fragment = SimpleNamespace(template=np.ones((7, 7)), scale=1)
        args = self.mass, fragment, [self.image], 7
        rows = examples(*args)
        np.testing.assert_array_equal(rows, examples(*args))
        self.assertEqual(set(rows[:, 2]), {0, 1})
        self.assertTrue(((rows >= 0) & (rows <= 1)).all())
