import unittest
from unittest.mock import patch

import numpy as np

from context_density import select
from context_mass import Regional, Spatial, groups
from context_mass_check import inventory
from moving_modes_report import summary


class MassTests(unittest.TestCase):
    def test_components(self):
        field = np.array([[4.0, 4.0, 0.0, 6.0]])
        ids, scores = groups(field, 1.0)
        np.testing.assert_array_equal(ids, [[1, 1, 0, 2]])
        np.testing.assert_allclose(scores[:, 1], [3, 6, 6 / np.sqrt(2)])
        np.testing.assert_array_equal(scores[:, 2], [5, 5, 5])

    def test_peak(self):
        rng = np.random.default_rng(42)
        valid = rng.normal(size=(6, 28, 40)).astype("f")
        model = Regional(valid)
        for f in valid:
            self.assertFalse(any(m.any() for m in model.options(f).values()))
        field = valid[0] * 2
        np.testing.assert_array_equal(
            model.options(field)["peak"], select(field, valid.max(), model.level)
        )

    def test_envelope(self):
        train = np.zeros((2, 30, 30), "f")
        train[0, 10, 10] = 7
        valid = np.zeros_like(train)
        valid[0, 2, 2] = 3
        with patch("context_mass.maps", side_effect=lambda m, x: iter(x)):
            model = Spatial(None, train, valid)
        for f in valid:
            self.assertFalse(any(m.any() for _, m in model.options(f)))
        f = train[0].copy()
        f[10, 12] = 6
        masks = dict(model.options(f))
        self.assertFalse(masks["expanded"].any())
        self.assertTrue(masks["local1"][10, 12])
        self.assertFalse(masks["local9"][10, 12])
        self.assertIs(model.refine(None, f, "expanded"), f)

    def test_prior(self):
        for seed, count in ((42, 90), (7, 92)):
            self.assertEqual(summary(inventory(seed))[0], count)

    def test_priority(self):
        from unittest.mock import Mock

        from context_mass import SurfaceCascade

        model = SurfaceCascade.__new__(SurfaceCascade)
        model.local = None
        model.thresholds = (2, 1)
        model.surface = Mock()
        mask = np.ones((8, 8), bool)
        self.assertIs(model.refine(None, mask), mask)
        image = np.zeros((8, 8, 3), "uint8")
        with patch("context_mass.maps", return_value=iter([np.full((2, 2), 3)])):
            self.assertTrue(model.refine(image, ~mask).all())
        model.surface.refine.assert_not_called()
        with patch("context_mass.maps", return_value=iter([np.zeros((2, 2))])):
            model.refine(image, ~mask)
        model.surface.refine.assert_called_once()
