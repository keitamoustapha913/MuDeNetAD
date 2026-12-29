import unittest

import numpy as np
import torch

from normal_parts import site_exposed_region as exposure


class ExposedRegionTests(unittest.TestCase):
    def test_isolated_bright_holes_do_not_count(self):
        support = np.zeros((20, 20), bool)
        support[4:16, 4:16] = True
        background = ~support
        background[6:9, 3:7] = True
        background[11, 10] = True
        actual = exposure.exposed(background, support)
        self.assertEqual(actual.sum(), 9)
        self.assertFalse(actual[11, 10])

    def test_all_regions_must_be_partly_exposed(self):
        limits = np.array([0.03, 0.04])
        for a, b, expected in [
            (0.2, 0.3, True),
            (0.03, 0.3, False),
            (0.2, 0.04, False),
            (0.2, 0.6, False),
        ]:
            self.assertEqual(exposure.candidate(np.array([a, b]), limits), expected)

    def test_fit_uses_only_available_boundary_samples(self):
        train = np.zeros((12, 96, 96, 3), "B")
        support = np.ones((24, 24), bool)
        self.assertIsNone(exposure.fit(train, support, 42))
        support[:] = False
        support[6:18, 6:18] = True
        train[:, 24:72, 24:72, 2] = 255
        state = torch.get_rng_state()
        net = exposure.fit(train, support, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        test = train[0].copy()
        test[40:56, :44] = 0
        mask = exposure.predict(net, test, support)
        self.assertTrue(mask[12, 8])
        self.assertFalse(mask[12, 14])

    def test_no_regions_keep_prior(self):
        row = (False, True, 100, 100, 90)
        result = exposure.extend(None, {42: {"cell_outline": [row]}}, {}, {})
        for key in exposure.METHODS:
            self.assertEqual(result[42][key], [row])
