import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_region_transfer import Transfer, full


class TestTransfer(unittest.TestCase):
    def setUp(self):
        self.model = Transfer.__new__(Transfer)
        self.model.model = None
        mask = np.ones((32, 32), bool)
        self.model.masks = [mask]
        self.model.scatter = [1.0]
        self.model.limit = [0]
        self.model.mean = np.zeros((32, 32, 3), np.float32)
        self.model.mean[:, :, 0] = 1
        self.prior = full(mask, (64, 64))
        self.p = self.model.mean.copy()
        self.p[:, :12] = [0, 1, 0]

    def options(self):
        with patch(
            "normal_parts.site_region_transfer.probabilities", return_value=self.p
        ):
            return self.model.options(None, self.prior)

    def test_selects_largest_connected_intrusion(self):
        self.p[:8, -8:] = [0, 1, 0]
        direct, guarded, compact = self.options()
        np.testing.assert_array_equal(direct, guarded)
        np.testing.assert_array_equal(compact, guarded)
        self.assertTrue(direct[:, :24].all())
        self.assertFalse(direct[:, 24:].any())

    def test_background_loss_and_ordinary_variation(self):
        self.model.limit = [32 * 12]
        self.assertIs(self.options()[0], self.prior)
        self.model.limit = [0]
        self.p[:, :12] = [0, 0, 1]
        self.assertIs(self.options()[0], self.prior)

    def test_no_remaining_material(self):
        self.p[:, 12:] = [0, 0, 1]
        direct, guarded, compact = self.options()
        self.assertTrue(direct.sum() < self.prior.sum())
        self.assertIs(guarded, self.prior)
        self.assertIs(compact, self.prior)

    def test_widespread_change_keeps_full_warning(self):
        self.model.scatter = [0.0]
        self.p[:, 20:] = [0.6, 0.4, 0]
        direct, guarded, compact = self.options()
        self.assertIs(guarded, direct)
        self.assertIs(compact, self.prior)

    def test_preserve_partial_or_unrelated_warnings(self):
        self.prior[0, 0] = False
        with patch(
            "normal_parts.site_region_transfer.probabilities",
            side_effect=AssertionError,
        ):
            self.assertIs(self.model.options(None, self.prior)[0], self.prior)
