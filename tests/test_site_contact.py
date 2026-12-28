import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_contact as contact


class ContactTests(unittest.TestCase):
    def test_region_follows_consistent_contrast_inside_support(self):
        bridge = SimpleNamespace(depth=12)
        crops = np.zeros((3, 10, 16, 3), dtype="B")
        crops[1, 3:6, 6:10] = 45
        crops[1, :, 12:] = 255
        crops[1, 0, 0] = 45
        z = SimpleNamespace(crops=crops, selected=1)
        expected = np.zeros((10, 12), bool)
        expected[3:6, 6:10] = True
        np.testing.assert_array_equal(contact.region([[z]], bridge), expected)
        crops[:] = 0
        self.assertIsNone(contact.region([[z]], bridge))

    def test_signed_contrasts_cancel(self):
        crops = np.zeros((2, 3, 4, 3), dtype="B")
        crops[0] = 255
        row = [SimpleNamespace(crops=crops, selected=i) for i in range(2)]
        self.assertIsNone(contact.region([row], SimpleNamespace(depth=4)))

    def test_preserve_existing_warning(self):
        prior = np.eye(4, dtype=bool)
        model = contact.Contact(None, (), np.zeros(2), 0)
        for mask in model.options(None, prior):
            np.testing.assert_array_equal(mask, prior)

    def test_reject_tilted_projection_and_accept_calibration_boundary(self):
        bridge = SimpleNamespace(orient=lambda a: a)
        model = contact.Contact(bridge, (None,), np.array([-1, -1]), 0.1)
        prior = np.zeros((4, 4), bool)
        mark = np.eye(4, dtype=bool)
        row = [SimpleNamespace(step=(1, 0.2)), SimpleNamespace(step=(-1, 0))]
        with (
            patch.object(contact, "supports", return_value=row),
            patch.object(contact, "score", side_effect=[-2, -1]),
            patch.object(contact, "masks", return_value=(mark, mark)) as project,
        ):
            _, extent, aligned = model.options(None, prior)
        project.assert_called_once()
        np.testing.assert_array_equal(extent, mark)
        self.assertFalse(aligned.any())
        self.assertFalse(prior.any())
