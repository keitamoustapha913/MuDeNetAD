import unittest
from unittest.mock import patch

import numpy as np
import torch

from partner_outline import Partner, descriptor, trace, train_pairs


class PartnerTest(unittest.TestCase):
    def test_outward_trace_is_symmetric_and_requires_attachment(self):
        image = np.zeros((60, 120, 3), "B")
        image[20:25, 30:95, 2] = 220
        self.assertEqual(trace(image, (10, 0, 20, 40), 0, 50, 100), (22, 94, 22))
        self.assertEqual(
            trace(image[:, ::-1], (90, 0, 20, 40), 1, 50, 100), (22, 25, 22)
        )
        image[:, 30:47] = 0
        self.assertIsNone(trace(image, (10, 0, 20, 40), 0, 35, 100))

    def test_mirrored_local_offsets(self):
        a = descriptor(((20, 30), (30, 40), 0), (25, 10, 10, 40), 24, 0)
        b = descriptor(((79, 30), (40, 30), -90), (65, 10, 10, 40), 24, 1)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, [30, 40, -5, 6])

    def test_partner_center_moves_towards_surviving_body(self):
        model = Partner(0, 100, 100, 35, np.empty(0), lambda x: x)
        image = np.zeros((60, 120, 3), "B")
        image[20:25, 35:95, 2] = 220
        with (
            patch("partner_outline.ends", return_value=[(25, 10, 10, 40)]),
            patch("partner_outline.rectangles", return_value=[((20, 30), (30, 40), 0)]),
        ):
            y, x = np.nonzero(model.options(image)["learned"])
            self.assertEqual((x.mean(), y.mean()), (89, 30))
            model.axis = 1
            np.testing.assert_array_equal(
                model.options(image.swapaxes(0, 1))["learned"].T.nonzero()[1], x
            )

    def test_fitting_transfers_attachment_without_changing_random_state(self):
        offsets = np.arange(-12, 13)
        features = np.column_stack([np.ones((len(offsets), 3)), offsets])
        state = torch.get_rng_state()
        predict = train_pairs(np.stack([features, features], 1), 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_allclose(predict(features)[:, 3], offsets, atol=1)
