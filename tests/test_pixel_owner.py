import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from localization_metrics import BIN
from normal_parts.pixel_owner import PixelOwner
from normal_parts.set_completion import SetCompletion
from normal_parts.vacancy import Vacancy


class PixelOwnerTests(unittest.TestCase):
    def setUp(self):
        centers = np.float32([[12, 20], [40, 20], [68, 20]])
        self.ordered = np.float32(
            centers + np.random.default_rng(42).normal(size=(20, 3, 2))
        )
        self.net = SetCompletion(self.ordered)
        self.centers = centers

    def test_deterministic_learning_and_rng_isolation(self):
        initial = torch.get_rng_state()
        a = PixelOwner.learn(self.net, self.ordered, 42, steps=5)
        b = PixelOwner.learn(self.net, self.ordered, 42, steps=5)
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))

    def test_slot_permutation_and_common_translation(self):
        model = PixelOwner(self.net.centers)
        perm = torch.tensor([1, 2, 0])
        delta = torch.tensor([4.0, -7.0])
        shifted = PixelOwner(self.net.centers[perm] + delta)
        shifted.scorer.load_state_dict(model.scorer.state_dict())
        locations = torch.tensor(self.ordered)
        queries = locations[:, 1]
        torch.testing.assert_close(
            shifted(queries + delta, locations[:, perm] + delta),
            model(queries, locations)[:, perm],
        )

    def test_wrong_count_and_invalid_spacing(self):
        with self.assertRaises(ValueError):
            PixelOwner(torch.zeros((2, 2)))
        with self.assertRaises(ValueError):
            PixelOwner(self.net.centers).mask((41, 81), self.centers[0], self.centers)

    def test_mask_is_invariant_to_visible_order(self):
        model = PixelOwner.learn(self.net, self.ordered, 42, steps=60)
        mask = model.mask((41, 81), self.centers[1], self.centers[[0, 2]])
        self.assertEqual(mask.shape, (41, 81))
        self.assertTrue(mask[20, 40])
        self.assertFalse(mask[20, 12])
        self.assertFalse(mask[20, 68])
        np.testing.assert_array_equal(
            mask, model.mask((41, 81), self.centers[1], self.centers[[2, 0]])
        )

    def test_network_replaces_distance_rule_without_creating_an_alert(self):
        owner = Mock()
        mask = np.zeros((20, 30), bool)
        mask[6:10, 5:14] = True
        owner.mask.return_value = mask
        model = Vacancy(Mock(), Mock(), [], None, None, 0.5, owner=owner)
        model.predict = Mock(return_value=(np.float32([10, 8]), mask))
        model.project = Mock(return_value=mask)
        image = np.zeros((20, 30, 3), "uint8")
        row = np.zeros((3, 3))
        with patch("normal_parts.vacancy.ownership", side_effect=AssertionError):
            score = np.ones_like(mask, dtype="f")
            score[8] = 0
            refined = model.refine(image, row, score)
            np.testing.assert_array_equal(
                np.rint(refined * 255) >= BIN, mask & (score > 0)
            )
            self.assertIsNone(model.refine(image, row, score * 0))

    def test_background_can_reject_every_role(self):
        shape = (41, 81)
        with self.assertRaisesRegex(ValueError, "positive landmark radius"):
            PixelOwner.learn(
                self.net, self.ordered, 42, background_shape=shape, radius=0
            )
        model = PixelOwner.learn(
            self.net, self.ordered, 42, steps=5, background_shape=shape, radius=6
        )
        args = (shape, self.centers[1], self.centers[[0, 2]])
        logits = torch.tensor([[-2.0, -1.0, -3.0]]).expand(11 * 21, -1)
        with patch.object(model, "forward", return_value=logits):
            self.assertFalse(model.mask(*args).any())
            model.background = False
            self.assertTrue(model.mask(*args).all())
