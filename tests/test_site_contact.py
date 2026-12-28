import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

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
        model = contact.Contact(SimpleNamespace(pitch=1, width=1), (), np.zeros(2), 0)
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
            _, extent, aligned, supported, learned = model.options(None, prior)
        project.assert_called_once()
        np.testing.assert_array_equal(extent, mark)
        self.assertFalse(aligned.any())
        self.assertFalse(supported.any())
        self.assertFalse(learned.any())
        self.assertFalse(prior.any())

    def test_complete_only_matching_opening_and_keep_original_outline(self):
        bridge = SimpleNamespace(orient=lambda a: a.T, depth=2, pitch=4, width=2)
        model = contact.Contact(bridge, (None,), np.zeros(1), 0)
        z = SimpleNamespace(
            crops=np.zeros((2, 5, 8, 3)),
            selected=1,
            centers=np.array([[8, 1], [8, 6]]),
            step=np.array([-1, 0]),
        )
        window = np.zeros((10, 12), bool)
        window[6, 9] = True
        extent = window.copy()
        extent[6, 7] = True
        for y in (1, 6):
            prior = np.zeros((12, 10), bool)
            prior[4:7, y] = True
            original = prior.copy()
            with (
                patch.object(contact, "supports", return_value=[z]),
                patch.object(contact, "score", return_value=-1),
                patch.object(contact, "masks", return_value=(window, extent)),
            ):
                *controls, supported, learned = model.options(None, prior)
            for mask in [prior, learned, *controls]:
                np.testing.assert_array_equal(mask, original)
            np.testing.assert_array_equal(
                supported, original | window.T if y == 6 else original
            )

    def test_half_inside_is_insufficient(self):
        z = SimpleNamespace(
            crops=np.zeros((2, 5, 8, 3)),
            selected=0,
            centers=np.zeros((2, 2)),
            step=np.array([1, 0]),
        )
        self.assertFalse(
            contact.at_opening(z, 2, np.array([[1, 0], [6, 0], [3, 2], [-1, 0]]))
        )

    def test_learned_choice_is_independent_of_area_and_majority_rules(self):
        bridge = SimpleNamespace(orient=lambda a: a, depth=1, pitch=1, width=1)
        model = contact.Contact(bridge, (None,), np.zeros(1), 0, torch.nn.Identity())
        z = SimpleNamespace(step=np.array([1, 0]))
        prior = np.eye(8, dtype=bool)
        window = np.fliplr(prior)
        with (
            patch.object(contact, "supports", return_value=[z]),
            patch.object(contact, "score", return_value=-1),
            patch.object(contact, "masks", return_value=(window, window)),
            patch.object(contact, "needs_completion", return_value=True),
        ):
            *_, fixed, learned = model.options(None, prior)
        np.testing.assert_array_equal(fixed, prior)
        np.testing.assert_array_equal(learned, prior | window)

    def test_train_from_healthy_spans_and_reject_completed_examples(self):
        xy = np.column_stack([np.arange(100), np.zeros(100)])
        window = xy[:12] - [22, 0]
        self.assertIsNone(contact.train_gate([(xy[:2], 10)], 42, window))
        state = torch.get_rng_state()
        gate = contact.train_gate([(xy, 10)] * 50, 42, window)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        z = SimpleNamespace(
            step=np.array([0, 1]), centers=np.array([[0, 0], [10, 0]]), selected=0
        )
        tip = xy[:10, ::-1]
        self.assertTrue(contact.needs_completion(gate, z, tip))
        for points in (
            tip + [10, 0],
            xy[:, ::-1],
            tip + [0, 50],
            np.vstack([tip, window[:, ::-1]]),
        ):
            self.assertFalse(contact.needs_completion(gate, z, points))
