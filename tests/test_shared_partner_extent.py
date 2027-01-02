import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_partner_extent import Inspector, Review, fit, spans


class TestExtent(unittest.TestCase):
    def test_learn_color_conditioned_sizes(self):
        state = torch.get_rng_state()
        colors = np.eye(3) * 255
        net = fit(colors, [1.0, 2.0, 3.0], 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_allclose(
            net(torch.eye(3)).detach().flatten(), [1, 2, 3], atol=0.02
        )

    def test_either_edge_can_move(self):
        self.assertEqual(list(spans(60, 80, 0, 9, 4, "either")), [(-30, -50), (30, 50)])
        self.assertEqual(
            list(spans(60, 80, 0, 9, 4, "centered")), [(-30, -40), (30, 40)]
        )

    def test_preserve_occupied_end(self):
        self.assertEqual(list(spans(60, 30, 20, 9, 4, "attached")), [(4, -30)])
        self.assertEqual(list(spans(60, 30, -20, 9, 4, "attached")), [(-4, 30)])

    def test_keep_both_sides_of_opening(self):
        self.assertEqual(list(spans(60, 20, 0, 9, 4, "attached")), [(-9, -30), (9, 30)])

    def test_no_new_alarm(self):
        mask = np.zeros((20, 30), bool)
        self.assertIs(Review.options(None, None, mask)["attached"], mask)
        self.assertIs(
            Inspector(SimpleNamespace(predict=lambda x: mask), None).predict(None), mask
        )

    def test_skip_unrelated_warning(self):
        mask = np.eye(20, dtype=bool)
        view = SimpleNamespace(
            boxes=np.ones((2, 5)), material=np.ones((3, 20), bool), bounds=(0, 20)
        )
        model = SimpleNamespace(turn=0, thick=3)
        review = SimpleNamespace(
            contact=SimpleNamespace(attachment=model, height=1, span=20)
        )
        with patch("normal_parts.shared_partner_extent.observe", return_value=view):
            view.material = np.zeros_like(mask)
            view.material[:3] = True
            self.assertIs(Review.options(review, mask, mask)["attached"], mask)

    def test_link_only_warning_keeps_original_outline(self):
        mask = np.zeros((20, 30), bool)
        mask[:3, 5:25] = True
        view = SimpleNamespace(
            boxes=np.ones((2, 5)),
            material=mask[:, 5:25],
            bounds=(5, 25),
            color=np.zeros(3),
        )
        model = SimpleNamespace(turn=0, thick=3, width=5)
        review = SimpleNamespace(
            contact=SimpleNamespace(attachment=model, height=1, span=20),
            predict=lambda _: (10, 10),
            limits=(1, 1),
            clearance=1,
        )
        with (
            patch("normal_parts.shared_partner_extent.observe", return_value=view),
            patch("normal_parts.shared_partner_extent.outline", return_value=~mask),
        ):
            outputs = Review.options(review, mask, mask)
            self.assertIs(outputs["attached"], mask)
            np.testing.assert_array_equal(outputs["unguarded"], ~mask)
