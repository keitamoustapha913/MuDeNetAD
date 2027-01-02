import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_link_memory import Inspector, Memory, Review


class LinkMemoryTest(unittest.TestCase):
    def test_leave_one_out_cannot_copy_own_height(self):
        net = Memory([[0, 1, 2], [5, 7, 9]], [3, 9])
        heights, err = net(net.colors, True)
        np.testing.assert_array_equal(heights.detach(), [9, 3])
        self.assertTrue((err > 0).all())

    def test_trained_memory_reconstructs_familiar_colors(self):
        x = np.array([[0, 1, 1], [1, 1, 1], [240, 1, 1], [241, 1, 1]])
        net = Memory.learn(x, [5, 5, 20, 20])
        heights, err = net(torch.tensor([[0, 1, 1], [241, 1, 1], [0, 200, 1]]))
        np.testing.assert_allclose(heights[:2], [5, 20], atol=0.2)
        self.assertGreater(err[-1], err[:2].max())

    def test_no_dependency_on_prior_mask(self):
        candidate = np.eye(10, dtype=bool)
        base = Mock()
        review = Mock()
        review.candidate.return_value = candidate
        inspector = Inspector(base, review)
        self.assertIs(inspector.predict(None), candidate)
        base.predict.assert_not_called()
        review.candidate.return_value = None
        self.assertIs(inspector.predict(None), base.predict.return_value)

    def test_reject_unfamiliar_link_and_disagreeing_supports(self):
        memory = Mock()
        memory.colors = torch.ones((2, 3))
        memory.return_value = (torch.tensor([20.0]), torch.tensor([10.0]))
        contact = SimpleNamespace(attachment=SimpleNamespace(turn=0), height=1)
        review = Review(
            SimpleNamespace(contact=contact, clearance=1, predict=lambda _: (20, 20)),
            memory,
            3,
            5,
            1,
        )
        view = SimpleNamespace(boxes=np.ones((2, 5)), color=np.ones(3))
        image = np.zeros((10, 20, 3))
        with (
            patch("normal_parts.shared_link_memory.observe", return_value=view),
            patch(
                "normal_parts.shared_link_memory.outline",
                return_value=image[:, :, 0] > 0,
            ),
        ):
            self.assertIsNone(review.candidate(image))
            self.assertIsNotNone(review.candidate(image, False))
            view.boxes[1, 3] = 5
            self.assertIsNone(review.candidate(image, False))
            view.boxes[:, 3] = [16.5, 17.5]
            self.assertIsNone(review.candidate(image, False))
            self.assertIsNotNone(review.candidate(image, False, "average"))
