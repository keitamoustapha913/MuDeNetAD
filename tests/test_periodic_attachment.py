import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.periodic_attachment import (
    PeriodicAttachment,
    canonical,
    normalize,
    project,
    scores,
    train,
    views,
)
from normal_parts.periodic_direction_check import evaluate
from normal_parts.shared_inventory import SharedInventory


class TestPeriodicAttachment(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((200, 200, 3), "uint8")
        self.p = np.array([60.0, 100.0])
        self.q = np.array([150.0, 100.0])
        self.mask = np.zeros((200, 200), bool)
        self.mask[90:111, 60:151] = True
        self.template = np.zeros((81, 161), "uint8")
        self.template[32:49, 45:146] = 1
        self.template[24:57, 18:46] = 1
        self.model = PeriodicAttachment(
            (0, 0, 200, 200), 180, 25, 20, Mock(), self.template, 1.0
        )

    def test_endpoints_face_inward(self):
        gray = np.tile(np.arange(200, dtype="uint8"), (200, 1))
        pair = views(gray, self.p, self.q, 20)
        self.assertEqual(pair.shape, (2, 41, 45))
        np.testing.assert_array_equal(pair[:, 20, 22:24], [[60, 62], [150, 148]])
        ref = canonical(gray, self.p, self.q, 20)
        np.testing.assert_array_equal(
            ref[40, [35, 45, 95, 145, 155]], [50, 60, 105, 150, 160]
        )

    def test_template_follows_rotation_and_preserves_terminal_size(self):
        for end in [125, 150]:
            p = np.array([100.0, 60.0])
            q = np.array([100.0, end])
            out = project((200, 200), p, q, self.template, 20)
            self.assertTrue(out[40, 115])
            self.assertFalse(out[85, 115])
            self.assertTrue(out[end, 100])
            self.assertFalse(out[end + 8, 100])
            self.assertFalse(out[25, 100])

    def test_local_normalization_removes_constant_offsets(self):
        x = torch.arange(80 * 80).reshape(1, 1, 80, 80).float() / 800
        torch.testing.assert_close(
            normalize(x), normalize(x + 1), atol=0.0002, rtol=0.0002
        )
        self.assertFalse(normalize(torch.zeros_like(x)).any())

    def test_pair_scoring_is_deterministic_and_exchangeable(self):
        pair = views(np.uint8(self.mask) * 200, self.p, self.q, 20)[None]
        net = train(pair, 42, steps=2)
        twin = train(pair, 42, steps=2)
        a = scores(net, pair)
        np.testing.assert_allclose(a, scores(twin, pair))
        np.testing.assert_allclose(a, scores(net, pair[:, ::-1].copy())[:, ::-1])

    @patch("normal_parts.periodic_attachment.response")
    def test_requires_abnormal_repetition_and_texture_overlap(self, measure):
        net = Mock()
        measure.return_value = 25, self.mask
        self.assertIsNone(self.model.predict(self.image, net))
        net.raw.assert_not_called()
        measure.return_value = 26, self.mask
        net.raw.return_value = np.float32(~self.mask)
        self.assertIsNone(self.model.predict(self.image, net))
        net.raw.return_value = np.float32(self.mask)
        with patch("normal_parts.periodic_attachment.scores") as rank:
            rank.return_value = np.array([[1.0, 0.0]])
            first = self.model.predict(self.image, net)
            rank.return_value = np.array([[0.0, 1.0]])
            second = self.model.predict(self.image, net)
            self.assertNotEqual(first[100, 40], second[100, 40])
            rank.return_value = np.zeros((1, 2))
            np.testing.assert_array_equal(
                self.model.predict(self.image, net), self.mask
            )

    @patch("normal_parts.periodic_attachment.examples")
    @patch("normal_parts.periodic_attachment.train")
    @patch("normal_parts.periodic_attachment.scores")
    @patch("normal_parts.periodic_attachment.response")
    def test_validation_must_confirm_orientation(self, measure, rank, fit, examples):
        pair = views(np.uint8(self.mask), self.p, self.q, 20)
        examples.return_value = [(pair, self.template)] * 32
        args = (
            [self.image],
            [self.image],
            Mock(radius=20),
            Mock(),
            Mock(size=(1.0, 1.0)),
            self.model.box,
            42,
        )
        rank.return_value = np.zeros((32, 2))
        self.assertIsNone(PeriodicAttachment.learn(*args))
        measure.assert_not_called()
        rank.return_value = np.tile([1.0, 0.0], (32, 1))
        measure.side_effect = [(10, None), (13, None)]
        result = PeriodicAttachment.learn(*args)
        self.assertEqual(result.limit, 13)
        self.assertEqual(result.agreement, 1)
        np.testing.assert_array_equal(result.template, self.template)

    @patch("normal_parts.periodic_direction_check.scores")
    def test_contrast_control_preserves_original_pairs_at_full_opacity(self, rank):
        data = np.zeros((4, 2, 41, 45), "uint8")
        data[:, 0] = 200
        rank.return_value = np.tile([1.0, 0.0], (4, 1))
        counts = evaluate(None, data, 42)
        self.assertEqual(counts["1.0"], 4)
        np.testing.assert_array_equal(rank.call_args_list[0].args[1], data)
        self.assertFalse(np.array_equal(rank.call_args_list[-1].args[1], data))
        self.assertEqual(len(counts), 6)

    def test_inversion_uses_one_sign_per_pair_and_keeps_background_weight(self):
        pair = np.stack([np.full((41, 45), value, np.uint8) for value in (255, 255)])
        with patch(
            "normal_parts.periodic_attachment.normalize", side_effect=lambda x: x
        ) as norm:
            train(pair[None], 42, steps=1, invert=True)
        batch = norm.call_args.args[0][:, 0].reshape(-1, 2, 41, 45)
        torch.testing.assert_close(batch[:, 0], batch[:, 1])
        self.assertLess(float(batch.min()), 0)
        self.assertLessEqual(float(batch.max()), 1)
        self.assertGreaterEqual(float(batch.min()), -1)

    def test_preserves_prior_decisions(self):
        shared = SharedInventory.__new__(SharedInventory)
        shared.variant = shared.pair = None
        shared.mobile = Mock()
        shared.surface = Mock()
        shared.surface.predict.return_value = None
        shared.periodic = Mock()
        shared.periodic.predict.return_value = self.mask
        shared.mobile.predict.return_value = self.mask, "extra"
        self.assertEqual(shared.predict(self.image)[1], ["extra"])
        shared.periodic.predict.assert_not_called()
        shared.mobile.predict.return_value = self.mask, "none"
        self.assertEqual(shared.predict(self.image)[1], ["periodic_attachment"])
