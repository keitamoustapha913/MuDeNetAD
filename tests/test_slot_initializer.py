from __future__ import annotations

import unittest

import torch

from slot_attention_v3.slot_attention_v3_modules import SimpleSlotInitializer


class SoftSlotInitializerTests(unittest.TestCase):
    def test_soft_initializer_attends_to_every_patch_and_backpropagates(self) -> None:
        torch.manual_seed(7)
        initializer = SimpleSlotInitializer(
            dim=4,
            num_object_slots=2,
            num_background_slots=1,
            num_register_slots=1,
            temperature=0.1,
        )
        tokens = torch.randn(2, 5, 4, requires_grad=True)

        slots, slot_types, attention = initializer(tokens)

        self.assertEqual(tuple(slots.shape), (2, 4, 4))
        self.assertEqual(tuple(slot_types.shape), (4,))
        self.assertEqual(tuple(attention.shape), (2, 2, 5))
        self.assertTrue(bool((attention > 0.0).all()))
        torch.testing.assert_close(
            attention.sum(dim=-1),
            torch.ones(2, 2),
        )
        self.assertFalse(hasattr(initializer, "patch_scorer"))

        slots[:, :2].square().mean().backward()
        self.assertIsNotNone(tokens.grad)
        self.assertGreater(tokens.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(initializer.object_priors.grad)
        self.assertGreater(initializer.object_priors.grad.abs().sum().item(), 0.0)

    def test_temperature_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "temperature must be positive"):
            SimpleSlotInitializer(temperature=0.0)


if __name__ == "__main__":
    unittest.main()
