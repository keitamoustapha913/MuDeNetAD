from __future__ import annotations

import unittest

import torch

from slot_attention_v3.slot_attention_v3_modules import MinimalSlotRouter


class MinimalSlotRouterTests(unittest.TestCase):
    def test_router_preserves_naturally_unequal_object_slot_mass(self) -> None:
        router = MinimalSlotRouter(dim=2, register_budget=0.0)
        with torch.no_grad():
            router.to_q.weight.copy_(torch.eye(2))
            router.to_k.weight.copy_(torch.eye(2))
            router.to_v.weight.copy_(torch.eye(2))

        slots = torch.tensor([[[8.0, 0.0], [-8.0, 0.0], [0.0, 0.0]]])
        patches = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        poses = torch.tensor(
            [[[0.0, 0.0, 10.0, 10.0, 0.0]] * 3]
        )
        slot_types = torch.tensor([0, 0, 1])

        output = router(
            slots=slots,
            patches=patches,
            poses=poses,
            objectness=torch.ones(1, 2),
            slot_types=slot_types,
            hw=(1, 2),
            use_register=False,
        )

        object_mass = output["primary_assignments"][:, :2].mean(dim=-1)
        self.assertGreater(object_mass[0, 0].item(), 100.0 * object_mass[0, 1].item())


if __name__ == "__main__":
    unittest.main()
