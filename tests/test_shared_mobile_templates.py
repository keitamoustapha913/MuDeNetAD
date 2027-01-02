import unittest

import numpy as np
import torch

from normal_parts.shared_mobile_templates import (
    Search,
    Space,
    discover,
    prepare,
    spacing,
    split,
    train,
)


class MobileTemplateTests(unittest.TestCase):
    def setUp(self):
        self.search = Search(np.eye(5, dtype="B"), 2)
        self.area = np.ones((32, 32), bool)
        self.points = np.array([[5, 5, 1], [15, 15, 1], [23, 23, 1]])
        self.types = np.array([True, False, True])

    def test_rigid_printing_does_not_count_as_mobile(self):
        base = self.points[:, :2]
        frames = np.stack([base, base[::-1] + 30, base + 55]).astype(float)
        self.assertFalse(spacing(frames, 3))
        frames[1, 0] += 20
        self.assertTrue(spacing(frames, 3))

    def test_no_proposals(self):
        self.assertIsNone(discover([np.zeros((25, 25), "B")] * 40))
        self.assertIsNone(discover([]))

    def test_blank_photo_supplies_no_valid_matches(self):
        p, x = self.search.observe([np.zeros((32, 32), "B")])
        self.assertTrue((p[:, :, 2] < 0).all())
        self.assertEqual(tuple(x.shape), (1, 4, 81))

    def test_rotation_average(self):
        x = np.random.default_rng(42).integers(256, size=(4, 3, 27, 27), dtype="B")
        torch.testing.assert_close(prepare(x), prepare(np.rot90(x, axes=(-2, -1))))

    def test_collapsed_and_unstable_splits_rejected(self):
        raw = torch.zeros(10, 3, 2)
        self.assertIsNone(split(raw, 2))
        raw[:, 1, 1] = 1
        self.assertEqual(split(raw, 2), 1)
        raw[:2, 0, 1] = 1
        self.assertIsNone(split(raw, 2))

    def test_substitution_needs_type_evidence(self):
        active = np.array([True, False, True])
        self.assertFalse(
            self.search.outline(self.area, self.points, active, self.types, None).any()
        )
        self.assertTrue(
            self.search.outline(self.area, self.points, active, self.types, 1).all()
        )

    def test_extra_highlights_only_overrepresented_type(self):
        mask = self.search.outline(
            self.area, self.points, np.ones(3, bool), self.types, 1
        )
        self.assertTrue(mask[5, 5] and mask[23, 23])
        self.assertFalse(mask[15, 15])

    def test_missing_part_uses_available_region(self):
        space = Space(np.zeros((32, 32), "f"), self.area, 10, 3)
        visible = self.points[:1]
        free = space.available(np.zeros((32, 32), "B"), visible)
        mask = self.search.outline(
            free, self.points, np.array([True, False, False]), self.types, 1
        )
        self.assertTrue(mask[14, 14])
        self.assertFalse(mask[5, 5])

    def test_shuffling_preserves_inputs_and_rng(self):
        x = torch.randn(10, 4, 81, generator=torch.Generator().manual_seed(7))
        original = x.clone()
        before = torch.get_rng_state()
        a = train(x, 2, 7, steps=2, shuffle=True)
        b = train(x, 2, 7, steps=2, shuffle=True)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(original, x))
        self.assertTrue(torch.equal(a(x), b(x)))
