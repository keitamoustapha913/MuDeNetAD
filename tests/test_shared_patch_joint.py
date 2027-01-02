import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_patch_joint as joint


class JointTests(unittest.TestCase):
    def setUp(self):
        self.color = np.zeros((5, 7), bool)
        self.material = self.color.copy()
        self.inventory = self.color.copy()
        self.color[0, 0] = True
        self.material[0, 1] = True
        self.inventory[2, 2] = True
        self.entry = self.inventory.shape, np.packbits(self.inventory)

    def test_round_trip_handles_trailing_bits_and_rejects_wrong_grids(self):
        np.testing.assert_array_equal(joint.unpack(self.entry, (5, 7)), self.inventory)
        with self.assertRaises(ValueError):
            joint.unpack(self.entry, (7, 5))
        with self.assertRaises(ValueError):
            joint.unpack(((5, 7), self.entry[1][:-1]), (5, 7))

    def test_inactive_collection_always_keeps_both_surface_predictions(self):
        masks = joint.decisions(self.color, self.material, None)
        self.assertNotIn("inventory", masks)
        for mask in masks.values():
            np.testing.assert_array_equal(mask, self.color | self.material)

    def test_disagreement_is_resolved_without_ground_truth(self):
        masks = joint.decisions(self.color, self.material, self.entry)
        np.testing.assert_array_equal(
            masks["union"], self.color | self.material | self.inventory
        )
        np.testing.assert_array_equal(masks["count_first"], self.inventory)
        np.testing.assert_array_equal(
            masks["surface_first"], self.color | self.material
        )
        np.testing.assert_array_equal(masks["color_first"], self.color)
        self.assertEqual(self.color.sum(), 1)

    def test_empty_masks_fall_back_to_remaining_sources(self):
        blank = np.zeros_like(self.color)
        for color, material, entry, expected in [
            (blank, blank, self.entry, self.inventory),
            (blank, self.material, (blank.shape, np.packbits(blank)), self.material),
        ]:
            masks = joint.decisions(color, material, entry)
            for key in ("union", "count_first", "surface_first", "color_first"):
                np.testing.assert_array_equal(masks[key], expected)

    def test_center_inference_does_not_read_annotations(self):
        path = Path("unlabelled.png")
        row = (11, 4, [None, None], [None, None], None)
        with (
            patch.object(Path, "glob", return_value=[path]),
            patch.object(joint.center.q, "inspect", side_effect=AssertionError),
            patch.object(joint.center.q, "read", return_value=self.color),
            patch.object(joint.center.q, "candidates", return_value=[None, None]),
            patch.object(joint.center.occ, "gray", return_value=None),
            patch.object(joint.center, "collect", return_value=None),
        ):
            data = joint.center.load(Path("."), row, annotated=False)
        self.assertEqual(data[3], [(5, 7)])

    def test_no_shortages_need_no_second_count(self):
        scores = torch.ones(2, 3)
        state = (None, None, scores, None, scores, None, None)
        with patch.object(joint.recount.rec, "fit", side_effect=AssertionError):
            actual = list(
                joint.recount.recheck(state, [1, 2], None, None, None, 2, 11, 42, True)
            )
        self.assertEqual(actual, [("alone", 0, [1, 2]), ("agreement", 0, [1, 2])])

    def test_missing_second_family_disables_inventory(self):
        with patch.object(joint.family, "prepare", return_value=(None, None, 0, 0)):
            self.assertIsNone(joint.inventory(None, None, None, None, None, 42))

    def test_five_distinct_collections_required(self):
        with self.assertRaises(ValueError):
            next(joint.run([Path(".")] * 5))
