import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_mobile_material as mobile


class MobileMaterialTests(unittest.TestCase):
    def test_learn_rectangular_patterns_without_a_radius_or_count(self):
        images = np.zeros((12, 96, 164, 3), "B")
        for i, im in enumerate(images):
            for x, y in [(15 + i, 23), (74, 30 + i), (133 - i, 70)]:
                cv.rectangle(im, (x - 10, y - 7), (x + 10, y + 7), (255, 255, 255), 3)
        table = np.zeros(512, "f")
        table[-1] = 1.0
        pattern = mobile.template(images, table)
        self.assertIsNotNone(pattern)
        rows = np.stack([mobile.scan(im, pattern) for im in images])
        self.assertEqual(mobile.count(rows), 3)
        self.assertEqual(mobile.crops(images, rows, pattern).shape, (12, 10, 24, 24))

    def test_blank_collection_declines(self):
        images = np.zeros((12, 64, 96, 3), "B")
        self.assertIsNone(mobile.template(images, np.ones(512, "f")))

    def test_stable_count_separation(self):
        scores = np.array([0.92, 0.88, 0.86, 0.81, 0.24, 0.21, 0.19])
        rows = np.zeros((32, len(scores), 3))
        rows[:, :, 0] = scores + np.linspace(-0.02, 0.02, 32)[:, None]
        self.assertEqual(mobile.count(rows), 4)

    def test_reranking_keeps_centers_and_seed(self):
        x = np.random.default_rng(42).random((8, 5, 24, 24), dtype="f")
        rows = np.zeros((8, 5, 3))
        rows[:, :, 1] = np.arange(5)
        state = torch.get_rng_state()
        results = [
            mobile.rescore(mobile.fit(x, 2, 7, steps=4), x, rows) for _ in range(2)
        ]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(*results)
        np.testing.assert_array_equal(
            np.sort(results[0][:, :, 1], axis=1), rows[:, :, 1]
        )
        self.assertTrue(np.all(np.diff(results[0][:, :, 0], axis=1) <= 0))
        self.assertFalse(rows[:, :, 0].any())

    def test_mobile_envelope_contains_all_occupied_locations(self):
        support = np.zeros((20, 30), bool)
        support[4, 10] = True
        support[11, 21] = True
        box = mobile.envelope(support)
        self.assertTrue(box[4:12, 10:22].all())
        self.assertEqual(box.sum(), 8 * 12)

    def test_no_span_model_retains_compact_output(self):
        from unittest.mock import Mock

        compact = Mock()
        mask = np.eye(10, dtype=bool)
        compact.options.return_value = {"matched": mask}
        self.assertIs(mobile.MobileInventory(compact, None).predict(None), mask)

    def test_vote_aligns_non_square_masks_and_retains_partial_edges(self):
        image = np.zeros((5, 9), dtype="B")
        image[1, 3:6] = [1, 2, 3]
        predictions = iter((1, 2, 3))

        def detect(view):
            self.assertTrue(view.flags.c_contiguous)
            return view == next(predictions)

        options = mobile.turn_masks(image, np.zeros_like(image, bool), detect)
        np.testing.assert_array_equal(options["turns"], image > 0)
        self.assertFalse(options["pixel_vote"].any())

    def test_two_views_are_insufficient_for_majority(self):
        image = np.eye(4, 9, dtype=bool)
        masks = iter(
            [np.rot90(image), np.zeros_like(image), np.rot90(image, 3) & False]
        )
        options = mobile.turn_masks(image, image, lambda _: next(masks))
        self.assertFalse(options["turns"].any())
        np.testing.assert_array_equal(options["union"], image)

    def test_whole_inventory_takes_priority_over_length(self):
        from unittest.mock import Mock

        compact, span = Mock(), Mock()
        region = compact.boundary = np.eye(6, dtype=bool)
        compact.options.return_value = {"matched": region}
        extra = region | np.fliplr(region)
        span.options.return_value = [extra] * 4
        model = mobile.MobileInventory(compact, span)
        self.assertTrue(model.predict(None, turns=True).all())


class SharedInventoryTests(unittest.TestCase):
    def test_mobile_reuses_layout_material_and_can_abstain(self):
        from unittest.mock import patch

        from normal_parts import site_inventory as inventory

        with (
            patch.object(inventory, "weights") as weights,
            patch.object(
                inventory.VisibleInventory, "learn_from_mass", return_value=None
            ) as fixed,
            patch.object(
                inventory.MobileInventory, "learn", return_value=(None, {})
            ) as loose,
            patch.object(
                inventory.MaterialCodes, "learn", return_value=None
            ) as materials,
        ):
            self.assertIsNone(inventory.Inventory.learn("train", "val", 42))
            materials.assert_called_once_with("train", "val", 42)
            weights.assert_called_once_with("train", 42)
            for fit in (fixed, loose):
                fit.assert_called_once_with(
                    "train", "val", 42, table=weights.return_value
                )

    def test_validated_layout_short_circuits_mobile_fit(self):
        from unittest.mock import patch

        from normal_parts import site_inventory as inventory

        with (
            patch.object(inventory, "weights"),
            patch.object(inventory.VisibleInventory, "learn_from_mass") as fixed,
            patch.object(inventory.MobileInventory, "learn") as loose,
            patch.object(
                inventory.MaterialCodes, "learn", return_value=None
            ) as materials,
        ):
            model = inventory.Inventory.learn("train", "val", 7)
            self.assertIs(model.predict("im"), fixed.return_value.predict.return_value)
            loose.assert_not_called()
            materials.assert_not_called()

    def test_shared_presence_requested_once_on_mobile_path(self):
        from unittest.mock import Mock, patch

        from normal_parts import site_inventory as inventory

        mobile = Mock(spec=inventory.MobileInventory)
        with (
            patch.object(inventory, "weights"),
            patch.object(
                inventory.VisibleInventory, "learn_from_mass", return_value=None
            ),
            patch.object(inventory.MobileInventory, "learn", return_value=(mobile, {})),
            patch.object(inventory.MaterialCodes, "learn") as materials,
        ):
            model = inventory.Inventory.learn(
                "train", "val", 42, presence=True, patterns=True
            )
            self.assertIs(model.model, mobile)
            mobile.fit_checks.assert_called_once_with("train", "val", 42, presence=True)
            materials.assert_not_called()
