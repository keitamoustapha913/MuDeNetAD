import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.context_views import (
    ContextViews,
    choose_views,
    collect,
    features,
    observe,
)


class ViewTests(unittest.TestCase):
    def test_patch_and_context_are_disjoint_at_image_edges(self):
        image = np.zeros((60, 90, 3), np.uint8)
        points = np.array([[0, 0], [88, 59]])
        original, before = observe(image, points, 10)
        image[:10, :10] = 192
        image[49:, 78:] = 128
        after, outside = observe(image, points, 10)
        np.testing.assert_array_equal(before, outside)
        self.assertFalse(np.array_equal(original, after))
        image[30:] = 255
        image[49:, 78:] = 128
        other, changed = observe(image, points, 10)
        np.testing.assert_array_equal(after, other)
        self.assertFalse(np.array_equal(outside, changed))

    def test_role_assignment_and_brightness(self):
        image = np.zeros((40, 60, 3), np.uint8)
        image[:, 10:20] = 100
        points = np.array([[10, 10], [45, 10]])
        patches, _ = collect([image, image + 30], [points, points[::-1]], points, 8)
        x = features(patches)
        np.testing.assert_allclose(x[0], x[1])
        self.assertTrue(x[0, 0].any())
        self.assertFalse(x[0, 1].any())

    def test_only_predictive_role_survives_and_seed_is_local(self):
        labels = np.arange(48) % 2
        patches = np.zeros((48, 2, 24, 24, 3), np.uint8)
        patches[labels == 1, 0, :12] = 200
        context = np.eye(2)[labels]
        centers = np.array([[20, 20], [60, 60]])
        before = torch.random.get_rng_state()
        with patch(
            "normal_parts.context_views.feature_modes", return_value=labels[:32]
        ):
            model = ContextViews.learn(
                centers, 8, patches[:32], context[:32], patches[32:], context[32:], 42
            )
            unseen = ContextViews.learn(
                centers,
                8,
                patches[:32],
                context[:32],
                patches[32::2],
                context[32::2],
                42,
            )
        self.assertEqual(list(model.networks), [0])
        self.assertFalse(unseen.networks)
        np.testing.assert_array_equal(model.predict(patches)[0], labels)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_choice_from_links_without_product_id(self):
        class Model:
            count = 2

            def locate(self, im):
                return np.array([[20, 20], [60, 60]]), np.ones(2)

        inventory = SimpleNamespace(model=Model(), radius=10)
        with patch.object(ContextViews, "fit") as fit:
            for n, expected in enumerate(
                ["variable_regions", "landmark_motion", "joint"]
            ):
                fit.return_value = ContextViews(
                    np.ones((2, 2)), 10, np.ones((3, 64)), dict.fromkeys(range(n)), []
                )
                self.assertEqual(
                    choose_views(inventory, [None], [None], 42)["route"], expected
                )


class CropTests(unittest.TestCase):
    def test_crop_recomputes_local_brightness(self):
        from normal_parts.view_scale import crop

        x = np.ones((2, 24, 24), dtype=np.float32)
        x[0, 0] = 100
        x[1] += 32
        self.assertFalse(crop(x, 8).any())
        self.assertTrue(crop(x, 24).any())
        self.assertEqual(crop(x, 24, -1, 1).shape, (2, 576))

    def test_shift_check_prefers_stable_view_and_breaks_ties_by_size(self):
        from normal_parts.view_scale import StableView

        class Net:
            def __init__(self, width):
                self.width = width
                self.count = 0

            def classify(self, x):
                self.count += 1
                return np.full(len(x), self.width == 36 and self.count > 1)

        x = np.zeros((4, 576))
        y = np.zeros(4)
        with patch(
            "normal_parts.view_scale.ViewNet.fit",
            side_effect=lambda x, y, seed: Net(x.shape[1]),
        ):
            selected = StableView.fit(x, y, x, y, 42)
            self.assertEqual(selected.size, 8)
            self.assertEqual(selected.scores[0]["errors"], [0, 4, 4, 4, 4])
            self.assertIsNone(StableView.fit(x, y, x, y + 1, 42))


class ArchiveTests(unittest.TestCase):
    def test_links_and_real_disagreements(self):
        import json
        from pathlib import Path

        data = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "normal_parts_context_views_results.json"
            ).read_text()
        )
        self.assertEqual(len(data), 5)
        for product, runs in data.items():
            self.assertEqual(set(runs), {"42", "7"})
            for result in runs.values():
                controls = result["controls"]
                self.assertFalse(controls["shuffled"]["links"])
                links = controls["original"]["links"]
                self.assertEqual(links.keys(), controls["rotated"]["links"].keys())
                for record in links.values():
                    self.assertEqual(record["errors"], 0)
                    self.assertEqual(record["same"][0], 0)
                    self.assertEqual(*record["different"])
                    self.assertEqual(
                        record["same"][1] + record["different"][1],
                        record["n"] * (record["n"] - 1),
                    )
                if not links:
                    continue
                stable = result["conflicts"]["stable"]
                self.assertFalse(stable["clean"])
                for record in stable["roles"]:
                    if "size" in record:
                        choices = [
                            (sum(a["errors"]), a["size"])
                            for a in record["scores"]
                            if a["errors"][0] == 0
                        ]
                        self.assertEqual(record["size"], min(choices)[1])
                if product == "juice_bottle":
                    mismatch = set(range(120, 142))
                    self.assertTrue(mismatch.issubset(stable["logical"]))
                    self.assertEqual(
                        len(
                            mismatch.intersection(
                                result["conflicts"]["centered_gray"]["logical"]
                            )
                        ),
                        12,
                    )
