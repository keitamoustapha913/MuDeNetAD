import unittest

import cv2 as cv
import numpy as np

from adjacent_inventory import adjacent_inventory
from occupancy_completion import Completion, discrepancy, inventory, zones
from occupancy_control import examples
from quantity_control import variants
from robust_occupancy import RobustOccupancy


class AdjacentInventoryTests(unittest.TestCase):
    def test_partition_preserves_mass_and_isolates_hidden_zone(self):
        labels = zones((13, 19), 4)
        x = np.random.default_rng(42).random((3, 13, 19, 3)).astype("f")
        x /= x.sum(-1, keepdims=True)
        a = adjacent_inventory(x, labels)
        np.testing.assert_allclose(
            a[:, :, :3] + a[:, :, 3:], inventory(x, labels), atol=1e-6
        )
        x[:, labels == 6] = [0, 1, 0]
        b = adjacent_inventory(x, labels)
        np.testing.assert_array_equal(np.delete(a, 6, axis=1), np.delete(b, 6, axis=1))

    def test_joining_is_visible_without_area_change(self):
        labels = np.zeros((1, 4), int)
        x = np.eye(2, dtype="f")[[[0, 1, 0, 1], [0, 0, 1, 1]]][:, None]
        old = inventory(x, labels)
        np.testing.assert_array_equal(old[0], old[1])
        new = adjacent_inventory(x, labels)
        np.testing.assert_array_equal(new[:, 0], [[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]])

    def test_connected_counts_and_exact_permutations(self):
        data = variants(examples(90, 456))

        def sorted_cells(image):
            return sorted(map(tuple, image[24:28, 24:28].reshape(-1, 3)))

        for key, images in data.items():
            self.assertEqual(len(images), 60)
            for original, image in zip(data["original"], images, strict=True):
                mask = (image[..., 0] > 0.6).astype("uint8")
                self.assertEqual(mask.sum(), 3 if key == "deleted" else 4)
                n = cv.connectedComponents(mask, connectivity=4)[0] - 1
                if key == "joined":
                    self.assertIn(n, [2, 3])
                else:
                    self.assertEqual(n, 3 if key == "deleted" else 4)
                if key in ("moved", "joined"):
                    self.assertEqual(sorted_cells(original), sorted_cells(image))

    def test_two_pairs_and_one_run_still_collide(self):
        # Every cell has an identical neighbor in both pictures.
        labels = np.zeros((1, 8), int)
        rows = np.array([[1, 1, 0, 0, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]])
        data = np.eye(2, dtype="f")[rows][:, None]
        new = adjacent_inventory(data, labels)
        np.testing.assert_array_equal(new[0], new[1])

    def test_outlier_removed_only_from_context(self):
        normal = np.full((5, 64, 2), 0.5, dtype="f")
        probe = RobustOccupancy.__new__(RobustOccupancy)
        probe.model = Completion.fit(normal, 7, steps=2)
        probe.cutoffs = {"mean": np.full(64, 0.2)}
        changed = normal.copy()
        changed[:, 13] = [1, 0]
        before = probe.expected(normal)
        after = probe.expected(changed)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
            self.assertTrue((discrepancy(changed, after[key])[:, 13] > 0.2).all())
        changed[:, 13] = [0.6, 0.4]
        for method, width in (("single", 1), ("block", 2)):
            np.testing.assert_array_equal(
                probe.expected(changed)[method], probe.model.predict(changed, width)
            )
