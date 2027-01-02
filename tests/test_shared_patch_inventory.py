import unittest
from pathlib import Path

import numpy as np

from normal_parts.shared_patch_inventory import Inventory, Vocabulary, run


class InventoryTests(unittest.TestCase):
    def test_vocabulary_repeats_and_preserves_area(self):
        patches = np.random.default_rng(42).normal(size=(8, 8, 6)).astype("f")

        def encode():
            return Vocabulary.learn([patches.reshape(-1, 6)], 7, 4).encode(patches)

        field = encode()
        np.testing.assert_array_equal(field, encode())
        np.testing.assert_allclose(field.sum(-1), 1, atol=1e-6)

    def test_movement_preserves_inventory_but_replacement_does_not(self):
        good = np.eye(2)[np.indices((8, 8))[0] // 4]
        model = Inventory.learn([good, good])
        moved = good[::-1]
        fields = model.maps(moved)
        self.assertGreater(fields["local"].max(), 0)
        np.testing.assert_array_equal(fields["inventory"], 0)
        changed = good.copy()
        changed[0] = good[-1]
        score = model.contributions(changed)
        self.assertGreater(score[0].min(), 0)
        np.testing.assert_array_equal(score[1:], 0)

    def test_average_contribution_matches_whole_image_distance(self):
        rng = np.random.default_rng(8)
        train = rng.dirichlet(np.ones(4), size=(30, 5, 7))
        model = Inventory.learn(train)
        x = train[0]
        delta = (x - model.expected).mean((0, 1))
        self.assertAlmostEqual(
            model.contributions(x).mean(), delta @ model.precision @ delta
        )

    def test_reject_duplicate_collections(self):
        with self.assertRaises(ValueError):
            next(run([Path(".")] * 5))
