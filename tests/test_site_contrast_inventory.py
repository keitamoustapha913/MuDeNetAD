import unittest

import numpy as np

from normal_parts import site_contrast_inventory as inventory


class ContrastInventoryTest(unittest.TestCase):
    def test_uniform_images_have_no_evidence(self):
        images = [np.full((50, 50), 50, np.uint8)] * 30
        self.assertIsNone(inventory.discover(images))

    def test_peak_coordinates_and_scale(self):
        rng = np.random.default_rng(42)
        image = rng.integers(10, 90, size=(100, 120), dtype=np.uint8)
        pattern = rng.integers(0, 255, size=(11, 11)).astype("f")
        for y, x in [(13, 35), (60, 72)]:
            image[y - 5 : y + 6, x - 5 : x + 6] = pattern
        rows, patches = inventory.examples([image], pattern, 2)
        self.assertEqual(patches.shape, (1, 7, 24, 24))
        self.assertEqual(
            set(map(tuple, rows[0, :2, 1:])), {(70.5, 26.5), (144.5, 120.5)}
        )
        self.assertGreater(rows[0, 1, 0], 0.999)
        self.assertLess(rows[0, 2, 0], 0.9)

    def test_identity_features_preserve_batch_and_ignore_quarter_turns(self):
        x = np.random.default_rng(7).random((3, 4, 24, 24), dtype=np.float32)
        f = inventory.features(x)
        self.assertEqual(f.shape, (3, 4, 576))
        np.testing.assert_allclose(
            f, inventory.features(np.rot90(x, axes=(2, 3))), atol=2e-7
        )

    def test_pooling_averages_each_patch_separately(self):
        x = np.random.default_rng(7).random((3, 4, 24, 24), dtype=np.float32)
        f = inventory.features(x, 3)
        self.assertEqual(f.shape, (3, 4, 64))
        np.testing.assert_allclose(f.mean(-1), x.mean((-2, -1)), atol=2e-7)

    def test_discovers_three_moving_copies(self):
        rng = np.random.default_rng(9)
        images = []
        for _ in range(65):
            im = rng.integers(190, 205, (96, 96), dtype=np.uint8)
            for y, x in [(18, 25), (72, 28), (45, 70)]:
                y, x = rng.integers(-6, 7, 2) + [y, x]
                im[y - 2 : y + 3, x - 2 : x + 3] = 50
            images.append(im)
        pattern, count, threshold, gap = inventory.mine(images, 5, 1)
        self.assertGreater(gap, 0)
        self.assertEqual(count, 3)
        scores, _ = inventory.match(images[-1], pattern)
        self.assertEqual((scores > threshold).sum(), 3)
