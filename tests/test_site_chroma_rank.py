import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.site_chroma_field import ChromaField, features
from normal_parts.site_chroma_rank import RankNet, RankReview, copies, fit, inputs


class ChromaRankTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.train = rng.integers(30, 60, (4, 128, 160, 3), dtype=np.uint8)
        self.train[:, 8:120, 25:135, 2] += 115
        self.model = ChromaField.learn(self.train, self.train[:1], 42, learned=False)

    def test_equal_weights_reproduce_fixed_response_and_boundary_inputs(self):
        m = self.model
        image = np.ascontiguousarray(self.train[0, :, ::-1])
        direct, expected = features(image, m.mean, m.scale)
        x = inputs(image, m.mean, m.scale)
        np.testing.assert_array_equal(x.max(0), direct)
        actual = RankReview(m, RankNet(), 0).score(image)
        np.testing.assert_allclose(actual[m.core], expected[m.core], rtol=1e-5)

    def test_wide_control_uses_only_largest_measurement(self):
        review = RankReview.learn(self.model, self.train, self.train[:1], 42, wide=True)
        im = self.train[0]
        x = inputs(im, self.model.mean, self.model.scale)
        expected = cv.blur(x[:, :, :, 2].max(0), (7, 7))
        np.testing.assert_allclose(
            review.score(im)[review.core], expected[review.core], rtol=1e-5
        )
        np.testing.assert_array_equal(
            review.net.scales.softmax(0).detach().numpy(), [0, 0, 1]
        )

    def test_rank_training_has_matched_pairs_and_does_not_modify_images(self):
        original = self.train.copy()
        pairs = copies(self.model, self.train, 42)
        self.assertEqual(pairs.shape, (512, 2, 3, 7, 7, 3))
        self.assertTrue(torch.isfinite(pairs).all())
        np.testing.assert_array_equal(original, self.train)

    def test_weights_learn_and_remain_positive_and_normalized(self):
        state = torch.get_rng_state()
        net = fit(self.model, self.train, 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for params in (net.scales, net.neighbors):
            self.assertGreater(float(params.detach().std()), 0)
            weights = params.detach().flatten().softmax(0)
            self.assertTrue((weights > 0).all())
            self.assertAlmostEqual(float(weights.sum()), 1, places=5)

    def test_small_copies_preserve_pair_shape_and_source_images(self):
        original = self.train.copy()
        pairs = copies(self.model, self.train, 42, small=True)
        self.assertEqual(pairs.shape, (512, 2, 3, 7, 7, 3))
        self.assertTrue(torch.isfinite(pairs).all())
        np.testing.assert_array_equal(original, self.train)

    def test_fixed_control_rejects_small_copy_training(self):
        with self.assertRaisesRegex(ValueError, "fixed filter"):
            RankReview.learn(
                self.model, self.train, self.train[:1], 42, wide=True, small=True
            )

    def test_extreme_patches_contain_each_scale_peak_inside_core(self):
        from normal_parts.site_chroma_contrast import extremes

        patches = extremes(self.model, self.train).numpy()
        self.assertEqual(patches.shape, (12, 3, 7, 7, 3))
        for j, image in enumerate(self.train):
            z = inputs(image, self.model.mean, self.model.scale)
            for k in range(3):
                actual = patches[j * 3 + k, :, 3, 3, k].max()
                self.assertEqual(actual, z[:, self.model.core, k].max())

    def test_contrast_patch_center_equals_dense_evaluation(self):
        from normal_parts.site_chroma_contrast import ContrastNet

        with torch.random.fork_rng(devices=[]):
            net = ContrastNet()
            data = torch.rand(2, 3, 15, 16, 3)
            torch.testing.assert_close(
                net(data)[:, :, 7, 8], net(data[:, :, 4:11, 5:12])[:, :, 3, 3]
            )

    def test_contrast_fit_calibrates_all_normal_images(self):
        state = torch.get_rng_state()
        review = RankReview.learn(
            self.model, self.train, self.train[:1], 42, contrast=True
        )
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(np.isfinite(review.limit))
        for image in self.train:
            mask = np.zeros(image.shape[:2], bool)
            self.assertFalse(review.predict(image, mask).any())
