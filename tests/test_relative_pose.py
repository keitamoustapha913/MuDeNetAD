import unittest

import numpy as np
import torch

from relative_pose import agreement, choose, learn, positions, projection, responses


class PairAlignmentTest(unittest.TestCase):
    def test_loss_counts_only_pairs_with_the_requested_shift(self):
        logits = torch.full((2, 2, 11), -10.0)
        logits[:, 0, 4] = 10
        logits[0, 1, 7] = 10
        logits[1, 1, 2] = 10
        delta = torch.tensor([3, -2])
        self.assertLess(float(agreement(logits, delta)), 1e-4)
        self.assertGreater(float(agreement(logits, -delta)), 10)
        self.assertGreater(float(agreement(logits, torch.tensor([-8, 9]))), 10)

    def test_offset_does_not_assume_centered_product(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 255, (100, 140, 3), dtype="B")
        ref = projection(image)
        obs = projection(np.roll(image, (8, -4), axis=(0, 1)))
        for a, b, shift in zip(obs, ref, [-4, 8], strict=True):
            scores = responses(a, b, 13)
            self.assertEqual(int(positions(scores[:, 3])), shift)
        with self.assertRaises(ValueError):
            responses(ref[1], ref[0], 13)

    def test_flat_signals_are_neutral(self):
        flat = np.ones((90, 3), "f")
        scores = responses(flat, flat, 10)
        np.testing.assert_array_equal(positions(scores.T), [0, 0, 0])

    def test_pair_training_and_control(self):
        rng = np.random.default_rng(7)
        x = np.zeros((100, 2, 17, 2), "f")
        base = rng.integers(4, 13, len(x))
        shift = rng.integers(-4, 5, len(x))
        x[np.arange(len(x)), 0, base, 1] = 1
        x[np.arange(len(x)), 1, base + shift, 1] = 1
        x[:, :, 2, 0] = 1
        self.assertEqual(choose(x, shift), 1)
        state = torch.get_rng_state()
        model = learn(x[:80], shift[:80], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        with torch.no_grad():
            scores = model(torch.from_numpy(x[80:])).squeeze(-1).numpy()
        result = positions(scores)
        np.testing.assert_array_equal(result[:, 1] - result[:, 0], shift[80:])

    def test_select_axes_and_remove_training_origin(self):
        from pose_selection import Pose

        rng = np.random.default_rng(42)
        ref = [rng.normal(size=(128, 2)).astype("f") for _ in range(2)]

        def view(dx, dy):
            profiles = [r.copy() for r in ref]
            for k, shift in enumerate((dx + 4, dy - 3)):
                profiles[k][:, k] = np.roll(ref[k][:, k], shift)
            return profiles

        delta = np.array([[23, -10], [-12, 14], [10, -23]])
        pairs = [(view(0, 0), view(*d)) for d in delta]
        pose = Pose.fit(ref, pairs, delta)
        self.assertEqual([a.channel for a in pose.axes], [0, 1])
        np.testing.assert_array_equal(pose.from_profiles(view(12, -9)), [12, -9])
