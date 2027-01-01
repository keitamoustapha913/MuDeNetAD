import unittest

import numpy as np
import torch

from context_fringe import examples, predict, refine, train
from context_fringe_report import results, validate


class FringeTests(unittest.TestCase):
    def test_bounds(self):
        image = np.zeros((24, 24, 3), np.uint8)
        mask = np.eye(24, dtype=bool)
        wide = mask | np.eye(24, k=1, dtype=bool)
        self.assertIsNone(examples(image, [mask, wide], 19))
        e = examples(image, [mask, wide, wide, ~wide], np.float64(19))
        core, extra, x = e
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_array_equal(core, mask)
        # Background proposals from the fourth voter connect to the common region.
        self.assertTrue((core | extra).all())
        model = torch.nn.Linear(x.shape[1], 1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(-1)
            np.testing.assert_array_equal(refine(model, e), mask)
            model.bias.fill_(1)
            self.assertTrue(refine(model, e).all())
        self.assertIs(predict(None, None, None, mask), mask)

    def test_no_disagreement(self):
        mask = np.eye(24, dtype=bool)
        e = examples(np.zeros((24, 24, 3), np.uint8), [mask] * 4, 19)
        self.assertEqual(len(e[2]), 0)
        np.testing.assert_array_equal(refine(torch.nn.Linear(11, 1), e), mask)
        with self.assertRaises(ValueError):
            train([(e[2], np.zeros(0, bool))], 42)

    def test_reject_swapped_pixels(self):
        with self.assertRaises(ValueError):
            validate([[5, 2, 4], [5, 4, 7], [5, 3, 4], [5, 3, 5]])

    def test_archive(self):
        self.assertEqual(len(list(results())), 10)

    def test_learn_from_artificial_labels(self):
        x = np.tile(np.array([[0, 1], [1, 0]], dtype="f"), (16, 1))
        labels = x[:, 0] > 0
        with torch.random.fork_rng(devices=[]):
            before = torch.get_rng_state()
            model = train([(x, labels)], 7)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            with torch.no_grad():
                np.testing.assert_array_equal(
                    model(torch.from_numpy(x)).flatten().numpy() > 0, labels
                )

    def test_limit_is_inclusive(self):
        from context_fringe import bounded

        mask = np.eye(5, dtype=bool)
        e = (mask, ~mask, np.zeros((20, 1), dtype="f"))
        model = torch.nn.Linear(1, 1)
        with torch.no_grad():
            model.bias.fill_(-1)
        np.testing.assert_array_equal(bounded(model, e, 20), mask)
        self.assertTrue(bounded(model, e, 19).all())

    def test_calibrated_replay(self):
        from context_fringe_report import guarded

        rows = list(guarded())
        self.assertEqual(len(rows), 16)
        for _, _, _, _, _, values, gain, mean_gain in rows:
            self.assertEqual(values[2], 0)
            self.assertGreater(gain, 0)
            self.assertGreater(mean_gain, 0)
