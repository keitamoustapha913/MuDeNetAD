import unittest

import numpy as np
import torch

from normal_parts.relative_completion import RelativeCompletion, motion_evidence
from normal_parts.set_completion import SetCompletion, hide_one


class RelativeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.train = np.array([[10, 20], [90, 40], [75, 120]]) + rng.normal(
            size=(90, 3, 2)
        )
        self.shifted = self.train + rng.normal(size=(90, 1, 2)) * 10

    def test_motion_requires_more_spread(self):
        self.assertFalse(motion_evidence(self.train, self.train + 100))
        self.assertTrue(motion_evidence(self.train, self.shifted))
        with self.assertRaises(ValueError):
            motion_evidence(self.train, self.shifted[:1])

    def test_origin_does_not_depend_on_visible_order_or_batch(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            slots = SetCompletion.fit(self.train, 4)
        model = RelativeCompletion(slots, self.train, self.shifted)
        x, y = hide_one(self.shifted)
        pred = model.predict(x)
        np.testing.assert_allclose(pred, model.predict(x[:, ::-1].copy()), atol=1e-4)
        np.testing.assert_allclose(pred[127:129], model.predict(x[127:129]), atol=1e-4)
        baseline = np.linalg.norm(slots.predict(x) - y, axis=1).mean()
        self.assertLess(np.linalg.norm(pred - y, axis=1).mean(), baseline / 2)

    def test_no_extra_variance_gives_zero_gain(self):
        with torch.random.fork_rng(devices=[]):
            model = RelativeCompletion(
                SetCompletion(self.train), self.train, self.train
            )
        self.assertTrue(torch.equal(model.gain, torch.zeros_like(model.gain)))
