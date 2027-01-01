import unittest

import numpy as np
import torch

from context_absence import learn, prepare, register
from context_absence_audit import records
from normal_parts.data import translate


class AbsenceTest(unittest.TestCase):
    def test_registration(self):
        ref = np.random.default_rng(42).random((90, 120)).astype("f")
        aligned, shift = register(translate(ref, (2, -3)), ref)
        self.assertEqual(shift, (-2, 3))
        np.testing.assert_array_equal(aligned[4:-4, 4:-4], ref[4:-4, 4:-4])

    def test_repeat(self):
        _, bank = prepare([np.full((12, 12, 3), 20, np.uint8)] * 4)
        state = torch.get_rng_state()
        a, b = [learn(bank, 7, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue((a[2] > 0).all())
        for x, y in zip(a[0].parameters(), b[0].parameters(), strict=True):
            torch.testing.assert_close(x, y)

    def test_subset(self):
        runs = {s: [1, 2, [{"a": [10, 5, 8]}, {}, {}]] for s in ("42", "7")}
        data = [["item", {"a": 10}, runs]]
        truth = {"item": {"a": 10}}
        self.assertEqual(len(records(data, truth)), 6)
        runs["7"][2][1]["a"] = [10, 6, 9]
        with self.assertRaises(ValueError):
            records(data, truth)

    def test_confirm_component(self):
        from context_absence_guard import retain

        mask = np.zeros((10, 10), bool)
        mask[:3, :3] = True
        mask[-3:, -3:] = True
        delta = np.zeros_like(mask, dtype="f")
        delta[0, 0] = 2
        delta[-1, -1] = 1
        delta[5, 5] = 100
        out = retain(mask, delta, 1)
        self.assertEqual(int(out.sum()), 9)
        self.assertTrue(out[2, 2])
