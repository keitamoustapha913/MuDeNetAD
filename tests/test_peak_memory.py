import unittest

import numpy as np
import torch

from peak_memory import encode, nearest


class PeakMemoryTest(unittest.TestCase):
    def test_raw_uses_only_observation_and_embedding_omits_head(self):
        rows = np.zeros((2, 11, 11, 12), "f")
        rows[1, :, :, 4] = 1
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(1452, 1))
        codes = encode(rows, {7: model})
        self.assertEqual(codes["raw"].shape, (2, 363))
        self.assertEqual(codes["7"].shape, (2, 1452))
        d = nearest(codes, {k: x[:1] for k, x in codes.items()})
        np.testing.assert_array_equal(d["raw"], [0, 0])
        np.testing.assert_array_equal(d["7"], [0, 11])

    def test_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            nearest({"raw": None}, {"7": None})
