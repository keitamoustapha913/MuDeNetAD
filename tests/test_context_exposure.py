import unittest

import numpy as np

from context_exposure import adjust


class ExposureTests(unittest.TestCase):
    def test_channel_gains_and_offsets_cancel(self):
        image = np.arange(60, dtype=np.float32).reshape(4, 5, 3)
        changed = image * np.float32([1, 1.5, 2]) + np.float32([10, 5, 0])
        np.testing.assert_allclose(adjust(image), adjust(changed), atol=2e-5)

    def test_flat_channels_remain_finite(self):
        x = np.zeros((4, 4, 3), np.uint8)
        np.testing.assert_array_equal(adjust(x), np.full_like(x, 100))

    def test_reserved_photos_are_disjoint(self):
        from context_holdout import split

        train, extra = split(list(range(372)))
        self.assertEqual(len(extra), 75)
        self.assertFalse(set(train) & set(extra))
        self.assertEqual(sorted(train + extra), list(range(372)))
