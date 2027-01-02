import unittest

import numpy as np

from normal_parts.shared_hidden_end import Completion, draw, examples, exposed, frame


def scene(end=120, y=0):
    x = np.zeros((80, 170), "B")
    x[20:60, 10:31] = 200
    x[20 + y : 60 + y, end : end + 21] = 200
    for i in range(31, end):
        h = 38 + round(y * (i - 31) / (end - 31))
        x[h : h + 4, i] = 180
    return x


class HiddenEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = [scene(end, y) for end in (105, 115, 125, 135) for y in (-7, 0, 7)]
        cls.model = Completion(cls.train, 100, 9, 42)

    def test_masking_removes_other_end(self):
        image = scene()
        rows = list(examples(image, 100, 9, self.model.axes))
        self.assertEqual(len(rows), 2)
        for f, target, center, basis in rows:
            self.assertLess(f[0], target[0])
            mask = draw(image.shape, center, basis, target)
            self.assertEqual(mask.sum(), 21 * 40)
            self.assertFalse(mask[40, int(center[0])])
            self.assertTrue(mask[40, 150 - int(center[0])])

    def test_both_directions(self):
        for left in (True, False):
            x = scene()
            if left:
                x[:, :31] = 0
            else:
                x[:, 120:] = 0
            result = self.model.extend(x, 1, None)["neural_end"]
            self.assertTrue(result[40, 20 if left else 130])
            self.assertFalse(result[40, 130 if left else 20])

    def test_unchanged_without_context(self):
        x = scene()
        for count in (0, 2, 3):
            self.assertTrue(
                all(v is None for v in self.model.extend(x, count, None).values())
            )
        x[:, 31:] = 0
        self.assertIsNone(self.model.extend(x, 1, None)["neural_end"])

    def test_rotated_frame(self):
        x = np.rot90(scene())
        axes = frame([np.rot90(a) for a in self.train], 100, 9)
        for _, target, center, basis in examples(x, 100, 9, axes):
            mask = np.rot90(draw(x.shape, center, basis, target), -1)
            self.assertTrue(mask[40, 20] ^ mask[40, 130])
            self.assertEqual(mask.sum(), 840)

    def test_exposure_changes_only_length(self):
        x = np.array([[80.0, 2.0, 3.0], [120.0, 6.0, 7.0]])
        y = np.array([[90.0, 0.0, 20.0, 30.0], [135.0, 1.0, 30.0, 50.0]])
        features, targets = exposed(x, y)
        np.testing.assert_array_equal(features[:2], x)
        np.testing.assert_array_equal(features[-2:, 0], [100, 150])
        np.testing.assert_array_equal(features[:, 1:], np.tile(x[:, 1:], (5, 1)))
        np.testing.assert_array_equal(targets, np.tile(y, (5, 1)))
