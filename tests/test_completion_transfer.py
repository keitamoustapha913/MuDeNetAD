import unittest

import numpy as np

from completion_transfer import prompts, summary


class TransferTests(unittest.TestCase):
    def test_partial_annotations_are_subsets_and_halves_partition(self):
        for shape in [(40, 30), (30, 40)]:
            truth = np.zeros(shape, bool)
            truth[3:-4, 4:-5] = True
            truth[12, 12] = False
            masks = prompts(truth)
            for name, m in masks.items():
                self.assertFalse((m & ~truth).any())
                if name != "intact":
                    self.assertLessEqual(abs(2 * int(m.sum()) - int(truth.sum())), 1)
                np.testing.assert_array_equal(prompts(truth)[name], m)
            np.testing.assert_array_equal(masks["first"] ^ masks["last"], truth)
            self.assertFalse((masks["first"] & masks["last"]).any())
            self.assertFalse(masks["core"][3].any())

    def test_reject_empty_and_count_effects(self):
        with self.assertRaises(ValueError):
            prompts(np.zeros((40, 40), bool))
        scores = np.array(
            [[60, 61, 62, 63, 64], [60, 60, 58, 60, 62], [60, 59, 60, 60, 60]]
        )
        self.assertEqual(
            summary({"first": scores})["first"], [[60, 60, 60, 61, 62], 1, 1, 2]
        )
