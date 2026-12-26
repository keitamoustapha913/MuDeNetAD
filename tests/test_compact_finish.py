from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.compact_finish import CompactFinish, appearance
from normal_parts.finish_results import replay


class FinishTests(TestCase):
    def test_tint_and_brightness(self):
        image = np.full((120, 120, 3), [80, 100, 120], np.uint8)
        row = appearance(image, [55, 65], 12)
        np.testing.assert_allclose(row, [-20, 20, 0, 100, 0, 0], atol=1e-4)

    def test_requires_unique_candidate(self):
        search = Mock()
        search.locate.return_value = np.array([[15, 15, 1], [50, 50, 1]])
        model = CompactFinish(search, 12, np.ones((4, 6)))
        model.limits = np.ones(3)
        mask = np.zeros((80, 80), bool)
        mask[10:21, 10:21] = True
        mask[45:56, 45:56] = True
        image = np.zeros((80, 80, 3), np.uint8)
        with patch.object(
            model, "scores", return_value=np.array([[2, 0, 2], [2, 0, 0]])
        ):
            outputs = model.masks(image, mask)
        self.assertEqual(list(outputs), ["surface"])
        self.assertTrue(outputs["surface"][15, 15])
        self.assertFalse(outputs["surface"][50, 50])
        self.assertFalse(model.masks(image, outputs["surface"]))

    def test_reject_expansion_and_loss_of_impossible_counts(self):
        old = {"k": [10, 7, 9]}
        for row in ([10, 7, 10], [10, 2, 7], [10, 0, 0]):
            with self.assertRaises(ValueError):
                replay(old, {"k": {"surface": row}})
