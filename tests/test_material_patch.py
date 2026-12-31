import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import material_patch as model
from normal_parts.material_patch_results import compare


class MaterialPatchTests(unittest.TestCase):
    def test_features_and_width(self):
        x = model.features(np.full((128, 160, 3), 120, "B"))
        self.assertEqual(x.shape, (16, 20, 18))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x[:, :, 1:9] == 0).all())

    def test_wide_growth_falls_back_to_peak(self):
        score = np.zeros((16, 20), "f")
        score[6, 5] = 3
        score[1, 2] = 2
        image = np.zeros((128, 160, 3), "B")
        rough, grown, selected = model.outlines(image, score, np.ones_like(score, bool))
        self.assertTrue(grown.all())
        self.assertEqual(rough.sum(), 64)
        np.testing.assert_array_equal(selected, rough)

    def test_calibration_and_preservation(self):
        mask = np.zeros((128, 160), bool)
        image = np.zeros((*mask.shape, 3), "B")
        field = np.ones((16, 20), "f")
        with (
            patch.object(model, "learn", return_value=[(field > 0, None, 1)]),
            patch.object(model, "response", return_value=field) as response,
        ):
            predict = model.inspector(None)
            self.assertIs(predict(image, mask), mask)
            mask[0, 0] = True
            self.assertIs(predict(image, mask), mask)
            response.assert_called_once()

    def test_replay_preserves_nonempty_and_validates_counts(self):
        items = {"x": (10, [[0, 0]]), "y": (10, [[0, 5]])}
        values = [1, [10, 6, 9], [10, 9, 12], [10, 9, 12]]
        record = {"limits": [5], "test": dict.fromkeys(items, values)}
        out = compare(items, record)
        self.assertEqual(out["x"][1][-1], [9, 12])
        self.assertEqual(out["y"][1][-1], [0, 5])
        values[-1] = [10, 7, 9]
        with self.assertRaisesRegex(ValueError, "proposal"):
            compare(items, record)
        values[-1] = values[1] = [10, 11, 12]
        with self.assertRaisesRegex(ValueError, "counts"):
            compare(items, record)
