import unittest
from unittest.mock import patch

import numpy as np
import torch

from vacant_area import Vacancy, contours, interior, train
from vacant_area_audit import replay


class VacancyTest(unittest.TestCase):
    def test_selects_only_components_containing_landmarks(self):
        image = np.zeros((24, 36), "B")
        image[2:14, 3:16] = 255
        image[6:9, 7:10] = 0
        image[3:12, 20:30] = 255
        for sign, obs in ((1, image), (-1, 255 - image)):
            target = contours(obs, 127, sign, [(8, 7)])
            self.assertEqual(target.sum(), 12 * 13)
            self.assertEqual(target[7, 8], 1)

    def test_exterior_preserves_holes(self):
        image = np.zeros((50, 50), "B")
        image[8:42, 8:42] = 180
        image[15:25, 15:25] = 0
        mask = interior(image)
        self.assertTrue(mask[20, 20])
        self.assertFalse(mask[0, 0])

    def test_equal_area_different_mask_untouched(self):
        model = Vacancy(None, None)
        image = np.ones((20, 20, 3), "B")
        region = np.eye(20, dtype=bool)
        other = region[::-1]
        with (
            patch.object(model, "region", return_value=region),
            patch.object(model, "occupied", return_value=region) as predict,
        ):
            self.assertIs(model.predict(image, other), other)
            predict.assert_not_called()
            self.assertFalse(model.predict(image, region).any())

    def test_repeat_training(self):
        im = np.eye(50, dtype="B")
        a, b = [train([(im, im)], 42, steps=1) for _ in range(2)]
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))

    def test_replay_preserves_other_photos_and_rejects_impossible_trim(self):
        lines = [
            "a good/1 0 0 0 0 0",
            "a logical_anomalies/2 4 3 6 3 6",
            "a structural_anomalies/3 5 4 4 4 4",
        ]
        row = {k: [4, 3, 6] for k in ("region", "inside", "exclude", "both")}
        row["both"] = [4, 3, 4]
        data = {"a": [12, [], {"42": {"logical_anomalies/2": row}}]}
        result = replay(data, 42, lines)
        self.assertEqual(result["both"][0], [0, 0, 1])
        self.assertEqual(
            result["both"][1]["all"]["structural_anomalies"]["correct_pixels"], 4
        )
        row["both"] = [4, 1, 5]
        with self.assertRaises(ValueError):
            replay(data, 42, lines)
