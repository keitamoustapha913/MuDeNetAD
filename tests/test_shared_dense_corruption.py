import unittest
from unittest.mock import patch

import torch

from normal_parts.shared_dense_corruption import detect, review, study


class CorruptionTest(unittest.TestCase):
    def test_test_crops_do_not_affect_training(self):
        x = torch.randint(256, (5, 4, 24, 24), dtype=torch.uint8)
        a = detect(x, 2, 7, 3, steps=3)
        x[3:] = 0
        b = detect(x, 2, 7, 3, steps=3)
        torch.testing.assert_close(a[:3], b[:3])
        self.assertTrue(b.isfinite().all())

    def test_repair_precedence_and_calibration(self):
        xy = torch.tensor([[[8, 8], [30, 40]]] * 7)
        types = torch.tensor([[[0.6, 0.4], [0.0, 1.0]]] * 7)
        types[4, 0] = torch.tensor([1.0, 0.0])
        decisions = torch.tensor([0, 1, 2, 3, 3, 0, 0])
        scores = torch.tensor(
            [
                [0.0, 2.0],
                [1.0, 4.0],
                [1.0, 5.0],
                [1.0, 9.0],
                [1.0, 9.0],
                [1.0, 3.0],
                [1.0, 6.0],
                [1.0, 4.0],
                [1.0, 7.0],
            ]
        )

        def result(guard):
            return review(
                decisions,
                types,
                0.9,
                scores,
                1,
                2,
                xy,
                11,
                (192, 256),
                {6: None},
                guard,
            )

        self.assertEqual(set(result(False)), {0, 4, 6})
        self.assertEqual(set(result(True)), {0, 3, 6})
        self.assertIsNone(result(True)[6])
        self.assertTrue(result(True)[3][60, 80])

    def test_absent_color_model_abstains(self):
        with patch(
            "normal_parts.shared_dense_corruption.repair", return_value=iter(())
        ):
            self.assertEqual(list(study(*([None] * 12), extra=[])), [])
