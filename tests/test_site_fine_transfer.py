import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_fine_change import FineChange, nearby
from normal_parts.site_fine_transfer import evaluate


class FineTransferTests(unittest.TestCase):
    def test_classifier_cannot_set_its_own_maximum(self):
        image = np.zeros((32, 32, 3), np.uint8)
        changed = image.copy()
        changed[12:20, 12:20] = 255
        data = [image] * 3 + [changed]
        references = []

        def examples(model, images, seed, *, sampling):
            self.assertEqual(sampling, "hard")
            self.assertEqual(len(images), 2)
            references.append(model.reference.copy())

        with (
            patch.object(FineChange, "examples", examples),
            patch("normal_parts.site_fine_change.fit_samples"),
            patch.object(FineChange, "calibrate"),
        ):
            model = FineChange.learn(data, [image, image], 7, sampling="hard")
        np.testing.assert_array_equal(references[0], nearby(model.strength(image)))
        self.assertTrue((model.reference > references[0]).any())
        np.testing.assert_array_equal(model.reference, nearby(model.strength(changed)))

    def test_negative_samples_exceed_reference_when_possible(self):
        blank = np.zeros((32, 32), np.float32)
        model = FineChange(blank, blank + 1, blank + 1)
        image = np.zeros((32, 32, 3), np.uint8)
        image[10:20, 15:20] = 255
        x = model.examples([image], 42, sampling="hard")
        self.assertTrue((x[1, :, 2] > 0).all())
        fallback = model.examples([image * 0], 42, sampling="hard")
        self.assertTrue(np.isfinite(fallback).all())

    def test_mixed_draw_limits_rare_examples_without_changing_marks(self):
        blank = np.zeros((32, 32), np.float32)
        model = FineChange(blank, blank + 1, blank + 3)
        image = np.zeros((32, 32, 3), np.uint8)
        strength = blank.copy()
        strength[4, 5] = 4
        strength[8, 9] = 2.5
        with patch.object(model, "strength", return_value=strength):
            held = model.examples([image, image], 42, sampling="held")
            mixed = model.examples([image, image], 42, sampling="mixed")
        np.testing.assert_array_equal(held[2], mixed[2])
        np.testing.assert_array_equal(held[0], mixed[0])
        np.testing.assert_array_equal(mixed[1, ::384, 2], [1, 1])
        np.testing.assert_array_equal(held[1, 1:384], mixed[1, 1:384])

    def test_refuses_empty_reference(self):
        image = np.zeros((32, 32, 3), np.uint8)
        with self.assertRaises(ValueError):
            FineChange.learn([image], [image, image], 42, sampling="hard")

    def test_evaluation_distinguishes_false_location_and_no_alarm(self):
        model = Mock()
        mask = np.eye(2, dtype=bool)
        model.predict.side_effect = [
            mask,
            ~mask,
            mask,
            mask & False,
            mask,
            mask & False,
            mask,
            ~mask,
            mask,
        ]
        with (
            patch.object(Path, "glob", return_value=[Path(n) for n in "abc"]),
            patch(
                "normal_parts.site_fine_transfer.read",
                return_value=np.zeros((2, 2, 3), np.uint8),
            ),
            patch("normal_parts.site_fine_transfer.load_mask", return_value=mask),
        ):
            rows = list(evaluate(Path("example"), model))
        self.assertEqual(
            rows,
            [
                ("good", 3, 3, None, None),
                ("structural_anomalies", 3, 1, 1, 33.333),
                ("logical_anomalies", 3, 3, 2, 66.667),
            ],
        )
