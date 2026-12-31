import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from material_pair import MaterialInspector, measure, run


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((3, 5, 3), np.uint8)
        self.mask = np.zeros((3, 5), bool)
        self.mask[0, 1] = True
        self.scene = Mock(orientation=None)
        self.scene.predict.return_value = self.mask

    def test_compare_independently_on_rotated_mask(self):
        self.scene.orientation = Mock()
        self.scene.orientation.align.return_value = (np.rot90(self.image), 1)

        def add(row):
            def predict(image, prior):
                self.assertEqual(image.shape, (5, 3, 3))
                np.testing.assert_array_equal(prior, np.rot90(self.mask))
                result = prior.copy()
                result[row, 2] = True
                return result

            return Mock(predict=predict)

        model = MaterialInspector(self.scene, add(0), add(1))
        base, shift, absence, total = model.paired(self.image)
        self.scene.predict.assert_called_once()
        np.testing.assert_array_equal(base, self.mask)
        np.testing.assert_array_equal(shift | absence, total)
        self.assertEqual(total.shape, self.mask.shape)
        self.assertEqual(total.sum(), 3)
        self.assertTrue(total[2, 4] and total[2, 3])

    def test_no_alarm_bypasses_both_reviews(self):
        self.mask[:] = False
        model = MaterialInspector(self.scene, Mock(), Mock())
        self.assertFalse(model.predict(self.image).any())
        model.shift.predict.assert_not_called()
        model.absence.predict.assert_not_called()

    def test_unavailable_transition(self):
        absence = Mock()
        absence.predict.return_value = self.mask.copy()
        model = MaterialInspector(self.scene, None, absence)
        with (
            patch("material_pair.read", return_value=self.image),
            patch("material_pair.load_mask", return_value=self.mask),
        ):
            values = measure(Path("example"), model, ["logical_anomalies/x", "good/y"])
        self.assertEqual(values["logical_anomalies/x"], [[1, 1, 1]] * 4)
        self.assertEqual(values["good/y"], [[0, 0, 1]] * 4)


class ResumeTests(unittest.TestCase):
    def test_interruption_restores_training_and_all_four_scores(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "checkpoint"
            roots = [Path(tmp) / name for name in ("a", "b")]
            keys = ["good/0", "logical_anomalies/0", "structural_anomalies/0"]
            rows = {
                keys[0]: [[0, 0, 0]] * 4,
                keys[1]: [[3, 1, 1], [3, 2, 2], [3, 2, 2], [3, 3, 3]],
                keys[2]: [[1, 1, 1]] * 4,
            }
            identity = (b"test", [{"keys": keys}] * 2)
            points = np.ones((4, 2, 3), np.float32)
            with (
                patch("material_pair.identity", return_value=identity),
                patch(
                    "material_pair.live_layout.prepare",
                    return_value=(None, {"train": points}),
                ) as prep,
                patch(
                    "material_pair.live_resume.fit_one",
                    side_effect=[Mock(), InterruptedError, Mock()],
                ) as fit,
                patch("material_pair.MaterialInspector.fit"),
                patch("material_pair.measure", return_value=rows),
            ):
                with self.assertRaises(InterruptedError):
                    run(roots, 42, directory)
                result = run(roots, 42, directory)
                self.assertEqual(prep.call_count, 3)
                restored = fit.call_args.args[1][0][1]["train"]
                np.testing.assert_array_equal(restored, points)
                self.assertEqual(restored.dtype, points.dtype)
                self.assertEqual(result["combined"]["passed"], 6)
                self.assertEqual(
                    result["baseline"]["all"]["logical_anomalies"]["pooled"], 50
                )
                self.assertEqual(
                    result["shift"]["all"]["logical_anomalies"]["pooled"], 80
                )
                self.assertEqual(result, run(roots, 42, directory))
                (directory / "paired-0.json").write_bytes(b"bad\n{}")
                with self.assertRaisesRegex(ValueError, "Damaged"):
                    run(roots, 42, directory)
