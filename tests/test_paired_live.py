import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from learned_composition import Inspector
from material_pair import MaterialInspector
from paired_live import compare, coordinates, run, source


class PairedLiveTest(unittest.TestCase):
    def test_share_only_unchanged_scene_and_recover_exact_live_masks(self):
        image = np.zeros((10, 12, 3), "B")
        base = np.zeros((10, 12), bool)
        base[4, 4] = True

        def scene(mask):
            model = Mock(orientation=None)
            model.predict.return_value = mask
            return model

        original = scene(base)
        partner = Mock()
        partner.options.return_value = {"depth": np.roll(base, 2, axis=0)}
        absence = Mock()
        absence.predict.side_effect = lambda im, m: m | np.roll(m, 1, axis=1)
        for other in (
            original,
            scene(np.roll(base, 1, axis=0)),
            scene(np.zeros_like(base)),
        ):
            original.reset_mock()
            model = Inspector(MaterialInspector(other, None, absence), partner)
            masks = compare(original, model, image)
            self.assertEqual(original.predict.call_count, 1)
            np.testing.assert_array_equal(masks[0], base)
            np.testing.assert_array_equal(masks[3], base | np.roll(base, 1, axis=1))
            np.testing.assert_array_equal(masks[-1], model.predict(image))

    def test_binary_landmarks_preserve_only_valid_unavailable_scores(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("paired_live.live_layout.prepare") as prepare,
        ):
            path = Path(tmp) / "landmarks"
            a = np.array([[[3.0, 4.0, -np.inf]]])
            prepare.return_value = (None, {"train": a})
            for _ in range(2):
                np.testing.assert_array_equal(source(None, 7, path, b"tag"), a)
            prepare.assert_called_once()
            with self.assertRaises(ValueError):
                source(None, 7, path, b"changed")
            for bad in ([1.0, 2.0, np.inf], [np.nan, 1.0, 2.0], [-np.inf, 2.0, 3.0]):
                with self.assertRaises(ValueError):
                    coordinates(np.array([[bad]]))

    def test_resume_reproduces_both_fits_and_skips_completed_products(self):
        rows = {
            "good/0": [[0, 0, 0]] * 5,
            "logical_anomalies/0": [[1, 1, 1]] * 5,
            "structural_anomalies/0": [[2, 2, 2]] * 5,
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "paired_live.identity",
                return_value=(b"tag", [{"keys": list(rows)}] * 2),
            ),
            patch(
                "paired_live.live_layout.prepare",
                return_value=(None, {"train": np.zeros((2, 2, 3))}),
            ),
            patch("paired_live.live_resume.fit_one"),
            patch("paired_live.Inspector.fit"),
            patch(
                "paired_live.measure", return_value={"rows": rows, "changed": []}
            ) as measure,
        ):
            folder = Path(tmp)
            roots = [folder / "a", folder / "b"]
            first = run(roots, 7, folder, [1])
            self.assertEqual(first["remaining"], ["a"])
            summary = run(roots, 7, folder, [1, 0])
            self.assertEqual(summary["combined"]["passed"], 6)
            self.assertEqual(run(roots, 7, folder, []), summary)
            self.assertEqual(measure.call_count, 2)
            with self.assertRaises(ValueError):
                run(roots, 7, folder, [1, 1])
