import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.axis_completion import (
    Atlas,
    AxisCompletion,
    Pose,
    features,
    poses,
    traces,
)
from normal_parts.axis_completion_results import METHODS, audit, verify


class AxisTests(unittest.TestCase):
    def test_alignment_under_rotation(self):
        mask = np.zeros((61, 61), bool)
        mask[27:34, 16:40] = 1
        mask[23:38, 36:43] = 1
        a, b = [next(poses(z, 1)) for z in [mask, np.rot90(mask)]]
        np.testing.assert_allclose(a.spread, b.spread)
        np.testing.assert_allclose(a.axis[::-1] * [1, -1], b.axis, atol=1e-6)
        np.testing.assert_array_equal(
            a.crop(np.uint8(mask), 15), b.crop(np.uint8(np.rot90(mask)), 15)
        )

    def test_direction_input_excludes_extension(self):
        atlas = Atlas(np.float32([0, 0, 0.01]), 1, 28, None, np.array([4, 12]), 18, 46)
        pose = Pose(np.array([100, 100]), np.array([1.0, 0.0]), atlas.size, 450)
        blank = np.zeros((57, 113, 3), "uint8")
        full = blank.copy()
        full[27:30, 74:102] = 150
        self.assertGreater(traces(atlas, full)[0], traces(atlas, blank)[0])
        np.testing.assert_array_equal(
            features(atlas, blank, pose, blank.shape),
            features(atlas, full, pose, blank.shape),
        )

    def test_abstain_without_color(self):
        train = np.zeros((8, 32, 32, 3), "uint8")
        self.assertIsNone(Atlas.learn(train, np.ones(32768), 1))

    def test_only_complete_empty_masks(self):
        prior, model = Mock(), Mock()
        prior.predict.return_value = np.eye(2, dtype=bool)
        self.assertIs(
            AxisCompletion(prior, model).predict(None), prior.predict.return_value
        )
        model.masks.assert_not_called()
        prior.predict.return_value = np.zeros((2, 2), bool)
        self.assertIs(
            AxisCompletion(prior, None).predict(None), prior.predict.return_value
        )

    def test_reject_overwrite(self):
        row = {key: [3, 1, 1] for key in METHODS}
        row["neural"] = [3, 2, 2]
        with self.assertRaisesRegex(ValueError, "Overwrote"):
            audit(
                {"span": [3, 4], "calibration": [1, 2], "images": {"a": row}},
                {"images": {"a": {"material": row["prior"]}}},
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_axis_completion_results.json").read_text()
        )
        for pairs in verify(runs, root).values():
            for report in pairs.values():
                new, old = report["neural"], report["prior"]
                self.assertEqual(new["logical_anomalies"], old["logical_anomalies"])
                self.assertEqual(new["clean"], 0)
                for key in ("dice", "mean"):
                    self.assertGreater(
                        new["structural_anomalies"][key],
                        old["structural_anomalies"][key],
                    )
                self.assertLess(
                    new["structural_anomalies"]["misses"],
                    old["structural_anomalies"]["misses"],
                )
