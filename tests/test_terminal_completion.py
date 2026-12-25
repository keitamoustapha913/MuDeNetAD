import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.axis_completion import Atlas
from normal_parts.terminal_completion import Terminals, ends
from normal_parts.terminal_completion_results import audit, verify


class TerminalTests(unittest.TestCase):
    def test_registration_tolerates_shift_but_not_erasure(self):
        image = np.zeros((41, 81, 3), "uint8")
        image[15:26, 26:55, 2] = 100
        atlas = Atlas(np.float32([0, 0, 0.01]), 1, 20, image, np.array([4, 9]), 15, 38)
        moved = np.roll(image, 2, axis=0)
        self.assertEqual([score for score, _ in ends(atlas, moved)], [0, 0])
        moved[:, 40:] = 0
        left, right = ends(atlas, moved)
        self.assertEqual(left[0], 0)
        self.assertGreater(right[0], 0)

    def test_other_routes_unchanged(self):
        prior = Mock()
        prior.predict.return_value = np.eye(2, dtype=bool)
        self.assertIs(Terminals(prior, None).predict(None), prior.predict.return_value)

    def test_reject_overwrite(self):
        row = {"prior": [1, 1, 1], "fragment": [1, 1, 1], "ends": [1, 0, 0]}
        params = {"span": [10, 20], "calibration": [9, 40], "limits": [400, 320]}
        with self.assertRaisesRegex(ValueError, "Overwrote"):
            audit(
                dict(params, images={"a": row}),
                dict(params, images={"a": {"loose": row["prior"]}}),
            )

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads(
            (root / "normal_parts_terminal_completion_results.json").read_text()
        )
        for pairs in verify(runs, root).values():
            for report in pairs.values():
                new, old = report["ends"], report["prior"]
                self.assertEqual(
                    new["logical_anomalies"]["mean"], old["logical_anomalies"]["mean"]
                )
                self.assertLessEqual(new["clean"], 1)
                for key in ("dice", "mean"):
                    self.assertGreater(
                        new["structural_anomalies"][key],
                        old["structural_anomalies"][key],
                    )
