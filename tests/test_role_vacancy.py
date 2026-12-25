import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from normal_parts.frame_offset import FrameOffset, coverage
from normal_parts.role_vacancy import RoleVacancy
from normal_parts.role_vacancy_check import summarize, translate_mask


class VacancyTests(unittest.TestCase):
    def test_registration(self):
        image = np.random.default_rng(42).integers(
            256, size=(128, 160, 3), dtype=np.uint8
        )
        frame = FrameOffset.learn([image])
        moved = np.roll(image, (-16, 20), axis=(0, 1))
        np.testing.assert_array_equal(frame.estimate(moved), [20, -16])
        with self.assertRaises(ValueError):
            frame.estimate(image[:-1])
        blank = np.zeros_like(image)
        np.testing.assert_array_equal(
            FrameOffset.learn([blank]).estimate(blank), [0, 0]
        )

    def test_crop(self):
        mask = np.eye(4, dtype=bool)
        shifted = translate_mask(mask, (1, -1))
        np.testing.assert_array_equal(shifted, np.eye(4, k=2, dtype=bool))
        coords = np.array([[[-2, 0], [0, 0], [2, 0]]])
        self.assertEqual(coverage((2, 4), (2, 1), np.ones((1, 3), bool), coords), 2 / 3)

    def test_strict_gate(self):
        vacancy = Mock(threshold=0.5, masks=[1, 2])
        model = RoleVacancy(
            vacancy, SimpleNamespace(use_visual=True), 1, {"visual": 0.3}, None
        )
        model.proposals = Mock(return_value={"visual": (1, 2, 0.3)})
        image = np.zeros((8, 8, 3))
        row = np.zeros((3, 3))
        self.assertIsNone(model.predict(image, row))
        model.proposals.assert_not_called()
        row[0, 2] = 0.5
        self.assertIsNone(model.predict(image, row))
        model.limits["visual"] = 0.31
        self.assertIs(model.predict(image, row), vacancy.project.return_value)
        vacancy.project.assert_called_once_with((8, 8), 1, 2)

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]
        runs = json.loads((root / "normal_parts_role_vacancy_results.json").read_text())
        camera = json.loads(
            (root / "normal_parts_role_camera_results.json").read_text()
        )
        self.assertEqual(set(runs), set(camera))
        for seed in ("42", "7"):
            entries = [r[seed] for r in runs.values()]
            for product, runs_by_seed in runs.items():
                entry = runs_by_seed[seed]
                self.assertEqual(entry["usable"], product != "screw_bag")
                if entry["usable"]:
                    self.assertEqual(
                        entry["shifted"]["method"] == "visual",
                        camera[product][seed]["switch"],
                    )
                    for condition in ("original", "shifted"):
                        report = entry[condition]
                        for group in report["groups"].values():
                            for item in group["candidates"].values():
                                for label in report["limits"]:
                                    hit, size, _ = item[label]
                                    self.assertTrue(
                                        0 <= hit <= min(size, item["foreground"])
                                    )

            def score(condition, label, group="logical_anomalies", entries=entries):
                return summarize(entries, condition, group, label, True)

            self.assertEqual(
                score("original", "coordinates"), score("original", "selected")
            )
            for metric in ("dice", "mean"):
                self.assertGreater(
                    score("shifted", "selected")[metric],
                    score("shifted", "coordinates")[metric],
                )
            self.assertEqual(score("shifted", "selected", "good")["alarms"], 0)
