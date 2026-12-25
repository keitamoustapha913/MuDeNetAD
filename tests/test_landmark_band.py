import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.landmark_band import BandDetector, positions, select
from normal_parts.landmark_band_results import audit, run


class BandTests(unittest.TestCase):
    def test_positions_exclude_extra_and_weak_peaks(self):
        row = np.array([[10, 14, 2], [5, 4, 0], [3, 6, -1], [40, 31, 2]])
        np.testing.assert_array_equal(positions(row, 20.5), [[10, 14, 20.5]])
        self.assertIsNone(positions(row[1:], 20.5))

    def test_require_both_calibrated_masks_and_high_logits(self):
        masks = {"all": [2, 3], "wide": [3, 4]}
        peaks = {"all": 4, "wide": 5}
        self.assertIs(select(peaks, masks), masks["all"])
        for k, value in masks.items():
            self.assertIsNone(select(peaks, {k: value}))
            self.assertIsNone(select(peaks | {k: np.log(19)}, masks))

    def test_preserve_larger_prior_and_replace_small_mask(self):
        before = np.eye(4, dtype=bool)
        layer = np.ones_like(before)
        prior, model = Mock(), Mock()
        prior.predict.return_value = before
        detector = BandDetector(prior, model)
        for mask, expected in [(before[::-1], before), (layer, layer)]:
            model.assess.return_value = (
                {"all": mask, "wide": mask},
                {"all": 5, "wide": 6},
            )
            self.assertIs(detector.predict(None), expected)

    def test_invalid_archive(self):
        models = {k: {"positives": 1, "limit": 1} for k in ("short", "wide", "all")}
        key = "structural_anomalies/001"
        for scores, masks in [
            ({"wide": 2}, {}),
            (dict.fromkeys(models, 0), {"vote": [1, 1]}),
            (dict.fromkeys(models, 2), {}),
            (dict.fromkeys(models, float("nan")), {}),
        ]:
            with self.assertRaises(ValueError):
                audit(
                    {key: [1, 0, 0]},
                    {"models": models, "images": {key: [1, scores, masks]}},
                )

    def test_replay(self):
        result = run(Path(__file__).resolve().parents[1])
        for checks in result["controls"]["breakfast_box"].values():
            changes = checks["layer"]["changes"]
            self.assertTrue(changes)
            self.assertTrue(
                all(
                    k.startswith("structural_anomalies/") and h > 0
                    for k, (_, h, p) in changes.items()
                )
            )
            self.assertLessEqual(changes.keys(), checks["paired"]["changes"].keys())
