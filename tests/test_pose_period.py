import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import pose_period as model
from normal_parts import pose_period_results as audit


class PeriodTests(unittest.TestCase):
    def test_wave_from_stripes(self):
        x = 120 + 100 * np.cos(np.arange(260) * np.pi / 2)
        image = np.broadcast_to(x[None, :, None], (30, 260, 3)).astype("uint8")
        q = (0, None, np.array([0, 15]), np.array([1, 0]), None)
        obs = {s: [q] for s in model.SEEDS}
        self.assertEqual(model.wavelength([image], [obs], [257]), 4)

    def test_peak_and_reversal(self):
        z = -np.abs(np.arange(301) - 138)
        z[5] = 100
        pulse = model.pulse((None, None, None, z))
        self.assertEqual(len(pulse), 121)
        self.assertEqual(pulse.argmax(), 60)
        x = torch.arange(41)
        torch.testing.assert_close(model.encode(x), model.encode(x.flip(0)))

    def test_inspector(self):
        params = (np.array([100, 150]), None, 10, 4, {})
        image = np.zeros((60, 60, 3), np.uint8)
        masks = {s: ("peak", "aligned", "both") for s in model.SEEDS}
        with (
            patch.object(model, "learn", return_value=(lambda x: {}, params)),
            patch.object(model, "propose", return_value=({}, masks)),
        ):
            predict = model.inspector(None, 42)
            previous = np.zeros(image.shape[:2], bool)
            self.assertEqual(predict(image, previous), "aligned")
            previous.flat[:100] = True
            self.assertIs(predict(image, previous), previous)
            previous[:] = True
            self.assertEqual(predict(image, previous), "both")
            masks[7] = masks[7][:2]
            self.assertIs(predict(image, previous), previous)
            del masks[7]
            previous[:] = False
            self.assertIs(predict(image, previous), previous)

    def test_replay(self):
        scores = {s: [5, 1] for s in ("42", "7")}
        masks = {s: [[10, 1, 2], [10, 3, 4], [10, 6, 8]] for s in scores}
        original = {"test": {"x": [scores, {}]}}
        rec = {
            "limits": dict.fromkeys(scores, 4),
            "span": 10,
            "wave": 4,
            "sizes": [100, 150],
            "test": {"x": [scores, masks]},
        }

        def replay(area):
            prev = {"x": (10, [[0, area], [0, 9]])}
            with patch.object(audit.trace, "compare", return_value=prev):
                return audit.compare(prev, original, None, rec, 42)["x"][1]

        self.assertEqual(replay(0)[2], [3, 4])
        self.assertEqual(replay(1)[2], [0, 9])
        self.assertEqual(replay(99)[-1], [3, 4])
        self.assertEqual(replay(2500)[-1], [0, 9])
        self.assertEqual(replay(2501)[-1], [6, 8])
        del masks["7"]
        with self.assertRaises(ValueError):
            replay(0)
        scores["7"] = [4, 1]
        self.assertEqual(replay(0)[-1], [0, 9])
