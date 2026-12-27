import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.slot_surface import SlotSurface, choose
from normal_parts.slot_surface_results import replay


class SlotSurfaceTest(unittest.TestCase):
    def test_components_required(self):
        images = np.zeros((8, 32, 32, 3), np.uint8)
        self.assertIsNone(SlotSurface.learn(images, images, 42))

    def test_missing_and_extra(self):
        model = Mock()
        model.atlas.count = 2
        stage = SlotSurface(model, None, 50, 100)
        for masses in ([5, 100], [100, 200]):
            x = np.array(masses)[:, None]
            with patch(
                "normal_parts.slot_surface.measurements", return_value=(x, None, None)
            ):
                self.assertEqual(stage.options(None), {})
        model.masks.assert_not_called()

    def test_empty_neural_prediction(self):
        self.assertIsNone(choose({"straight": 50, "neural": 0}, 5))
        self.assertEqual(
            choose({"straight": 50, "neural": 0}, 0, "straight"), "straight"
        )

    def test_replay_and_inference(self):
        prior = np.ones((5, 5), bool)
        mask = np.eye(5, dtype=bool)
        stage = SlotSurface(None, None, 0, 1)
        with patch.object(stage, "options", return_value={"neural": mask}):
            pred = stage.predict(None, prior)
        rows = {"demo": {"photo": [5, 5, 25]}}
        data = {"demo": {"images": {"photo": [5, {"neural": [5, 5]}]}}}
        self.assertEqual(
            replay(rows, data, "replace")["demo"]["photo"], [5, 5, int(pred.sum())]
        )
        self.assertEqual(replay(rows, data, "neural"), rows)
        data["demo"]["images"]["photo"][0] = 8
        with self.assertRaises(ValueError):
            replay(rows, data, "replace")
