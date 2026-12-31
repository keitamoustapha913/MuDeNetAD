import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.live_scene import Scene
from normal_parts.scene_orientation import SceneOrientation, directions
from normal_parts.scene_orientation_check import check


class OrientationTests(unittest.TestCase):
    def setUp(self):
        image = np.full((48, 80, 3), 60, "B")
        image[4:21, 10:38] = (120, 80, 160)
        image[30:44, 65:73] = (40, 100, 30)
        self.image = image
        self.model = SceneOrientation.fit([image, image + 2, image - 2])

    def test_return_every_quarter_turn_to_training_frame(self):
        for image in (self.image, self.image[:, :48], np.rot90(self.image)):
            model = SceneOrientation.fit([image, image + 1])
            for k in range(4):
                aligned, turns = model.align(np.rot90(image, k))
                self.assertEqual((turns + k) % 4, 0)
                np.testing.assert_array_equal(aligned, image)

    def test_cost_correction_does_not_change_photometry(self):
        darker = self.image // 2
        aligned, turns = self.model.align(np.rot90(darker, 2))
        self.assertEqual(turns, 2)
        np.testing.assert_array_equal(aligned, darker)

    def test_inputs_before_lighting_and_inverse_after_last_check(self):
        expected = np.zeros(self.image.shape[:2], bool)
        expected[5, 15] = True
        inventory = Mock()
        inventory.predict.return_value = np.zeros_like(expected)
        lighting = Mock(side_effect=lambda im: im)
        composition = Mock()
        composition.predict.return_value = expected
        scene = Scene(
            inventory,
            lambda image, mask: mask,
            None,
            lighting=lighting,
            composition=composition,
            orientation=self.model,
        )
        for k in range(4):
            observed = scene.predict(np.rot90(self.image, k))
            for call in (lighting, inventory.predict, composition.predict):
                np.testing.assert_array_equal(call.call_args.args[0], self.image)
            np.testing.assert_array_equal(observed, np.rot90(expected, k))

    def test_zero_and_ambiguous_frames(self):
        blank = np.zeros_like(self.image)
        model = SceneOrientation.fit([blank, blank])
        self.assertEqual(model.align(blank)[1], 0)
        self.assertIsNone(SceneOrientation.fit([blank]))
        with self.assertRaises(ValueError):
            directions((80, 80), (32, 64))

    def test_audit_checks_recovered_pixels_and_all_directions(self):
        with patch(
            "normal_parts.scene_orientation_check.read", return_value=self.image
        ):
            result = check(self.model, ["example"])
        self.assertEqual(result["photos"], 1)
        self.assertEqual(result["incorrect"]["aligned"], [0] * 4)
        self.assertEqual(result["thumbnail_exposure_errors"], [0, 0])
        with self.assertRaises(ValueError):
            check(self.model, [])
