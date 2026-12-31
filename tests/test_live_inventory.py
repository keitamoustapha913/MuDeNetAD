import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import live_inventory, live_inventory_check, live_layout, live_scene


class LiveInventory(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((24, 40, 3), np.uint8)
        self.mask = np.zeros(self.image.shape[:2], bool)
        self.mask[1, 2] = True
        self.model = live_inventory.Inventory(self.mask.shape, None, None, None, None)

    def test_only_healthy_splits_are_read(self):
        from pathlib import Path

        root = Path("unnamed")
        detector = Mock(radius=4)
        detector.locate.return_value = (
            np.array([[2, 3], [4, 5]]),
            np.array([0.5, 0.1]),
        )
        with (
            patch.object(
                live_layout, "load_normals", return_value=self.image[None]
            ) as load,
            patch.object(live_layout, "learn_landmarks", return_value=detector),
        ):
            _, rows = live_layout.prepare(root, 42)
        self.assertEqual(
            [call.args[0] for call in load.call_args_list],
            [root / "train/good", root / "validation/good"],
        )
        self.assertEqual(rows["val"].shape, (1, 2, 3))

    def test_no_self_transfer(self):
        with self.assertRaises(ValueError):
            live_inventory.learn(["same", "same"], 42)
        with self.assertRaises(ValueError):
            live_inventory.learn(["only"], 42)

    def test_fallbacks_stop_at_first_mask(self):
        self.model.conflict = Mock(return_value=np.zeros_like(self.mask))
        self.model.mobile = Mock(return_value=self.mask)
        self.model.material = Mock()
        self.assertIs(self.model.predict(self.image), self.mask)
        self.model.material.assert_not_called()
        self.model.layout = Mock()
        self.model.layout.predict.return_value = self.mask
        self.assertIs(self.model.predict(self.image), self.mask)
        self.model.conflict.assert_called_once()

    def test_single_uses_only_visible_landmarks(self):
        detector = Mock()
        detector.locate.return_value = (
            np.array([[1, 2], [4, 6], [9, 9]]),
            np.array([0.2, 0.9, 0.1]),
        )
        vacancy = Mock(threshold=0.5)
        memory = Mock(centers=np.array([[1, 2], [4, 6]]))
        center = Mock(return_value={"calibrated": np.array([[1.0, 2.0]])})
        layout = live_layout.Layout(
            detector,
            vacancy,
            memory,
            center,
            0.5,
            (np.zeros(self.mask.shape, int), []),
            [],
            None,
            {},
            None,
            None,
        )
        with patch.object(live_layout, "observe", return_value=(0.5, None, 0)):
            self.assertFalse(layout.predict(self.image).any())
        np.testing.assert_array_equal(center.call_args.args[0], [[[4, 6]]])
        with patch.object(
            live_layout.multi, "propose", return_value=[None, None, self.mask]
        ) as propose:
            vacancy.threshold = 1.0
            self.assertIs(layout.predict(self.image), self.mask)
            self.assertEqual(propose.call_args.args[-1].shape, (0, 2))
            vacancy.threshold = 0.1
            self.assertFalse(layout.predict(self.image).any())
            propose.assert_called_once()

    def test_whole_scene_guard(self):
        scorer = Mock(return_value=np.array([[1.0, -1.0, 0.0]]))
        model = live_scene.Scene(
            self.model, lambda im, mask: self.mask, ((0.0, 0.0, 0.1), scorer)
        )
        self.assertTrue(model.predict(self.image).all())
        self.mask[:12] = True
        self.assertIs(model.predict(self.image), self.mask)
        scorer.return_value = np.array([[1.0, 1.0, 1.0]])
        self.assertTrue(model.predict(self.image).all())

    def test_count_check_includes_empty_images(self):
        expected = {"p": {"good/000": (0, [[0, 0]])}}
        for samples in ({}, {"good/000": [0, 0, 1]}):
            with self.assertRaises(ValueError):
                live_inventory_check.compare({"p": samples}, expected)

    def test_wrong_grid(self):
        with self.assertRaises(ValueError):
            self.model.predict(self.image[1:])


class GridTests(unittest.TestCase):
    def test_grid_learns_only_on_recurring_lattice(self):
        with patch("normal_parts.live_grid.fragment.grid_loader", return_value=None):
            self.assertIsNone(live_scene.Grid.learn("unused", 42))

    def test_grid_keeps_prior_until_positive_occupancy(self):
        image = np.zeros((320, 640, 3), np.uint8)
        prior = np.zeros(image.shape[:2], bool)
        prior[1, 2] = True
        local = np.zeros((160, 320), np.uint8)
        model = live_scene.Grid((lambda im: [local],), None, None, None)
        self.assertIs(model.predict(image, prior), prior)
        local[3, 4] = 1
        result = model.predict(image, prior)
        self.assertEqual(result.sum(), 4)
        self.assertTrue(result[6:8, 8:10].all())
        self.assertTrue(prior[1, 2])
        with self.assertRaises(ValueError):
            model.predict(image, prior[1:])

    def test_scene_forwards_prior_when_grid_is_enabled(self):
        image = np.zeros((10, 20, 3), np.uint8)
        model = live_inventory.Inventory(image.shape[:2], None, None, None, None)
        grid = Mock()
        prior = np.ones(image.shape[:2], bool)
        scene = live_scene.Scene(model, lambda im, mask: prior, None, grid)
        self.assertIs(scene.predict(image), grid.predict.return_value)
        self.assertIs(grid.predict.call_args.args[1], prior)
