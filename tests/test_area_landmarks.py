import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.area_check import tracking
from normal_parts.area_landmarks import (
    AreaNet,
    Proposal,
    candidates,
    interiors,
    separate,
)


class AreaTests(unittest.TestCase):
    def test_repeated_interiors_reject_a_connected_plateau(self):
        masks = np.zeros((10, 48, 96), np.uint8)
        for i, mask in enumerate(masks):
            for x in (20, 72):
                cv.circle(mask, (x, 20 + i % 2 * 4), 9, 1, -1)
        rows = np.stack([interiors(m) for m in masks])
        self.assertEqual([k for _, k in candidates(masks, rows)], [2])
        masks[0, 10:31, 20:73] = 1
        self.assertFalse(separate(masks[0], rows[0, :2]))
        self.assertFalse(interiors(np.ones_like(masks[0])).any())

    def test_fit_and_restore_coordinates(self):
        torch.set_num_threads(1)
        direction = np.eye(10, dtype="f")[0]
        proposal = Proposal(np.zeros(10), np.ones(10), direction, 0.8, 2)
        image = np.zeros((96, 192, 3), np.uint8)
        for x in (48, 144):
            cv.circle(image, (x, 48), 16, (255, 0, 0), -1)
        images = (
            np.repeat(cv.resize(image, (96, 48))[None], 8, axis=0).astype("f") / 255
        )
        rows = np.zeros((8, 21, 3))
        self.assertIsNone(AreaNet.fit(images, rows, proposal, 42, steps=1))
        rows[:, :2] = [[24, 24, 8], [72, 24, 8]]
        net = AreaNet.fit(images, rows, proposal, 42, steps=1)
        points, values = net.locate(image, linear=True)
        np.testing.assert_allclose(np.sort(points[:2, 0]), [48, 144], atol=2)
        self.assertTrue(np.isneginf(values[2]))
        self.assertEqual(net.locate(image)[0].shape, (3, 2))

    def test_tracking_follows_movement_after_matching_and_constant_offset(self):
        targets = np.array([[[0, y], [100, 20 - y]] for y in range(5)])
        result = tracking(targets[:, ::-1] + [3, 5], targets)
        self.assertEqual(result["offset_corrected_y_mae"], [0, 0])
        self.assertGreater(min(result["fixed_y_mae"]), 0)
        self.assertIsNone(tracking(targets[:, :1], targets))

    def test_texture_positions_iterate_from_common_slots(self):
        from normal_parts.landmark_targets import refine_targets

        images = np.full((20, 96, 96, 3), 200, np.uint8)
        rows = np.zeros((20, 3, 3))
        for i, image in enumerate(images):
            v = 2 * (i % 3 - 1)
            for x in (24, 72):
                cv.circle(image, (x, 48 + v), 4, (10, 10, 10), -1)
            shift = 6 if i % 2 else -6
            rows[i, :2] = [[24, 48 + shift, 9], [72, 48 - shift, 9]][
                :: 1 if i % 2 else -1
            ]
        new = refine_targets(images, rows, 2, (96, 96))
        self.assertIsNot(new, rows)
        np.testing.assert_allclose(
            new[:, :2, 1] + 0.5,
            np.repeat((46 + np.arange(20) % 3 * 2)[:, None], 2, axis=1),
            atol=0.2,
        )
        self.assertIs(refine_targets(images * 0, rows, 2, (96, 96)), rows)
        images[:] = images[0]
        self.assertIs(refine_targets(images, rows, 2, (96, 96)), rows)

    def test_assignment_handles_same_count_in_wrong_places(self):
        from normal_parts.landmark_inventory import LandmarkInventory

        centers = np.array([[10.0, 10.0], [60.0, 60.0]])
        alarm = LandmarkInventory(
            None, 1.0, centers, np.array([15.0, 15.0]), 10.0, True
        )
        peaks = np.array([[10.0, 10.0], [60.0, 60.0], [15.0, 10.0]])
        self.assertEqual(alarm.violations(peaks, np.array([2, 2, 0])), ([], []))
        missing, extra = alarm.violations(peaks, np.array([2, 0, 2]))
        np.testing.assert_array_equal(missing, centers[1:])
        np.testing.assert_array_equal(extra, peaks[2:])
        missing, extra = alarm.violations(peaks, np.zeros(3))
        np.testing.assert_array_equal(missing, centers)
        self.assertEqual(extra, [])
        alarm.fixed = False
        self.assertEqual(alarm.violations(peaks, np.zeros(3)), ([], []))

    def test_learn_inventory_rejects_unreliable_strengths(self):
        from normal_parts.landmark_inventory import LandmarkInventory

        class Model:
            count = 2

            def locate(self, im):
                return np.array([[8, 8], [40, 40], [15, 15]]), np.array(
                    [4.0, 3.0, im[0, 0, 0]]
                )

        normal = np.zeros((10, 48, 48, 3), np.uint8)
        model = Model()
        inventory = LandmarkInventory.learn(model, normal)
        self.assertTrue(inventory.fixed)
        self.assertEqual(inventory.threshold, 1.5)
        self.assertFalse(inventory.predict(normal[0])[0].any())
        self.assertIsNone(LandmarkInventory.learn(model, normal + 3))

    def test_overlap_in_one_direction_does_not_make_slots_interchangeable(self):
        from normal_parts.landmark_inventory import LandmarkInventory

        class Model:
            count = 2

            def locate(self, im):
                y = 10 + 40 * int(im[0, 0, 0])
                return np.array([[10, y], [40, y], [0, 0]]), np.array([4.0, 3.0, 0.0])

        normal = np.zeros((12, 64, 64, 3), np.uint8)
        normal[::2] = 1
        inventory = LandmarkInventory.learn(Model(), normal)
        self.assertFalse(inventory.separated)
        self.assertEqual(inventory.agreement, 1)
        self.assertTrue(inventory.fixed)
