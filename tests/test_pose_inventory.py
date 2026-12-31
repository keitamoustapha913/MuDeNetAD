import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import pose_inventory as pi
from normal_parts.pose_inventory_results import compare


class TestPoseInventory(unittest.TestCase):
    def setUp(self):
        self.sizes = np.array([100.0, 150.0])

    def test_pseudo_labels_include_reversed_and_skip_uncertain(self):
        rows = np.array(
            [
                [size, 18, x, y, 0, t]
                for size, x, y in [(100, 90, 80), (150, 150, 180)]
                for t in (64, 76, 88)
            ]
        )
        origins = np.array([[40, 80], [225, 180], [40, 95], [20, 260]])
        axes = np.array([[1, 0], [-1, 0], [1, 0], [1, 0]])
        p = np.zeros((4, 17, 60), "B")
        x, y = pi.examples([rows], [(origins, axes, p)], self.sizes)
        self.assertEqual(y.tolist(), [1, 2, 0])
        self.assertEqual(x.shape, (3, 1, 17, 60))

    def test_learn_normal_poses(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        x = torch.zeros(3, 1, 17, 60)
        x[1, :, 6:11, 4:37] = 1
        x[2, :, 6:11, 4:53] = 1
        state = torch.get_rng_state()
        net = pi.fit(x, torch.arange(3), 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(net(x * 0.9).argmax(1).tolist(), [0, 1, 2])

    def test_suppress_intersections_and_repeated_segments(self):
        def net(_):
            return torch.tensor([[0, 6, 1], [0, 5, 1], [0, 4, 1], [0, 3, 1]])

        view = (
            np.array([[0, 50], [55, 50], [95, 0], [0, 95]]),
            np.array([[1, 0], [1, 0], [0, 1], [1, 0]]),
            np.zeros((4, 17, 60), "B"),
        )
        result = pi.detect(view, net, self.sizes, 20)
        self.assertEqual([q[1] for q in result], [6.0, 3.0])
        self.assertEqual(len(pi.detect(view, net, self.sizes, 20, centers=True)), 3)

    def test_variable_pose_mask_selects_duplicate_family(self):
        reference = np.zeros((2, 17, 60), "f")
        reference[:, 6:11, 4:37] = 220
        reference[1, 6:11, 37:53] = 220
        poses = [
            [(k, 0, np.array(o), np.array(a), None) for k in (0, 1)]
            for o, a in [([30, 40], [1, 0]), ([30, 90], [1, 0]), ([180, 40], [0, 1])]
        ]
        m = pi.duplicate(poses, [0, 1, 0], (200, 230), self.sizes, reference)
        self.assertTrue(m[40, 70] and m[120, 180])
        self.assertFalse(m[90, 70])
        self.assertIsNone(
            pi.duplicate(poses, [1, 1, 1], m.shape, self.sizes, reference)
        )

    def test_rotated_search_and_blank_input(self):
        ref = np.zeros((2, 17, 60), "f")
        ref[:, 6:11, 4:37] = 220
        ref[1, 6:11, 37:53] = 220
        t = pi.templates_for(ref, self.sizes)
        region = np.array([[20, 20], [260, 20], [260, 260], [20, 260]])
        im = np.zeros((280, 280, 3), "B")
        self.assertEqual(len(pi.observe(im, self.sizes, t, region)[0]), 0)
        cv.rectangle(im, (130, 90), (150, 190), (220, 220, 220), -1)
        hits = pi.search(im, self.sizes, t, region, step=90)
        self.assertLess(np.linalg.norm(hits[0, 2:4] - 140), 10)
        self.assertAlmostEqual(abs(np.sin(hits[0, 4])), 1)

    def test_expand_only_plausible_single_part_masks(self):
        for size in (0, 1, 2, 3, 7, 8, 90):
            run = {
                "limits": [0, 0],
                "texture": 0.2,
                "images": {"a": [None, None, None, [10, 7, 8]]},
            }
            previous = [0, size]
            options = compare({"a": (10, [previous])}, {"7": run}, 7)["a"][1]
            self.assertEqual(options[-1], [7, 8] if size in (2, 3, 7) else previous)

    def test_audit_controls(self):
        base = {"a": (10, [[2, 4]])}
        row = [10, 8, 9]
        run = {
            "limits": [0, 1],
            "texture": 0.3,
            "images": {"a": [None, row, row, [10, 7, 9]]},
        }
        self.assertEqual(
            compare(base, {"42": run}, 42)["a"][1],
            [[2, 4], [2, 4], [8, 9], [8, 9], [7, 9], [7, 9]],
        )
        for options in [
            [row, None, row, None],
            [row] * 3,
            [[10, 11, 9]] * 4,
            [[9, 8, 9]] * 4,
        ]:
            run["images"]["a"] = options
            with self.assertRaises(ValueError):
                compare(base, {"42": run}, 42)

    def test_repeated_lengths_are_one_class_with_multiple_locations(self):
        rows = np.array(
            [
                [size, 18, x, y, 0, t]
                for size, x, y in [(100, 90, 80), (100, 90, 180), (150, 150, 280)]
                for t in (64, 76, 88)
            ]
        )
        origins = np.array([[40, 80], [40, 180], [75, 280], [20, 380]])
        axes = np.tile([1, 0], (4, 1))
        patches = np.zeros((4, 17, 60), "B")
        views = [(origins, axes, patches)]
        self.assertIsNone(pi.examples([rows], views, self.sizes))
        _, y = pi.examples([rows], views, self.sizes, inventory=(0, 0, 1))
        self.assertEqual(y.tolist(), [1, 1, 2, 0])

    def test_four_distinct_poses_can_exceed_historical_cap(self):
        view = (
            np.array([[10, y] for y in range(0, 200, 50)]),
            np.tile([1, 0], (4, 1)),
            np.zeros((4, 17, 60), "B"),
        )

        def net(_):
            return torch.tensor([[0, 1]] * 4)

        self.assertEqual(len(pi.detect(view, net, np.array([100]), 20, limit=5)), 4)
