import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from normal_parts.aligned_types import AlignedTypes, codes, inputs
from normal_parts.patch_search import PatchSearch
from normal_parts.type_exchange import exchanges


def scenes(seed, n, wrong=False, count=4):
    rng = np.random.default_rng(seed)
    ims = []
    targets = []
    for j in range(n):
        im = rng.normal(50, 5, (320, 480)).clip(0, 255).astype("uint8")
        coords = []
        while len(coords) < count:
            p = rng.integers([38, 38], [442, 282])
            if not coords or cdist([p], coords).min() > 78:
                coords.append(p)
        first = 2 if not wrong else (1 if j % 2 else 3)
        labels = [0] * first + [1] * (count - first)
        for p, kind in zip(coords, rng.permutation(labels), strict=True):
            a = int(rng.integers(165, 240))
            cv.rectangle(im, p - 18, p + 18, a, 4)
            cv.drawMarker(
                im,
                tuple(p),
                a,
                cv.MARKER_CROSS if kind else cv.MARKER_TILTED_CROSS,
                21 if kind else 15,
                3,
            )
        ims.append(cv.cvtColor(im, cv.COLOR_GRAY2BGR))
        targets.append(coords)
    return np.stack(ims), np.stack(targets)


class AlignedTypeTests(unittest.TestCase):
    def test_features_use_all_four_reflections_and_quarter_turns(self):
        x = np.random.default_rng(42).integers(256, size=(2, 3, 48, 48), dtype=np.uint8)
        f = codes(x, 3)
        self.assertEqual(f.shape, (2, 3, 144))
        for i in range(4):
            for view in (x, x[..., ::-1]):
                np.testing.assert_array_equal(codes(np.rot90(view, i, (-2, -1)), 3), f)
        np.testing.assert_array_equal(codes(x[:, ::-1], 3), f[:, ::-1])
        np.testing.assert_array_equal(inputs(x, 3), inputs(x.reshape(-1, 48, 48), 3))
        self.assertEqual(inputs(x, 3).shape, (2, 3, 32, 32))

    def test_registered_tiles_skip_spare_and_preserve_full_set(self):
        net = AlignedTypes(2)
        net.template = np.zeros((48, 48), np.uint8)
        im = np.zeros((160, 160, 3), np.uint8)
        centers = np.array([[30, 30], [40, 100], [100, 100]])
        with patch.object(net, "decisions", return_value=np.array([True])) as decide:
            self.assertTrue(net.shortage(im, centers))
            tiles, count = decide.call_args.args
            self.assertEqual(count, 2)
            self.assertEqual(tiles.shape, (2, 48, 48))

    def test_uncertain_or_disputed_types_cannot_trigger_shortage(self):
        net = AlignedTypes(2)
        net.teacher = Mock(limit=2.0)
        net.limit = 0.6
        labels = np.zeros((4, 3), int)
        own = np.eye(2)[labels]
        other = own[..., ::-1].copy()
        other[0] = own[0]
        labels[1, 0] = 1
        net.teacher.identify.return_value = labels, np.array([3, 3, 0.5, 3])
        with patch.object(net, "measure", return_value=(own, other)):
            result = net.decisions(np.zeros((4, 3, 48, 48), np.uint8), 3)
        self.assertEqual(result.tolist(), [False, False, False, True])

    def test_confidence_change_alone_is_not_a_type_mismatch(self):
        net = AlignedTypes(2)
        net.teacher = Mock(limit=2.0)
        net.limit = 0.1
        net.teacher.identify.return_value = np.array([[0, 1]]), np.array([4.0])
        own = np.array([[[0.99, 0.01], [0.01, 0.99]]])
        context = np.array([[[0.55, 0.45], [0.45, 0.55]]])
        with patch.object(net, "measure", return_value=(own, context)):
            self.assertFalse(net.decisions(np.zeros((2, 48, 48), np.uint8), 2)[0])

    def test_matched_swaps_preserve_total_count_and_change_only_one_slot(self):
        rows = np.arange(12).reshape(3, 4)
        labels = rows % 2
        same, different = exchanges(rows, labels)
        source = rows.repeat(4, axis=0)
        for group in (same, different):
            self.assertEqual(group.shape, source.shape)
            self.assertTrue(((group != source).sum(1) == 1).all())
            self.assertTrue(((group // 4 != source // 4).sum(1) == 1).all())
        np.testing.assert_array_equal(same % 2, source % 2)
        self.assertTrue(((different % 2 != source % 2).sum(1) == 1).all())
        with self.assertRaises(ValueError):
            exchanges(rows, np.zeros_like(labels))

    def test_learn_inventory_from_square_markers_without_coordinates(self):
        for count in (4, 5):
            with self.subTest(count=count):
                train, _ = scenes(123, 100, count=count)
                validation, _ = scenes(124, 32, count=count)
                search = PatchSearch.learn(train)
                self.assertIsNotNone(search)
                self.assertEqual(search.count, count)
                for seed in (42, 7):
                    net = AlignedTypes.learn(search, train, validation, seed)
                    self.assertIsNotNone(net)
                    np.testing.assert_array_equal(
                        np.sort(net.teacher.expected), [2, count - 2]
                    )
                    for wrong in (False, True):
                        images, targets = scenes(125, 40, wrong, count)
                        for image, centers in zip(images, targets, strict=True):
                            points = search.locate(image)
                            distance = cdist(centers, points[:-1, :2])
                            self.assertLessEqual(
                                distance[linear_sum_assignment(distance)].max(), 5
                            )
                            self.assertEqual(net.shortage(image, points), wrong)
