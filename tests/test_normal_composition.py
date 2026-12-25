import json
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from localization_metrics import histograms
from normal_parts.__main__ import image_metrics
from normal_parts.layout import Anchors, cells, partitions
from normal_parts.linked import LinkedLayout, modes, supports
from normal_parts.occupancy import Occupancy, RepeatedLayout
from normal_parts.partition import indices
from normal_parts.repeated import Extension, profile, trace_tip


class CompositionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_reserved_and_development_are_complements(self):
        for count in (12, 21):
            dev = indices(count, "development")
            other = indices(count, "reserved")
            self.assertEqual(len(dev), count // 2)
            np.testing.assert_array_equal(
                np.sort(np.r_[dev, other]), indices(count, "all")
            )
            np.testing.assert_array_equal(indices(count, "reserved"), other)
        with self.assertRaises(ValueError):
            indices(6, "unknown")

    def test_all_positive_ranking_is_undefined(self):
        mask = np.ones((32, 32), bool)
        row = image_metrics(histograms(np.full(mask.shape, 255, np.uint8), mask), mask)
        self.assertIsNone(row["pixel_auroc"])
        self.assertIsNone(row["aupro_30"])
        json.dumps(row, allow_nan=False)

    def test_vertical_grid_restores_pixel_coordinates(self):
        images = np.zeros((3, 60, 40, 3), np.uint8)
        images[:, 15, 11, 0] = 255
        axes = np.array([4, 20, 36]), np.array([3, 19, 35, 51])
        with (
            patch("normal_parts.occupancy.LocalSupport.learn"),
            patch.object(Occupancy, "learn"),
            patch.object(Anchors, "mask", lambda _, im: im[:, :, 0]),
        ):
            model = RepeatedLayout.learn(images, Anchors(0, 0, 1), axes, 42)
        np.testing.assert_array_equal(model.axes[0], axes[1])
        np.testing.assert_array_equal(model.axes[1], [3, 19, 35])
        self.assertEqual(model.boxes, cells(axes))
        model._predict = lambda im, relations: (im[:, :, 0], [relations])
        score, events = model.predict(images[0], relations=False)
        np.testing.assert_array_equal(score, images[0, :, :, 0])
        self.assertEqual(events, [False])

    def test_missing_shared_boundary_in_both_directions(self):
        from normal_parts.boundary import BoundaryNet

        axes = np.array([10, 70, 130]), np.array([10, 70, 130])
        frame = np.full((141, 141, 3), 25, np.uint8)
        for pos in axes[0]:
            frame[pos - 2 : pos + 3] = 160
            frame[:, pos - 2 : pos + 3] = 160
        normals = np.stack([np.roll(frame, j, 1) for j in range(-3, 4)])
        model = BoundaryNet.learn(normals, axes, 42)
        model.calibrate(normals, axes)
        self.assertFalse(model.predict(frame, axes).any())
        for axis in (0, 1):
            damaged = frame.copy()
            damaged[13:68, 68:73] = 25
            score = model.predict(np.swapaxes(damaged, 0, axis), axes)
            expected = np.swapaxes(score, 0, axis)
            self.assertTrue((expected[20:60, 70] > 0.6).all())
            self.assertFalse(expected[90:, :].any())
            self.assertFalse(expected[:, 90:].any())

    def test_surface_growth_is_local_and_requires_a_peak(self):
        from normal_parts.discontinuity import SurfaceNet

        model = SurfaceNet()
        image = np.zeros((64, 64, 3), np.uint8)
        logits = np.ones((32, 32), np.float32)
        model.raw = lambda _: logits
        model.limit = 2.0
        self.assertFalse(model.predict(image).any())
        logits[15, 15] = 3
        score = model.predict(image)
        self.assertEqual(score.shape, image.shape[:2])
        self.assertEqual(score[30, 30], 1)
        self.assertEqual(score[0, 0], 0)

    def test_no_colour_evidence(self):
        self.assertIsNone(Anchors.learn(np.zeros((4, 48, 48, 3), np.uint8)))

    def test_partition_requires_one_center_per_cell(self):
        images = np.zeros((6, 120, 180, 3), np.uint8)
        images[:, :, [10, 85, 165]] = 255
        images[:, [8, 60, 112]] = 255
        centers = np.array([[30, 25], [125, 25], [40, 85], [130, 85]])
        self.assertEqual(len(cells(partitions(images, centers))), 4)
        self.assertIsNone(partitions(images, centers[:-1]))

    def test_dark_and_equal_luminance_dividers(self):
        from normal_parts.boundary import BoundaryNet
        from normal_parts.layout import refine_axes

        centers = np.array([[40, 40], [100, 40], [40, 100], [100, 100]])
        for color in ((25, 25, 25), (245, 90, 158)):
            frame = np.full((141, 141, 3), 128, np.uint8)
            for pos in (10, 70, 130):
                frame[pos - 2 : pos + 3] = color
                frame[:, pos - 2 : pos + 3] = color
            if color[0] != color[1]:
                self.assertEqual(np.ptp(cv.cvtColor(frame, cv.COLOR_BGR2GRAY)), 0)
            normals = np.stack([np.roll(frame, j, 1) for j in range(-2, 3)])
            axes = partitions(normals, centers)
            self.assertIsNotNone(axes)
            aligned = refine_axes(np.roll(frame, 3, 1), axes)
            np.testing.assert_array_equal(aligned[0], [13, 73, 133])
            model = BoundaryNet.learn(normals, axes, 42)
            model.calibrate(normals, axes)
            self.assertFalse(model.predict(frame, axes).any())
            damaged = frame.copy()
            damaged[13:68, 68:73] = 128
            score = model.predict(damaged, axes)
            self.assertTrue((score[20:60, 70] > 0.6).all())
            self.assertFalse(score[90:, :].any())

    def test_inventory_transfer(self):
        obs = np.tile(np.float32([200, 200, 1]), (16, 6, 1))
        model = Occupancy.learn(obs, 42)
        obs[0, 0] = 0
        obs[0, 1] = [400, 200, 2]
        labels = model(torch.tensor(obs[:1])).argmax(-1)
        self.assertEqual(labels.tolist(), [[1, 2, 0, 0, 0, 0]])

    def test_shared_size_excludes_visible_slot_from_target(self):
        from normal_parts.shared_size import other_mean

        x = torch.tensor([[2.0, 4.0, 6.0]])
        torch.testing.assert_close(other_mean(x), torch.tensor([[5.0, 4.0, 3.0]]))
        x[0, 0] += 10
        self.assertEqual(other_mean(x)[0, 0].item(), 5.0)

    def test_shared_size_learns_count_without_assuming_view_order(self):
        from normal_parts.shared_size import SharedSize

        for count in range(1, 6):
            rng = np.random.default_rng(143)
            # Periodic order would put different states in alternating folds.
            ids = np.arange(96) % count
            areas = (50 + 12 * ids[:, None] + rng.normal(size=(len(ids), 3))) ** 2
            net = SharedSize.learn(areas, 42)
            self.assertEqual(net.count, count)
            labels = net.identify(areas)
            self.assertTrue((labels == labels[:, :1]).all())
            self.assertEqual(len(np.unique(labels)), count)
            measured = np.broadcast_to((130 + ids * 8)[:, None], areas.shape)
            expected = 130 + np.arange(count) * 8
            np.testing.assert_array_equal(net.prototypes(areas, measured), expected)
            if count > 1:
                self.assertEqual(len(modes(measured.ravel())), 1)

    def test_shared_size_recovers_close_variants_from_same_measurements(self):
        from normal_parts.shared_size import SharedSize

        for count in range(1, 6):
            ids = np.arange(96) % count
            noise = np.random.default_rng(143).normal(0, 0.35, (96, 3))
            lengths = 130 + 8 * ids[:, None] + noise
            self.assertEqual(len(modes(lengths.ravel())), 1)
            for seed in (42, 7):
                net = SharedSize.learn(lengths**2, seed)
                self.assertEqual(net.count, count)
                labels = net.identify(lengths**2)
                for variant in range(count):
                    self.assertEqual(np.unique(labels[ids == variant]).size, 1)

    def test_shared_size_rejects_independent_and_unobserved_pairs(self):
        from normal_parts.shared_size import SharedSize, sizes

        # The same two marginal distributions with all combinations equally likely.
        areas = np.tile(
            np.array([[40, 40], [40, 65], [65, 40], [65, 65]]) ** 2, (24, 1)
        )
        self.assertEqual(SharedSize.learn(areas, 42).count, 1)
        self.assertIsNone(SharedSize.learn(areas[:2], 42))
        mask = np.zeros((60, 120), bool)
        mask[10:20, 10:20] = True
        centers = np.array([[90, 15], [15, 15]])
        self.assertIsNone(sizes(mask, 1, centers))
        mask[10:20, 80:100] = True
        np.testing.assert_array_equal(sizes(mask, 1, centers), [200, 100])

    def test_support_geometry_and_color_coding(self):
        im = np.zeros((120, 320, 3), np.uint8)
        im[20:100, 20:80] = 180
        im[20:100, 230:290] = 180
        boxes = supports(im, 40, 8)
        self.assertEqual(boxes.shape, (2, 5))
        model = LinkedLayout()
        model.heights = modes([79, 80, 81, 109, 110, 111])
        model.colors = np.array([[200, 0, 0], [0, 200, 0]])
        self.assertEqual(
            model.codes(boxes, np.array([0, 199, 0])).argmax(1).tolist(), [0, 0, 1]
        )

    def test_discover_spatial_relationship_from_synthetic_images(self):
        """Switch the informative patch and its relationship to the other view."""
        from normal_parts.position import PositionNet, probes

        def synthetic(seed, location, sign):
            rng = np.random.default_rng(seed)

            def sample(n, wrong):
                result = []
                for _ in range(n):
                    image = np.zeros((120, 220, 3), np.uint8)
                    boxes = np.array([[60, 60, 40, 40, 0], [160, 60, 40, 40, 0]])
                    y = rng.choice([-18, -12, 12, 18])
                    for j, d in enumerate([1, -1]):
                        for x, offset in [
                            (location, [y, sign * y * (-1 if wrong else 1)][j]),
                            (-location, rng.integers(-20, 21)),
                        ]:
                            col = boxes[j, 0] + x * d
                            row = boxes[j, 1] + offset
                            image[row - 2 : row + 3, col - 6 : col + 7, 2] = 200
                    result.append(probes(image, boxes, 40, 50))
                return np.stack(result)

            train = sample(240, False)
            net = PositionNet.learn(train, seed)
            i = net.index
            net.calibrate(sample(40, False)[:, :, i])
            alarms = [
                sum(net.score(p) > net.limit for p in sample(100, wrong)[:, :, i])
                for wrong in [False, True]
            ]
            self.assertEqual(alarms, [0, 100])
            self.assertLess(abs(i * 2 - 40 + 3.5 - location), 7)

        for seed in [42, 7]:
            for loc in [-20, 20]:
                for sign in [1, -1]:
                    with self.subTest(seed=seed, location=loc, sign=sign):
                        synthetic(seed, loc, sign)

    def test_masked_spatial_search_learns_opposite_motion(self):
        from normal_parts.position import PositionNet

        rng = np.random.default_rng(42)
        samples = rng.normal(0, 20, (320, 2, 7))
        samples[:, :, 0] = [4, 8]
        samples[:, :, 2] = np.nan
        samples[:, 1, 5] = 3 - samples[:, 0, 5]
        model = PositionNet.learn(samples, 42)
        self.assertEqual(model.index, 5)
        model.calibrate([np.array([6.0, -3.0]), np.array([np.nan, 8.0])])
        self.assertLessEqual(model.score(np.array([18.0, -15.0])), model.limit)
        self.assertGreater(model.score(np.array([18.0, 18.0])), model.limit)
        self.assertEqual(model.score(np.array([np.nan, 18.0])), 0)

    def test_spatial_search_rejects_constant_views(self):
        from normal_parts.position import PositionNet

        model = PositionNet.learn(np.ones((20, 2, 4)), 7)
        self.assertIsNone(model.model)

    def test_local_probe_matches_full_search_on_translated_views(self):
        from normal_parts.position import probes

        image = np.zeros((120, 220, 3), np.uint8)
        boxes = np.array([[60, 45, 40, 40, 0], [150, 70, 40, 40, 0]])
        image[48:53, 68:95, 1] = 180
        image[65:70, 115:142, 2] = 180
        features = probes(image, boxes, 40, 50)
        valid = np.flatnonzero(np.isfinite(features).all(0))
        self.assertGreater(len(valid), 0)
        index = valid[len(valid) // 2]
        np.testing.assert_array_equal(features[:, index], [5, -3])
        np.testing.assert_array_equal(
            probes(image, boxes, 40, 50, index)[:, 0], features[:, index]
        )

    def test_stable_regions_discover_unequal_spacing_and_gaps(self):
        from normal_parts.consensus import Consensus

        rng = np.random.default_rng(42)
        masks = np.zeros((100, 121, 121), bool)
        for y in (20, 42, 69, 92):
            masks[:, y - 8 : y + 9, 60:85] = True
            for z in masks:
                z[y - 6 : y + 7, rng.integers(40, 55) : 60] = True
        model = Consensus.learn(masks)
        self.assertEqual(len(model.cores), 4)
        self.assertEqual([y + h // 2 for x, y, w, h in model.regions], [20, 42, 69, 92])
        np.testing.assert_array_equal(
            model.shift(np.roll(masks[0], (3, -5), axis=(0, 1))), [-5, 3]
        )
        split = masks[0].copy()
        split[40:63] = False
        self.assertGreater(model.gap(split), model.gap_limit)
        self.assertIsNone(Consensus.learn(np.zeros_like(masks)))

    def test_consensus_handles_columns_and_two_dimensional_groups(self):
        from normal_parts.consensus import Consensus

        masks = np.zeros((8, 80, 100), bool)
        masks[:, 10:24, 10:30] = True
        masks[:, 10:24, 65:85] = True
        row = Consensus.learn(masks)
        self.assertEqual(row.regions, [(10, 10, 20, 14), (65, 10, 20, 14)])
        self.assertEqual(row.gap_limit, 35)
        masks[:, 50:64, :] = masks[:, 10:24, :]
        grid = Consensus.learn(masks)
        self.assertCountEqual(
            grid.regions, [(x, y, 20, 14) for x in (10, 65) for y in (10, 50)]
        )
        self.assertEqual(grid.gap_limit, 0)

    def test_missing_region_projects_only_the_absent_part(self):
        from normal_parts.consensus import Consensus

        normal = np.zeros((80, 80), bool)
        normal[10:30, 30:54] = True
        normal[48:68, 30:54] = True
        model = Consensus.learn(np.stack([normal] * 5))
        mask = normal.copy()
        mask[:35] = False
        score = np.zeros((100, 100), "f")
        observation = (model, mask, np.float32([[1, 0, 10], [0, 1, 7]]), None)
        events = LinkedLayout().local(
            [observation], np.array([[50, 47, 50, 80, 0]]), score
        )
        self.assertEqual(events, ["local_appearance"])
        self.assertTrue(score[27, 52])
        self.assertFalse(score[65, 52])

    def test_aligned_parts_project_damage_and_recover_clipped_support(self):
        from normal_parts.consensus import AlignedParts

        image = np.zeros((120, 220, 3), np.uint8)
        for x in (60, 160):
            for y in (44, 60, 76):
                image[y - 6 : y + 7, x - 11 : x + 12, 2] = 255
        lut = np.zeros(32**3, bool)
        lut[31] = True
        boxes = np.array([[60.0, 60, 40, 52, 0], [160, 60, 40, 52, 0]])
        model = AlignedParts.learn(
            [image] * 8, np.repeat(boxes[None], 8, axis=0), np.array([52.0]), 40, lut
        )
        model.calibrate([(image, boxes)])
        self.assertEqual(len(model.models[0].cores), 3)
        score = np.zeros(image.shape[:2], "f")
        self.assertFalse(model.damage(model.observe(image, boxes.copy()), score))
        partial = boxes.copy()
        partial[1, 0] += 4
        partial[1, 2] -= 8
        damaged = image.copy()
        damaged[57:63, 158:162] = 0
        self.assertTrue(model.damage(model.observe(damaged, partial), score))
        np.testing.assert_array_equal(partial, boxes)
        self.assertGreater(score[60, 160], 0.5)
        self.assertFalse(score[:, :100].any())

    def test_conditional_paths_preserve_separate_alternatives(self):
        from normal_parts.position import PathNet, relative_path

        boxes = np.array([[10, 40, 20, 50, 0], [90, 40, 20, 50, 0]])
        offsets = np.tile([[-12, -12], [12, 12]], (12, 1))
        masks = []
        for delta in offsets[:, 0]:
            mask = np.zeros((80, 60), bool)
            mask[39 + delta : 42 + delta] = True
            mask[:, 28:31] = False
            masks.append(mask)
            np.testing.assert_allclose(relative_path(mask, boxes), delta)
        model = PathNet.learn(
            np.repeat(boxes[None], len(masks), 0), offsets, masks, 20, 42
        )
        score = np.zeros((80, 100), "f")
        model.localize(score, (20, 80), boxes, np.array([-12, 12]), 4)
        self.assertTrue((score[[28, 52], 20:80] > 0.5).all())
        self.assertFalse(score[40].any())
        self.assertFalse(score[:, :20].any())
        self.assertFalse(score[:, 80:].any())

    def test_empty_connections_provide_no_path_supervision(self):
        from normal_parts.position import PathNet

        boxes = np.array([[[10, 40, 20, 50, 0], [90, 40, 20, 50, 0]]])
        self.assertIsNone(
            PathNet.learn(boxes, np.zeros((1, 2)), [np.zeros((80, 60), bool)], 20, 42)
        )

    def test_normal_extension_model(self):
        mask = np.zeros((100, 150), np.uint8)
        mask[45:56, 25:76] = 1
        u = np.array([1.0, 0.0])
        row = np.array([50, 50, 1, 0, 561, 4, 15])
        features = profile(mask, row, u)
        model = Extension.learn([(features, 2.0)] * 12, 42)
        v = model.infer(mask, row, u)
        self.assertAlmostEqual(np.linalg.norm(v), 1.0)
        self.assertGreater(v[1], 0.03)
        im = np.zeros((*mask.shape, 3), np.uint8)
        cv.line(im, (72, 50), (105, 60), (200, 200, 200), 2)
        trace, strength = trace_tip(im, row[:2], u)
        self.assertGreater(strength, 10)
        self.assertGreater(trace[-1] - trace[0], 6)

    def test_strip_net_uses_separate_end_calibration_and_tracks_a_curve(self):
        from normal_parts.strip import StripNet, end_distance

        model = StripNet()
        path = np.rint(12 + 6 * np.sin(np.arange(64) / 5))
        bins = (end_distance(len(path)) // 5).clip(max=3)
        normal = np.zeros((64, 5), "f")
        normal[-1, 0] = 4
        normal[35, 3] = 2
        score = np.zeros((24, 64), "f")
        model.field = lambda x: (x, bins)
        model.calibrate([normal])
        np.testing.assert_array_equal(model.limits, [4, 1, 1, 2])
        self.assertFalse(model.localize(path, normal, score))
        changed = normal.copy()
        changed[0, 0] = 3
        changed[20:27, 1] = 0.3
        changed[21, 1] = 3
        self.assertTrue(model.localize(path, changed, score))
        self.assertEqual(np.count_nonzero(score), 7)
        for i in range(20, 27):
            self.assertGreater(score[int(path[i]) - 1, i], 0.9)

    def test_strip_training_preserves_observations_and_clean_peaks(self):
        from normal_parts.strip import StripNet

        image = np.random.default_rng(42).integers(256, size=(65, 9, 3), dtype="uint8")
        saved = image.copy()
        self.assertIsNone(StripNet.learn(42, [image[:15]], steps=2))
        model = StripNet.learn(42, [image], steps=2)
        np.testing.assert_array_equal(image, saved)
        score = np.zeros((24, len(image)), "f")
        self.assertFalse(model.localize(np.full(len(image), 10), image, score))
        self.assertFalse(score.any())

    def test_straight_control_changes_only_the_strip_frame(self):
        from normal_parts.linked import Ribbon

        model = LinkedLayout()
        model.ribbon = Ribbon(4)
        image = np.zeros((60, 100, 3), "uint8")
        color = np.array([30, 60, 220])
        for x in range(100):
            y = 16 + round(18 * np.sin(x * np.pi / 99))
            image[y - 5 : y + 6, x] = color
        example = (image, image[:, :, 2] > 0, color)
        model.straight_strip = False
        curve, pixels = model.strip_sample(*example)
        model.straight_strip = True
        line, control = model.strip_sample(*example)
        np.testing.assert_array_equal(line[[0, -1]], curve[[0, -1]])
        self.assertEqual(pixels.shape, control.shape)
        self.assertGreater(curve[50] - line[50], 15)
        np.testing.assert_array_equal(pixels[50, 4], color)
        self.assertFalse(control[50].any())
        self.assertIsNone(model.strip_sample(image, np.zeros_like(example[1]), color))

    def test_strip_model_localizes_an_interruption(self):
        from normal_parts.linked import Ribbon

        patch = np.zeros((36, 128, 3), np.uint8)
        patch[13:23] = [30, 60, 220]
        mask = patch[:, :, 2] > 0
        color = np.array([30, 60, 220])
        example = (patch, mask, color)
        net = Ribbon.learn([example] * 6, 10, 42)
        net.calibrate([example] * 3)
        score = np.zeros(mask.shape, "f")
        self.assertFalse(net.localize(*example, score))
        patch[:, 52:78] = 0
        self.assertTrue(net.localize(patch, patch[:, :, 2] > 0, color, score))
        self.assertGreater(score[18, 65], 0.5)
        self.assertFalse(score[:, :32].any())
        self.assertIsNone(net.sample(patch, np.zeros_like(mask), color))

    def test_foreign_material_excludes_background_and_neighboring_compartments(self):
        from normal_parts.materials import Materials

        prob = np.eye(4)[np.array([[0, 1, 2, 3], [2, 0, 2, 2]])]
        part = np.array([[True, True, True, True], [False, False, False, False]])
        predicted = Materials.foreign(prob, part, [0, 1])
        self.assertEqual(np.argwhere(predicted).tolist(), [[0, 2]])

    def test_count_learning_rewards_diverse_consistent_inventories(self):
        from normal_parts.nested import CountNet

        stable = torch.eye(2)[torch.tensor([[0, 0, 1], [1, 0, 0]])]
        collapsed = torch.zeros_like(stable)
        collapsed[..., 0] = 1
        inconsistent = torch.eye(2)[torch.tensor([[0, 0, 1], [1, 1, 0]])]
        for other in (collapsed, inconsistent, torch.full_like(stable, 0.5)):
            self.assertLess(CountNet.objective(stable), CountNet.objective(other))

    def test_component_damage_uses_class_limits_and_original_coordinates(self):
        from normal_parts.component_surface import ComponentSurface

        detector = ComponentSurface(3)
        row = (100, 50, 16)
        zero = np.zeros((64, 64), np.float32)
        detector.calibrate([(row, 0, zero), (row, 1, zero + 4), (row, 1, zero)])
        self.assertEqual(detector.limits, [0, 4, np.inf])
        field = zero - 3
        field[32:36, 32:36] = 3
        field[12:16, 12:16] = -1
        for kind in (1, 2):
            self.assertFalse(detector.project([(row, kind, field)], (100, 150)).any())
        mask = detector.project([(row, 0, field)], (100, 150))
        self.assertTrue(mask[50, 100])
        self.assertFalse(mask[40, 90])
        self.assertEqual(mask.sum(), 4)

    def test_component_surface_trains_with_identity_and_radius(self):
        from normal_parts.component_surface import ComponentSurface, crease
        from normal_parts.discontinuity import SurfaceNet

        model = ComponentSurface(3)
        image = np.full((100, 100, 3), 128, np.uint8)
        row = (50, 50, 24)
        crops = np.stack([model.crop(image, row, k) for k in range(3)])
        np.testing.assert_array_equal(crops[:, 64, 64, 4], [0, 128, 255])
        self.assertEqual(crops[0, 64, 64, 3], 0)
        model.model = SurfaceNet.learn(crops, 42, steps=1, damage=crease, clean_every=4)
        _, _, score = next(model.fields(image, [row], [2]))
        self.assertTrue(np.isfinite(score[32, 32]))
        self.assertTrue(np.isneginf(score[0, 0]))

    def test_learn_moving_landmarks_without_a_supplied_shape_or_count(self):
        from normal_parts.landmarks import LandmarkNet

        rng = np.random.default_rng(42)

        def example():
            image = rng.integers(40, 70, (72, 96, 3), dtype="uint8")
            points = np.array(
                [[rng.integers(10, 85), rng.integers(y, y + 10)] for y in (9, 30, 51)]
            )
            for point in points:
                shape = np.int32(point + np.array([[0, -4], [-5, 4], [5, 4]]))
                cv.fillConvexPoly(image, shape, (65, 200, 248))
            return image, points

        normal = np.stack([example()[0] for _ in range(12)])
        model = LandmarkNet.learn(normal, 42, steps=80)
        self.assertEqual(model.count, 3)
        validation = [example() for _ in range(4)]
        self.assertTrue(model.bind(validation, 3))
        for image, points in validation:
            found, _ = model.locate(image)
            error = np.linalg.norm(points[:, None] - found[None, :3], axis=-1)
            self.assertTrue((error.min(1) < 3).all())
            self.assertFalse(model.present(image, [0, 0], 3))
        # One detected landmark cannot verify multiple proposed endpoints.
        image, points = validation[0]
        self.assertFalse(model.bind([(image, np.repeat(points[:1], 3, axis=0))], 3))

    def test_landmarks_resolve_competing_axes_only_with_reliable_evidence(self):
        from normal_parts.landmarks import LandmarkNet

        model = LandmarkNet(torch.zeros(16), torch.ones(16), torch.ones(16), 2)
        points = np.float32([[30, 40], [70, 40], [52, 32]])
        values = np.float32([6, 5, 1])
        model.locate = lambda image, linear=False: (points, values)
        self.assertTrue(model.bind([(None, points[:2])] * 8, 10))
        self.assertTrue(model.present(None, points[0], 10))
        self.assertFalse(model.present(None, points[1], 10))
        lines = np.float32([[1, 0, 31, 40, 67, 40], [1, 1, 29, 39, 30, 85]])
        corrected = model.orient(None, lines, 10)
        np.testing.assert_array_equal(corrected[0, 2:], [67, 40, 31, 40])
        np.testing.assert_array_equal(corrected[1], lines[1])
        np.testing.assert_array_equal(model.orient(None, corrected, 10), corrected)
        values[1] = 0
        np.testing.assert_array_equal(model.orient(None, lines, 10), lines)
        np.testing.assert_array_equal(model.orient(None, lines[:1], 10), lines[:1])

    def test_landmark_search_rejects_constant_views(self):
        from normal_parts.landmarks import LandmarkNet

        self.assertIsNone(LandmarkNet.learn(np.zeros((8, 24, 24, 3), "uint8"), 42))

    def test_gap_color_follows_the_component_when_locations_swap(self):
        from normal_parts.interstitial import GapColor

        part = np.ones((101, 227), bool)
        rows = np.array([[50, 50, 27], [176, 50, 27]], float)

        def example(swap, wrong=False):
            image = np.full((*part.shape, 3), 150, np.uint8)
            kinds = np.array([swap, 1 - swap])
            y, x = np.indices(part.shape)
            for (u, v, r), kind in zip(rows, kinds):
                d = np.hypot(y - v, x - u)
                shade = int(kind) * 2 - 1
                if u == 50 and wrong:
                    shade *= -1
                image[(d > r) & (d < r * 1.9)] = [
                    150 - 20 * shade,
                    150,
                    150 + 20 * shade,
                ]
                image[d <= r] = [140, 150, 160] if kind else [160, 150, 140]
            return image, rows, kinds

        for relative in (False, True):
            model = GapColor.learn(
                [example(i % 2) for i in range(10)], 42, steps=400, relative=relative
            )
            model.calibrate(model.field(*example(i), part) for i in (0, 1))
            for i in (0, 1):
                clean = model.field(*example(i), part)
                self.assertFalse(model.project(clean, part.shape).any())
                field = model.field(*example(i, True), part)
                mask = model.project(field, part.shape)
                self.assertEqual(mask.shape, part.shape)
                self.assertEqual(bool(mask[:, :100].any()), relative)
                self.assertFalse(mask[:, 120:].any())
            model.calibrate([])
            self.assertFalse(model.project(field, part.shape).any())

    def test_nested_inventory_discovers_counts_without_fixed_positions(self):
        from normal_parts.nested import NestedInventory

        rng = np.random.default_rng(42)
        part = np.zeros((162, 170), bool)
        part[6:-6, 6:-6] = True
        colors = [(10, 30, 210), (10, 210, 40)]

        def example(types):
            image = np.full((*part.shape, 3), 200, np.uint8)
            for loc, k in zip([(42, 42), (122, 42), (42, 122), (122, 122)], types):
                cv.circle(
                    image,
                    tuple(np.array(loc) + rng.integers(-4, 5, 2)),
                    26,
                    colors[k],
                    -1,
                )
            return image

        normal = np.stack([example(rng.permutation([0, 1, 1, 0])) for _ in range(60)])
        with patch("normal_parts.component_surface.SurfaceNet.learn"):
            model = NestedInventory.learn(normal, part, 90, 42)
        self.assertEqual(model.count, 4)
        np.testing.assert_array_equal(model.net.expected, [2, 2])
        self.assertIsNone(model.predict(example([1, 1, 0, 0])))
        mismatch = model.predict(example([1, 1, 1, 0]))
        self.assertIsNotNone(mismatch)
        self.assertTrue(mismatch[42, 42])
        self.assertFalse(mismatch[122, 122])
        np.testing.assert_array_equal(model.predict(example([0] * 4)), part)

    def test_radial_support_uses_embedding_and_learned_radii(self):
        from normal_parts.radial import RadialSupport, profiles

        disks = np.array([[1.0, 25.0, 25.0], [1.0, 75.0, 25.0]])
        im = np.full((51, 101, 3), 30, np.uint8)
        for x in (25, 75):
            cv.circle(im, (x, 25), 18, (220, 220, 220), -1)
            cv.circle(im, (x, 25), 9, (30, 30, 30), -1)
        features, _ = profiles(im, disks, 18)
        net = torch.nn.Sequential(
            torch.nn.Identity(), torch.nn.Identity(), torch.nn.Linear(80, 1)
        )
        bank = RadialSupport(net, np.stack([features] * 5), 18)
        score = np.zeros(im.shape[:2], "f")
        kinds = np.array([0, 0])
        self.assertTrue(bank.excess(im, disks, 18, kinds, [1], score))
        self.assertTrue((score[25, [38, 88]] > 0).all())
        self.assertFalse(score[25, 25])
        score.fill(0)
        self.assertFalse(bank.unfamiliar(im, disks[1], 18))
        im[:, 50:] = 30
        self.assertTrue(bank.unfamiliar(im, disks[1], 18))
        self.assertFalse(bank.excess(im, disks, 18, kinds, [1], score))
        self.assertFalse(score.any())

    def test_multiplicity_ignores_rank_units_and_one_strong_proposal(self):
        from normal_parts.multiplicity import MultiplicityNet

        rng = np.random.default_rng(42)
        for count in (2, 4, 6):
            scores = rng.uniform(0.08, 0.2, (180, 10))
            scores[:, :count] = rng.uniform(0.8, 1.2, (180, count))
            scores[:, 0] *= 10
            # The largest gap singles out only the strongest object.
            ranked = np.sort(scores, axis=1)[:, ::-1]
            self.assertEqual(np.argmax(-np.diff(np.median(ranked, 0))), 0)
            for seed, factor in ((42, 0.01), (7, 100)):
                observed = scores * factor
                rng.permuted(observed, axis=1, out=observed)
                state = torch.random.get_rng_state()
                net = MultiplicityNet.learn(observed, seed)
                self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
                self.assertEqual(net.count, count)
                np.testing.assert_array_equal(
                    net.classify(observed), observed > 0.5 * factor
                )

    def test_multiplicity_rejects_nonrecurring_proposals(self):
        from normal_parts.multiplicity import MultiplicityNet

        scores = np.tile([5, 5, 5, 1, 1, 1, 1, 1], (180, 1))
        rng = np.random.default_rng(43)
        shuffled = rng.permutation(scores.ravel()).reshape(scores.shape)
        self.assertEqual(MultiplicityNet.learn(scores, 42).count, 3)
        self.assertIsNone(MultiplicityNet.learn(shuffled, 42))
        self.assertIsNone(MultiplicityNet.learn(np.zeros((10, 4)), 42))
        self.assertIsNone(MultiplicityNet.learn(np.ones((10, 4)), 42))
        self.assertIsNone(MultiplicityNet.learn(np.ones((10, 1)), 42))
        with self.assertRaises(ValueError):
            MultiplicityNet.learn(-scores, 42)

    def test_recurring_count_follows_texture_across_variable_proposals(self):
        from normal_parts.extent import recurring_count

        rng = np.random.default_rng(42)
        self.assertEqual(recurring_count([None], [32]), 0)
        for count in (1, 2, 3, 5):
            rows = []
            for j in range(25):
                n = count + j % 4
                crops = rng.normal(100, 4, (n, 31, 166))
                # Occasionally a real candidate is obscured or a spurious one
                # resembles a true part. Neither is consistent across views.
                visible = count - int(j % 7 == 0) + int(j % 5 == 0 and n > count)
                crops[:visible] += 45 * np.sin(np.arange(166) * np.pi / 2)
                rows.append((np.zeros((n, 6)), crops))
            self.assertEqual(recurring_count(rows, [31, 32, 33]), count)
            self.assertEqual(recurring_count(rows, []), 0)

    def test_nested_motion_distinguishes_shared_and_relative_displacement(self):
        from types import SimpleNamespace

        from normal_parts.relative import RelativeMotion

        def sample(center, kind, shift):
            image = np.full((144, 144, 3), 200, np.uint8)
            cv.rectangle(image, center - 36, center + 36, (30, 30, 30), 2)
            color = [(0, 0, 180), (20, 110, 40)][kind]
            cv.circle(image, center + shift, 9, color, -1)
            return image

        poses = np.random.default_rng(42).integers(58, 87, (180, 2))
        labels = np.arange(len(poses)) % 2
        atlas = SimpleNamespace(
            poses=poses,
            box=[24, 24, 96, 96],
            anchor=np.array([72, 72]),
            displacement=np.array([14, 14]),
        )
        images = np.stack([sample(p, k, 0) for p, k in zip(poses, labels)])
        model = RelativeMotion.learn(images, atlas, labels, 42)
        center = np.array([75, 72])
        self.assertIsNone(model.predict(sample(center, 0, 0), center, 0))
        for delta in ([16, 0], [0, -16]):
            observed = center + delta
            result = model.predict(sample(center, 0, delta), observed, 0)
            self.assertTrue(result[tuple(center[::-1])])
            self.assertTrue(result[tuple(observed[::-1])])
            self.assertFalse(result[72, 39])

    def test_nested_discovery_rejects_variation_touching_frame(self):
        from normal_parts.relative import interior

        mask = np.zeros((40, 40), bool)
        mask[:10] = True
        self.assertIsNone(interior(mask))
        mask[27:31, 12:17] = True
        selected = interior(mask)
        self.assertEqual(selected.sum(), 20)
        self.assertFalse(selected[:10].any())

    def test_related_features_survive_unrelated_channels(self):
        from normal_parts.context import ContextNet
        from normal_parts.context_check import previous

        rng = np.random.default_rng(413)
        x = rng.random((540, 3, 13))
        x[:, 0, 0] = x[:, 1, 0] = np.arange(len(x)) % 2
        train = x[:360]
        clean = x[360:]
        conflicts = clean.copy()
        conflicts[:, 1, 0] = 1 - conflicts[:, 1, 0]
        for seed in (42, 7):
            net = ContextNet.fit(train, seed)
            self.assertFalse(previous(net, train, conflicts).any())
            self.assertEqual(net.selected.sum(1).tolist(), [1, 1, 0])
            self.assertFalse((net.deviations(clean) > 1).any())
            self.assertTrue((net.deviations(conflicts)[:, :2] > 1).all())

    def test_context_selection_keeps_source_images_together(self):
        from normal_parts.context import ContextNet

        groups = np.tile(np.arange(90), 3)
        codes = np.broadcast_to(groups[:, None, None], (270, 2, 1)).copy()
        splits = []

        def observe(values, seed):
            splits.append(values[:, 0, 0])
            return ContextNet(2, 1)

        with patch.object(ContextNet, "_train", side_effect=observe):
            ContextNet.select(codes, 42, groups)
        _, counts = np.unique(splits[0], return_counts=True)
        self.assertEqual(len(counts), 60)
        self.assertTrue((counts == 3).all())
        with self.assertRaises(ValueError):
            ContextNet.select(codes, 42, groups[:-1])
        self.assertFalse(ContextNet.select(codes, 42, groups % 3).any())

    def test_constant_component_cannot_trigger_context_alarm(self):
        from normal_parts.context import ContextNet

        net = ContextNet.fit(np.ones((100, 2, 3)), 42)
        self.assertFalse(net.selected.any())
        self.assertFalse(net.deviations(np.zeros((1, 2, 3))).any())

    def test_context_prediction_for_multiple_copies(self):
        from normal_parts.context import ContextNet
        from normal_parts.extent import permuted_context

        codes = np.eye(2)[[0, 0, 1]]
        train = permuted_context(np.repeat(codes[None], 24, axis=0), 42)
        model = ContextNet.fit(train, 42)
        observed = np.stack([np.roll(codes, i, axis=0) for i in range(3)])
        self.assertLessEqual(model.deviations(observed).max(), 1)
        duplicate = np.eye(2)[[0, 1, 1]]
        self.assertGreater(model.deviations(duplicate[None])[0, 1:].min(), 1)

    def test_learned_period_rejects_an_unfamiliar_repetition_rate(self):
        from normal_parts.periodicity import PeriodNet

        rng = np.random.default_rng(42)

        def pattern(period):
            phase = rng.uniform(-np.pi, np.pi, (48, 1, 1))
            signal = 125 + 50 * np.cos(phase + np.arange(166) * 2 * np.pi / period)
            return np.float32(signal + rng.normal(0, 4, (48, 31, 166)))

        normal = pattern(5)
        model = PeriodNet.fit(normal, 42)
        repeat = pattern(5)
        other = pattern(8)
        self.assertGreater(model.weakest(repeat), 0)
        self.assertLess(model.weakest(np.stack([repeat[0], repeat[1], other[0]])), 0)

    def test_surplus_templates_follow_the_observed_pose(self):
        from normal_parts.periodicity import footprint

        template = np.full((48, 110), 30, np.uint8)
        template[17:31, 16:94] = 170
        template[2:4, 2:4] = 230
        line = np.array([1.0, 0.0, 48.0, 20.0, 48.0, 98.0])
        mask = footprint(template, line, 16, (120, 120))
        self.assertTrue(mask[60, 50])
        self.assertFalse(mask[50, 80])
        self.assertFalse(mask[6, 70])
        self.assertFalse(mask[110].any())

    def test_joint_completion_retains_tied_repairs_and_ignores_hidden_clues(self):
        from normal_parts.completion import CompletionNet

        # A feature on the right can vary while the left stays fixed.
        # Both authentic combinations must survive an ambiguous observation.
        variants = np.array([[0, 1], [1, 0], [0, 2], [1, 1], [2, 0]])
        types = np.eye(2)[[0, 0, 1, 1, 1]]
        model = CompletionNet.fit([variants, variants[:, ::-1], types], 42)
        normal = [variants[0], variants[0, ::-1], types[0]]
        np.testing.assert_array_equal(
            model.alternatives(normal), [np.concatenate(normal)]
        )
        inconsistent = [variants[0], variants[0, ::-1], types[2]]
        alternatives = model.alternatives(inconsistent)
        np.testing.assert_array_equal(
            alternatives, [[0, 1, 1, 0, 1, 0], [0, 2, 2, 0, 0, 1], [1, 1, 1, 1, 0, 1]]
        )
        hidden = np.array([False, False, True])
        self.assertEqual(len(model.alternatives(inconsistent, hidden)), 3)
        self.assertEqual(len(model.alternatives(inconsistent, ~hidden)), 1)
        self.assertEqual(len(model.alternatives(inconsistent, np.zeros(3, bool))), 5)

    def test_pose_transform_preserves_origin_and_changes_tip(self):
        from normal_parts.pose import PoseNet

        image = torch.zeros(1, 1, 81, 198)
        image[:, :, 40, 16] = 1
        image[:, :, 40, 116] = 1
        pose = torch.tensor([[0.0, 0.0, 0.05]], requires_grad=True)
        warped = PoseNet.transform(image, pose)
        self.assertAlmostEqual(float(warped[0, 0, 40, 16].detach()), 1.0, places=4)
        self.assertGreater(float(warped[0, 0, 35, 116].detach()), 0.8)
        warped[0, 0, 35, 116].backward()
        self.assertGreater(abs(pose.grad[0, 2].item()), 0)

    def test_pose_learns_width_and_uses_only_complete_inventories(self):
        from normal_parts.pose import PoseNet

        crops = np.zeros((8, 81, 198), "f")
        crops[:, 31:50, :] = np.arange(198) % 2
        # The edge appears where axial variation first falls below background.
        crops[:, :31, :] = np.linspace(0, 1, 31)[None, :, None] * (np.arange(198) % 2)
        crops[:, 50:, :] = crops[:, :31, :][:, ::-1, :]
        self.assertIsNone(PoseNet.texture_width(np.zeros_like(crops), np.full(8, 145)))
        lines = np.array([[1.0, 0, 20, 40, 100, 40], [1, 0, 20, 95, 100, 95]])
        image = np.zeros((150, 220), np.uint8)
        self.assertIsNone(
            PoseNet.fit([image], [(lines, None)], [1, 1], [80, 120], 22, 42, steps=1)
        )
        lines[1, 1] = 1
        image[35:45, 20:100] = 160
        image[90:100, 20:140] = 200
        model = PoseNet.fit(
            [image], [(lines, None)], [1, 1], [80, 120], 22, 42, steps=1
        )
        refined = model.refine(image, lines, 22)
        np.testing.assert_allclose(
            np.linalg.norm(refined[:, 4:] - refined[:, 2:4], axis=1), 80
        )
        np.testing.assert_array_equal(refined[:, :2], lines[:, :2])
        self.assertTrue(np.isfinite(refined).all())
        self.assertIsNotNone(PoseNet.texture_width(crops, np.full(8, 145)))

    def test_extent_learning_requires_a_recurring_inventory(self):
        from normal_parts.extent import ExtentNet

        lines = np.zeros((2, 6))
        strips = np.zeros((2, 31, 166), np.uint8)
        self.assertIsNone(ExtentNet.fit([(lines, strips)] * 10, [90, 145], 42))
        self.assertIsNone(ExtentNet.fit([None] * 10, [90, 145], 42))

    def test_extent_and_context_have_distinct_evidence(self):
        from normal_parts.extent import ExtentNet

        rng = np.random.default_rng(42)
        lengths = [90, 145]
        rows = []
        for i in range(32):
            lines = np.zeros((2, 6))
            lines[:, 0] = 1
            lines[:, 1] = [0, 1]
            crops = rng.integers(30, 50, size=(2, 31, 166), dtype=np.uint8)
            for j, length in enumerate(lengths):
                crops[j, 6:-6, :length] = rng.integers(110, 225, size=(19, length))
            if i % 2:
                lines, crops = lines[::-1], crops[::-1]
            rows.append((lines, crops))
        model = ExtentNet.fit(rows, lengths, 42)
        model.calibrate(rows)
        v, core, ends = model.measure(rows[0][1])
        self.assertGreater(v[1] - v[0], 0.8)
        self.assertGreater(core.min(), 0.8)
        np.testing.assert_allclose(ends, lengths, atol=6)
        normal = np.eye(2)
        duplicate = normal[[0, 0]]
        residual = model.context.deviations(np.stack([normal, duplicate]))
        self.assertLess(residual[0].max(), 1)
        self.assertGreater(residual[1].min(), 1)

        # Both objects have familiar appearances. Only their joint lengths
        # are wrong. The shared prefix should remain clear on both objects.
        im = rng.integers(30, 50, size=(120, 220), dtype=np.uint8)
        pair = np.array(
            [[1.0, 1.0, 18.0, 30.0, 163.0, 30.0], [1.0, 1.0, 18.0, 80.0, 163.0, 80.0]]
        )
        for y in [32, 82]:
            im[y - 9 : y + 10, 20:165] = rng.integers(110, 225, size=(19, 145))
        score = np.zeros_like(im, dtype="f")
        self.assertTrue(model.localize(im, pair, 22, score))
        self.assertFalse(score[:, :100].any())
        self.assertTrue((score[[32, 82], 130] > 0.8).all())

        # Registered PyTorch children must be reachable during inference.
        from normal_parts.pose import PoseNet

        pose = PoseNet()
        model.pose = pose
        shifted = pair.copy()
        shifted[:, [3, 5]] += 15
        corrected = np.zeros_like(score)
        with patch.object(pose, "refine", return_value=shifted) as refine:
            self.assertTrue(model.localize(im, pair, 22, corrected))
            refine.assert_called_once()
        np.testing.assert_array_equal(corrected[15:], score[:-15])

    def test_texture_control_uses_matching_scratch_locations(self):
        from normal_parts.texture_check import scratch

        dark = np.zeros((128, 128, 3), np.uint8)
        light = 255 - dark
        first, a, _ = scratch(dark, np.random.default_rng(815))
        second, b, _ = scratch(light, np.random.default_rng(815))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(a.any())
        self.assertTrue((first[a] > 0).all())
        self.assertTrue((second[a] < 255).all())
        self.assertFalse(dark.any())
        self.assertEqual(light.min(), 255)

    def test_conditional_texture_preserves_geometry_and_random_state(self):
        from normal_parts.conditional_texture import ConditionalTexture

        images = np.full((8, 77, 91, 3), 140, np.uint8)
        state = torch.random.get_rng_state()
        net = ConditionalTexture.learn(images, 42, steps=8)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        net.calibrate(images)
        self.assertTrue(np.isfinite(net.limit))
        mask = net.predict(images[0])
        self.assertEqual(mask.shape, (77, 91))
        self.assertFalse(mask.any())

    def test_conditional_texture_suppresses_recurring_edges(self):
        from normal_parts.conditional_texture import ConditionalTexture

        net = ConditionalTexture()
        image = np.zeros((128, 128, 3), np.uint8)
        usual = np.zeros((64, 64), np.float32)
        usual[20:27, 20:27] = 4
        probe = usual.copy()
        probe[40:47, 40:47] = 4
        probe[:5, :5] = 6
        with patch.object(net, "excess", return_value=usual):
            net.fit_background([image])
            net.calibrate([image])
        with patch.object(net, "excess", return_value=probe):
            mask = net.predict(image)
        self.assertTrue(mask[86, 86])
        self.assertFalse(mask[:64].any())

    def test_local_range_is_specific_to_location_and_handles_constant_features(self):
        from normal_parts.spatial import LocalRange

        class IdentityRange(LocalRange):
            def features(self, image):
                return image

        normal = np.zeros((3, 60, 75, 2), dtype="f")
        normal[:, :, :30, 0] = 4
        normal[1, :, :30, 0] = 8
        baseline = normal.copy()
        model = IdentityRange(None, normal)
        model.calibrate(normal)
        self.assertEqual(model.limit, 0)
        self.assertTrue(np.all(model.scale > 0))
        changed = normal[0].copy()
        changed[20:40, 5:20, 0] = 6
        self.assertFalse(model.predict(changed).any())
        changed[20:40, 45:60, 0] = 6
        mask = model.predict(changed)
        self.assertTrue(mask[30, 50])
        self.assertFalse(mask[:, :30].any())
        np.testing.assert_array_equal(normal, baseline)

    def test_local_range_reuses_encoder_and_restores_pixel_shape(self):
        from normal_parts.spatial import LocalRange, SpatialNet

        model = SpatialNet(36)
        normal = np.zeros((3, 61, 83, 3), dtype="uint8")
        with patch.object(
            model.encoder, "forward", wraps=model.encoder.forward
        ) as call:
            bounds = LocalRange(model, normal)
            bounds.calibrate(normal[:1])
            result = bounds.predict(normal[0])
            self.assertEqual(call.call_count, 5)
        self.assertEqual(result.shape, (61, 83))
        self.assertFalse(result.any())

    def test_patch_calibration_uses_disjoint_examples(self):
        from normal_parts.spatial import SpatialNet

        model = SpatialNet(36)
        model.raw = lambda image: image
        model.shape = (25, 25)
        clean = np.zeros((25, 25, 2), np.float32)
        shifted = clean + 4
        model.calibrate([clean, shifted, clean, shifted])
        self.assertEqual(model.limit, 2)
        self.assertFalse(model.predict(clean).any())
        damaged = clean.copy()
        damaged[6:14, 10:19, 1] = 12
        damaged[20:24, 0:4, 1] = 3
        mask = model.predict(damaged)
        self.assertGreater(mask[10, 15], 0.9)
        self.assertFalse(mask[22, 1])

    def test_material_boundary_uses_all_embedding_channels(self):
        from normal_parts.spatial import separate

        field = np.zeros((25, 35, 48), dtype=np.float32)
        mask = np.zeros(field.shape[:2], dtype=bool)
        mask[2:-2, 3:-3] = True
        self.assertEqual(len(separate(mask, field)), 1)
        field[:, 21:, 37] = 5
        a, b = separate(mask, field)
        np.testing.assert_array_equal(a | b, mask)
        self.assertFalse(a[:, 21:].any())
        self.assertFalse(b[:, :21].any())
        # A tiny isolated patch should not redefine the layout.
        field.fill(0)
        field[5:7, 5:7, 1] = 8
        self.assertEqual(len(separate(mask, field)), 1)

    def test_material_partition_can_learn_tilted_and_enclosed_regions(self):
        from normal_parts.region_check import compare
        from normal_parts.spatial import axis_split, separate

        y, x = np.mgrid[-40:41, -40:41]
        mask = x**2 + y**2 < 40**2
        noise = np.random.default_rng(42).normal(size=(81, 81, 12)) * 0.05
        for inside in [x + y > 0, x**2 + y**2 < 22**2, y > 0.03 * x**2 - 18]:
            target = [mask & inside, mask & ~inside]
            field = noise + inside[:, :, None]
            old = compare(target, axis_split(mask, field))
            with torch.no_grad():
                proposed = separate(mask, field)
            score = compare(target, proposed)
            self.assertGreater(score["mean_iou"], 0.97)
            self.assertGreater(score["mean_iou"], old["mean_iou"] + 0.15)
            np.testing.assert_array_equal(proposed[0] | proposed[1], mask)
            self.assertFalse((proposed[0] & proposed[1]).any())

    def test_comparison_penalizes_lost_and_duplicate_regions(self):
        from normal_parts.region_check import compare

        a = np.eye(4, dtype=bool)
        self.assertEqual(compare([a, ~a], [~a, a])["mean_iou"], 1)
        self.assertEqual(compare([a, ~a], [a])["mean_iou"], 0.5)
        self.assertEqual(compare([a], [a, a])["mean_iou"], 0.5)

    def test_learned_palette_discovers_an_irregular_layout(self):
        rng = np.random.default_rng(42)
        points = np.array([[45, 43], [150, 102], [181, 43], [65, 125], [104, 66]])
        images = []
        for _ in range(24):
            image = (
                rng.normal(70, 7, size=(160, 215, 1))
                .clip(0, 255)
                .astype("uint8")
                .repeat(3, 2)
            )
            for loc in points:
                center = tuple(loc + rng.integers(-4, 5, 2))
                color = np.array([180, 50, 210]) * rng.uniform(0.8, 1.15)
                cv.circle(image, center, 9, tuple(map(int, color.clip(0, 255))), -1)
            images.append(image)
        anchor, centers = Anchors.learn(np.stack(images), 42)
        self.assertEqual(len(centers), len(points))
        distances = np.linalg.norm(centers[None] - points[:, None], axis=-1)
        self.assertLess(distances.min(1).max(), 2)
        self.assertEqual(
            cv.connectedComponents(anchor.mask(images[0]))[0] - 1, len(points)
        )

    def test_position_matching_ignores_label_order_and_rejects_unstable_counts(self):
        from normal_parts.palette import recurring_centers

        points = np.array([[12.0, 11.0], [72.0, 47.0], [102.0, 88.0]])
        rows = [points, points[::-1], np.roll(points, 1, axis=0)]
        np.testing.assert_allclose(recurring_centers(rows), points)
        self.assertIsNone(recurring_centers([*rows, points[:1]]))

    def test_recurrence_errors_can_only_reduce_confidence(self):
        from normal_parts.recurrence import RecurrenceNet

        model = RecurrenceNet()
        row = torch.full((1, 5), 0.02)
        with torch.no_grad():
            self.assertTrue((model(row + torch.eye(5) * 0.01) < model(row)).all())

    def test_recurrence_matches_partial_views_and_rejects_scatter(self):
        from normal_parts.palette import recurring_centers
        from normal_parts.recurrence import RecurrenceNet
        from normal_parts.recurrence_check import recovered

        rng = np.random.default_rng(907)
        reference = np.array([[5, 6], [41, 12], [25, 50], [70, 65]], dtype=float)
        normal = [
            rng.permutation(reference) + rng.normal(size=reference.shape)
            for _ in range(50)
        ]
        incomplete = [r[1:] if i % 5 == 0 else r for i, r in enumerate(normal)]
        extra = [
            np.vstack([r, [110, 90]]) if i % 5 == 0 else r for i, r in enumerate(normal)
        ]
        scatter = [rng.random(reference.shape) * 80 for _ in normal]
        state = torch.get_rng_state()
        model = RecurrenceNet.learn(42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for rows in (incomplete, extra):
            self.assertIsNone(recurring_centers(rows))
            centers, confidence = model.evaluate(rows)
            self.assertGreater(confidence, 0.5)
            self.assertTrue(recovered(reference, centers))
        self.assertLess(model.evaluate(scatter)[1], 0.5)
        self.assertIsNone(model.evaluate([np.zeros((2, 2))] * 8))
        self.assertIsNone(model.evaluate([np.empty((0, 2))] * 8))

    def test_recurrence_recovery_requires_distinct_correspondences(self):
        from normal_parts.recurrence_check import recovered

        points = np.float32([[0, 0], [20, 0]])
        self.assertTrue(recovered(points, points[::-1]))
        self.assertFalse(recovered(points, points[:1]))
        self.assertFalse(recovered(points, np.zeros_like(points)))
        self.assertFalse(recovered(points, points + 10))

    def test_palette_objective_penalizes_a_constant_label(self):
        from normal_parts.palette import PaletteNet

        colors = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]] * 2)
        labels = torch.stack([torch.eye(2)] * 2)
        constant = torch.zeros_like(labels)
        constant[:, :, 0] = 1
        self.assertLess(
            PaletteNet.objective(colors, labels), PaletteNet.objective(colors, constant)
        )
