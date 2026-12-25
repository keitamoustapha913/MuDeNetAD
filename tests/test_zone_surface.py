import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import torch

from normal_parts.shared_inventory import SharedInventory
from normal_parts.zone_surface import ZoneSurface, components, edit, fit, views, windows


class ZoneSurfaceTest(unittest.TestCase):
    def setUp(self):
        self.images = np.zeros((24, 112, 224, 3), np.uint8)
        for i, im in enumerate(self.images):
            for x in [20, 132]:
                cv.rectangle(
                    im,
                    (x + 30 * (i % 3), 30),
                    (x + 30 * (i % 3) + 12, 80),
                    (180, 105, 155),
                    -1,
                )
        self.regions = windows(
            [(0, 0, 112, 112), (112, 0, 112, 112)], self.images.shape[1:3]
        )

    def test_windows_stay_inside_image(self):
        regions = windows([(0, 0, 20, 30), (93, 42, 7, 8)], (50, 100))
        self.assertEqual(
            views(np.zeros((50, 100, 3), np.uint8), regions).shape, (2, 112, 112, 3)
        )
        for x, y, n in regions:
            self.assertTrue(0 <= x <= 100 - n and 0 <= y <= 50 - n)

    def test_static_background_abstains(self):
        self.assertIsNone(
            ZoneSurface.learn(self.images[:1], self.images[:1], [(0, 0, 100, 100)], 42)
        )

    def test_edits_and_training(self):
        body, tiles = components(self.images, self.regions)
        self.assertEqual(len(body), 48)
        for i in range(11):
            a, b = edit(body[0], i, np.random.default_rng(42))
            self.assertEqual(b.any(), i != 0)
            if 1 <= i <= 4:
                self.assertFalse(a[b > 0].any())
                self.assertTrue(body[0][0][b > 0].all())
        model = fit(body, tiles, 42, steps=2)
        self.assertEqual(model(torch.from_numpy(tiles[0])).shape, (2, 56, 56))

    def test_only_the_strongest_region_is_projected(self):
        model = ZoneSurface()
        model.regions = self.regions
        model.model = Mock(return_value=torch.tensor([[[1.0]], [[2.0]]]))
        model.limit = 2
        self.assertIsNone(model.predict(self.images[0]))
        model.limit = 1
        mask = model.predict(self.images[0])
        self.assertFalse(mask[:, :112].any())
        self.assertTrue(mask[:, 112:].all())

    def test_multiple_inventory_violations_survive(self):
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = None
        model.support = Mock()
        mask = np.ones(self.images.shape[1:3], bool)
        model.support.predict.return_value = (mask, 1, 1)
        model.zone_surface = Mock()
        _, events = model.predict(self.images[0])
        self.assertEqual(events, ["missing", "extra"])
        model.zone_surface.predict.assert_not_called()


class ZoneCompletionTest(unittest.TestCase):
    def test_completion_excludes_visible_material(self):
        from normal_parts.zone_completion import complete

        template = np.zeros((16, 16, 2), "f")
        template[3:12, 7:9, 0] = 1
        template[2:4, 3:13, 1] = 1
        observed = template.copy()
        observed[8:] = 0
        mask = complete(observed, [(template, template.sum(2))])
        np.testing.assert_array_equal(mask, (template != observed).any(2))

    def test_normal_and_empty_zones_skip_matching(self):
        from normal_parts.zone_completion import ZoneCompletion

        model = ZoneCompletion()
        model.support = Mock()
        model.minimum = 0.75
        for amount in (0.0, 0.04, 0.80, 1.0, 2.0):
            model.support.observe.return_value = (None, np.array([amount]))
            self.assertIsNone(model.predict(None))

    def test_rotated_references_align(self):
        from normal_parts.zone_completion import canonical

        view = np.zeros((64, 64, 2), "f")
        view[8:22, 26:39, 0] = 1
        view[22:55, 31:34, 1] = 1
        first = canonical(view, 96)
        second = canonical(np.rot90(view), 96)
        np.testing.assert_allclose(first, second, atol=0.04)

    def test_partial_coverage_takes_priority_over_vacancy(self):
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = None
        model.support = Mock()
        im = np.zeros((32, 32, 3), np.uint8)
        mask = np.zeros(im.shape[:2], bool)
        mask[0, 0] = True
        model.support.predict.return_value = (~mask, 1, 0)
        model.zone_completion = Mock()
        model.zone_completion.predict.return_value = mask
        score, events = model.predict(im)
        self.assertEqual(events, ["zone_completion"])
        np.testing.assert_array_equal(score > 0, mask)
