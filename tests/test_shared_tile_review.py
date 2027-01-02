import unittest
from dataclasses import fields
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts import shared_tile_review as tiles
from normal_parts.shared_territories import Inspector as TerritoryInspector
from normal_parts.shared_tile_review_report import features


class TileReviewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((64, 64, 3), "B")
        self.p = np.zeros((64, 64), bool)
        self.p[0:2, 0:2] = True
        self.p[20:23, 30:32] = True
        self.model = Mock(spec=tiles.tally.Composition)
        self.model.mass_limit = 0.25
        self.z = torch.zeros((1, 1024))
        self.z[0, 0] = 0.2
        self.model.fields.return_value = (self.z, torch.ones(1))
        self.model.masks.return_value = self.z > 0.1

    def test_remove_weak_tiles_and_retain_separate_outline(self):
        expected = self.p.copy()
        expected[:2, :2] = False
        np.testing.assert_array_equal(
            tiles.review(self.model, self.image, self.p), expected
        )
        self.assertEqual(self.p.sum(), 10)

    def test_missing_pixels_or_touching_detail_protect_the_mask(self):
        for y, x in [(1, 1), (2, 2), (1, 2)]:
            prior = self.p.copy()
            prior[y, x] = not prior[y, x]
            self.assertIs(tiles.review(self.model, self.image, prior), prior)

    def test_strong_evidence_or_absent_distance_alarm_keeps_prior(self):
        self.z[0, 0] = 0.6
        self.assertIs(tiles.review(self.model, self.image, self.p), self.p)
        self.z[0, 0] = 0.2
        self.model.masks.return_value = torch.zeros_like(self.z, dtype=torch.bool)
        self.assertIs(tiles.review(self.model, self.image, self.p), self.p)

    def test_full_and_empty_maps_skip_network(self):
        for value in (True, False):
            m = np.full_like(self.p, value)
            self.assertIs(tiles.review(self.model, self.image, m), m)
        self.model.fields.assert_not_called()

    def test_find_model_through_real_wrapper_types(self):
        # Follow the same constructor fields that link the deployed stages.
        def shell(cls):
            if cls is TerritoryInspector:
                return cls(None, self.model, None)
            return cls(
                **{
                    f.name: shell(f.type) if f.name in ("base", "previous") else None
                    for f in fields(cls)
                    if f.init
                }
            )

        chain = shell(tiles.Previous)
        self.assertIs(tiles.find_model(chain), self.model)
        self.assertIsNone(tiles.find_model(TerritoryInspector(None, None, None)))

    def test_summary_separates_clustered_and_scattered_warnings(self):
        z = torch.zeros((2, 32, 32))
        z[0, :2, :2] = 1
        z[1, ::16, ::16] = 1
        x = features(z.flatten(1))
        self.assertTrue(torch.equal(x[0, :6], x[1, :6]))
        self.assertGreater(x[0, 6], x[1, 6])
