import unittest

import numpy as np

from normal_parts.core_results import GROUPS, joint, possible, update, vote
from normal_parts.open_core import CoreInspector, describe, features, refine


class CoreTest(unittest.TestCase):
    def setUp(self):
        self.prior = np.zeros((20, 20), bool)
        self.prior[2:18, 2:18] = True
        self.outer = np.zeros_like(self.prior)
        self.outer[3:17, 3:17] = True
        self.full = np.zeros_like(self.prior)
        self.full[6:14, 6:14] = True
        self.item = (self.full, self.outer & ~self.full, self.outer, 1.0, 2.0)

    def test_decisions_are_separate_and_strict(self):
        self.assertIs(refine(self.prior, [self.item], 1, 0), self.prior)
        np.testing.assert_array_equal(refine(self.prior, [self.item], 0, 2), self.outer)
        np.testing.assert_array_equal(
            refine(self.prior, [self.item], 0, 1), self.outer & ~self.full
        )
        self.assertEqual(self.prior.sum(), 256)

    def test_partial_warning_and_whole_inventory_preserved(self):
        for prior in (np.ones_like(self.prior), self.prior & ~self.full, self.full):
            self.assertIs(refine(prior, [self.item], 0, 0), prior)

    def test_ridge_description_does_not_depend_on_angular_origin(self):
        band = np.random.default_rng(42).normal(size=(128, 10)).astype("f")
        np.testing.assert_allclose(
            features(band), features(np.roll(band, 17, axis=0)), rtol=1e-5
        )

    def test_replay_matches_direct_decisions(self):
        masks = np.stack([self.prior] * 7 + [self.full] * 5)
        item = joint(masks, self.full)
        code = sum(np.int32(m) << i for i, m in enumerate(masks))
        ids, _ = possible(item, code, [self.item])
        direct = []
        for i, g in enumerate(GROUPS):
            prior = vote(masks[g])
            if not np.array_equal(prior, refine(prior, [self.item], 0, 0)):
                direct.append(i)
        self.assertTrue(0 < len(direct) < len(GROUPS))
        self.assertEqual(ids.tolist(), direct)
        record = {"key": [[ids.tolist(), [64, 64, 256], [64, 0, 132]]]}
        self.assertIn("key", update({"key": item}, {}, record, 0))
        record["key"][0][2] = [64, 0, 250]
        with self.assertRaises(ValueError):
            update({"key": item}, {}, record, 0)

    def test_local_features_preserve_interior_and_immediate_edge(self):
        image = np.random.default_rng(42).integers(0, 256, (20, 20, 3), dtype=np.uint8)
        local = describe(image, self.full)
        wide = describe(image, self.full, (1, 2, 3))
        self.assertEqual(len(local), 31)
        self.assertEqual(len(wide), 61)
        np.testing.assert_array_equal(local, wide[:31])

    def test_prior_changes_protected(self):
        from unittest.mock import Mock, patch

        prior = Mock(route="mobile")
        prior.predict.return_value = self.prior
        model = Mock()
        model.refine.return_value = self.outer
        stage = Mock()
        stage.models = [Mock() for _ in range(6)]
        inspector = CoreInspector(prior, model)
        with patch("normal_parts.spatial_tip.find_stage", return_value=stage):
            for m in stage.models:
                m.predict.return_value = self.full
            self.assertIs(inspector.predict(None), self.prior)
            for m in stage.models:
                m.predict.return_value = self.prior
            self.assertIs(inspector.predict(None), self.outer)

    def test_no_model_passes_through(self):
        class Prior:
            route = "material"

            def predict(inner, image):
                return self.prior

        self.assertIs(CoreInspector(Prior(), None).predict(None), self.prior)
