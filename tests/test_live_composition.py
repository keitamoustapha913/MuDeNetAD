import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import live_composition as composition
from normal_parts import live_composition_check as audit
from normal_parts import live_damage as damage


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((32, 64, 3), np.uint8)
        self.prior = np.zeros(self.image.shape[:2], bool)

    def test_inactive_checks_keep_existing_outline(self):
        self.prior[5, 7] = True
        self.assertIs(
            composition.Composition(()).predict(self.image, self.prior), self.prior
        )

    def test_each_check_receives_the_previous_outline(self):
        first = self.prior.copy()
        first[3, 4] = True
        follow = Mock(return_value=first)
        model = composition.Composition((lambda image, mask: first, follow))
        self.assertIs(model.predict(self.image, self.prior), first)
        self.assertIs(follow.call_args.args[1], first)

    def test_no_geometry_when_discovery_fails(self):
        with (
            patch.object(composition.variant_extent, "discover", return_value=None),
            patch.object(composition.paired_links, "orientation", return_value=None),
            patch.object(composition, "fit_material", return_value=None),
            patch.object(composition, "fit_damage", return_value=None),
        ):
            model = composition.Composition.fit(
                self.image[None],
                self.image[None],
                42,
                surfaces=False,
                texture=False,
                radial=False,
                outlines=False,
                context=False,
                relationships=False,
                final_review=False,
                learned_path=False,
                landmarks=False,
                shading=False,
                edge_detail=False,
                material_outlines=False,
                pose_counts=False,
                exchanges=False,
                overlays=False,
                surplus=False,
            )
        self.assertFalse(model.checks)

    def test_reverse_polarity_and_scale(self):
        gray = np.full((6, 12), 11, np.uint8)
        norm = damage.normalize(gray, (1, -1, 90, 3))
        self.assertEqual(norm.shape, (12, 24))
        self.assertTrue((norm == 244).all())

    def test_angular_repair_preserves_small_prior(self):
        with (
            patch.object(damage, "discover", return_value=(1, 1, 90, 6, 4)),
            patch.object(damage.enclosure, "eligible", return_value=False),
            patch.object(damage.angular, "fit_normal", return_value=object()),
            patch.object(damage.enlarged, "fit_normal", return_value=None),
            patch.object(
                damage, "angular_mask", return_value=np.ones((16, 32), bool)
            ) as candidate,
        ):
            model = damage.fit_damage(self.image[None], self.image[None], 42)
            self.prior[:8] = True
            self.assertIs(model(self.image, self.prior), self.prior)
            candidate.assert_not_called()
            self.prior[8, 0] = True
            self.assertTrue(model(self.image, self.prior).all())
            self.assertTrue(model(self.image, np.zeros_like(self.prior)).all())

    def test_replay_restores_context_after_failure(self):
        previous = audit.mixture_source.get()
        with (
            patch.object(audit, "detail_rows", side_effect=ValueError("broken")),
            patch.object(audit.lzma, "open"),
            patch.object(audit.json, "load", return_value={"42": {}}),
            self.assertRaisesRegex(ValueError, "broken"),
        ):
            audit.historical({}, 42)
        self.assertIs(audit.mixture_source.get(), previous)

    def test_review_only_fills_empty_predictions(self):
        previous = {"p": {"filled": (8, [[4, 9]]), "miss": (6, [[0, 0]])}}
        updates = {"filled": (8, [[7, 7]]), "miss": (6, [[3, 5]])}
        with patch.object(audit, "review_expected", return_value=updates):
            rows = audit.review_rows(previous, 42)["p"]
        self.assertEqual(rows["filled"][1][-1], [4, 9])
        self.assertEqual(rows["miss"][1][-1], [3, 5])

    def test_path_uses_latest_outline_when_review_filled_a_miss(self):
        previous = {
            "p": {"filled": (8, [[0, 0], [4, 9]]), "miss": (6, [[3, 5], [0, 0]])}
        }
        with patch.object(audit, "read", return_value={"p": None}):
            rows = audit.path_rows(previous, 42)["p"]
        self.assertEqual(rows["filled"][1][-1], [4, 9])
        self.assertEqual(rows["miss"][1][-1], [0, 0])

    def test_landmark_absence_preserves_latest_prediction(self):
        previous = {"p": {"filled": (8, [[0, 0], [4, 9]])}}
        with patch.object(audit, "read", return_value={"p": None}):
            rows = audit.landmark_rows(previous, 42)["p"]
        self.assertEqual(rows["filled"][1][-1], [4, 9])

    def test_landmark_audit_requires_matching_collections(self):
        with (
            patch.object(audit, "read", return_value={}),
            self.assertRaisesRegex(ValueError, "landmark collections"),
        ):
            audit.landmark_rows({"p": {}}, 7)

    def test_shading_rejects_different_material_selection(self):
        with (
            patch.object(
                audit.Path, "read_text", side_effect=['{"p":null}'] * 3 + ['{"p":{}}']
            ),
            self.assertRaisesRegex(ValueError, "surface selection"),
        ):
            audit.shading_rows({"p": {}}, 7)

    def test_shading_keeps_previous_mask_on_ineligible_collection(self):
        previous = {"p": {"a": (8, [[0, 0], [4, 9]])}}
        with patch.object(audit.Path, "read_text", return_value='{"p":null}'):
            rows = audit.shading_rows(previous, 42)
        self.assertEqual(rows["p"]["a"][1][-1], [4, 9])

    def test_edge_audit_rejects_mismatched_collections(self):
        with (
            patch.object(audit, "read", side_effect=[{"p": None}, {}]),
            self.assertRaisesRegex(ValueError, "edge collections"),
        ):
            audit.edge_rows({"p": {}}, 42)

    def test_material_outline_audit_requires_the_same_collections(self):
        with (
            patch.object(audit, "read", side_effect=[{"p": None}, {}]),
            self.assertRaisesRegex(ValueError, "material outline collections"),
        ):
            audit.material_outline_rows({"p": {}}, 7)

    def test_pose_audit_rejects_missing_product(self):
        with (
            patch.object(audit, "read", return_value={}),
            self.assertRaisesRegex(ValueError, "pose collections"),
        ):
            audit.pose_rows({"p": {}}, 42)
