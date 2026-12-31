import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from normal_parts import edge_reference as ref
from normal_parts import edge_reference_results as results


def row(small, large):
    return {s: [small, large] for s in ref.SEEDS}


class HealthyLimits(unittest.TestCase):
    def setUp(self):
        self.profile = {
            "fit": {"00": row(29, 13)},
            "validation": {"00": row(20, 10), "01": row(18, 9)},
        }

    def test_disjoint_groups_and_identity_check(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, count in (
                ("train/good", 11),
                ("validation/good", 3),
                ("test/good", 2),
            ):
                folder = root / name
                folder.mkdir(parents=True)
                for j in range(count):
                    (folder / f"{j:02}.png").touch()
            local, files = ref.split(root)
            self.assertEqual([x.stem for x in local], ["00", "05", "10"])
            self.assertEqual(len(files["fit"]), 8)
            self.assertTrue(set(local).isdisjoint(files["fit"]))
            profile = {
                k: {p.stem: row(1, 1) for p in paths} for k, paths in files.items()
            }
            results.validate_files(root, profile)
            del profile["fit"]["03"]
            with self.assertRaises(ValueError):
                results.validate_files(root, profile)

    def test_increasing_limits_preserve_validation_floor(self):
        limits = ref.thresholds(self.profile, "42")
        np.testing.assert_array_equal(limits["validation"], [20, 10])
        np.testing.assert_array_equal(limits["both"], [29, 13])
        np.testing.assert_array_equal(limits["broad"], [20, 13])
        np.testing.assert_array_equal(limits["outer_fence"], [20, 11.25])
        np.testing.assert_array_equal(limits["broad_fence"], [20, 13])
        self.profile["fit"]["00"] = row(21, 10)
        np.testing.assert_array_equal(
            ref.thresholds(self.profile, "42")["broad_fence"], [20, 11.25]
        )
        for method in ref.METHODS:
            self.assertTrue(np.all(limits[method] >= limits["validation"]))

    def test_missing_and_invalid_reference_scores(self):
        for bad in (
            {},
            {"a": {"42": [10, 20]}},
            {"a": row(1, np.nan)},
            {"a": row(-3, 4)},
        ):
            with self.assertRaises(ValueError):
                ref.matrix(bad, "42")

    def test_live_detector_matches_replay_and_preserves_old_masks(self):
        raw = {s: np.full((12, 12), 28, dtype="f") for s in ref.SEEDS}
        old = np.zeros((36, 36), bool)
        image = np.zeros((*old.shape, 3), np.uint8)
        records = {
            s: {
                "limits": [20, 10],
                "images": {"image": [[28, 28], [[6, 6, 1296], [6, 6, 1296]]]},
            }
            for s in ref.SEEDS
        }
        masks = results.decisions({"image": (6, [[0, 0]])}, records, self.profile, 42)[
            "image"
        ][1]
        with patch.object(ref, "responses", return_value=raw) as calc:
            for j, method in enumerate(ref.METHODS):
                predict = ref.inspector({}, {}, self.profile, 42, method)
                self.assertEqual(predict(image, old).sum(), masks[j + 2][1])
                prior = ~old
                self.assertIs(predict(image, prior), prior)
            self.assertEqual(calc.call_count, len(ref.METHODS))
        self.assertEqual(masks[-3:-1], [[6, 1296], [0, 0]])

    def test_one_seed_cannot_trigger_alarm_and_ties_fail(self):
        limits = row(20, 10)
        peaks = row(25, 15)
        self.assertTrue(ref.accept(peaks, limits))
        peaks["7"][0] = 20
        self.assertFalse(ref.accept(peaks, limits))

    def test_single_model_replay_does_not_require_the_partner_to_alarm(self):
        image = [[33, 15], [[4, 1, 1], [4, 2, 2]]]
        records = {s: {"limits": [20, 10], "images": {}} for s in ref.SEEDS}
        records["42"]["images"]["x"] = image
        base = {"x": (4, [[0, 0]])}
        combined = results.decisions(base, records, self.profile, 42)
        single = results.decisions(base, records, self.profile, 42, single=True)
        self.assertEqual(combined["x"][1][-1], [0, 0])
        self.assertEqual(single["x"][1][-1], [2, 2])

    def test_archive_requires_matching_calibration(self):
        records = {s: {"limits": [20, 11], "images": {}} for s in ref.SEEDS}
        with self.assertRaises(AssertionError):
            results.decisions({"image": (4, [[0, 0]])}, records, self.profile, 7)


class IntegrationTests(unittest.TestCase):
    def test_optional_calibration_uses_same_models_and_preserves_search(self):
        from normal_parts import edge_embedding as ee

        roots = [Path("one"), Path("two")]
        models = {"42": object(), "7": object()}
        discovery = {roots[0]: [], roots[1]: [True]}

        def check(image, previous):
            return previous if previous.any() else np.ones_like(previous)

        def search(image, previous):
            return np.eye(2, dtype=bool)

        with (
            patch.object(ref.shared_edges, "fit", return_value=(discovery, models)),
            patch.object(ref, "reference", return_value=({}, {})) as fit,
            patch.object(ref, "inspector", return_value=check) as inspector,
            patch("normal_parts.edge_search.regions", return_value={"expanded": None}),
            patch("normal_parts.edge_search.observations", return_value={}),
            patch("normal_parts.edge_search.inspector", return_value=search),
        ):
            predictors = ee.learn_all(roots, 42, healthy_limits=True)
            self.assertEqual(fit.call_count, 2)
            inspector.assert_called_with(models, {}, {}, 42, "broad_fence")
            empty = np.zeros((2, 2), bool)
            self.assertEqual(predictors[roots[0]](None, empty).sum(), 4)
            self.assertEqual(predictors[roots[1]](None, empty).sum(), 2)
