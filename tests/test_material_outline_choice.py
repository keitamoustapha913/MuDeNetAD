import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import material_outline_choice as model
from normal_parts.material_outline_choice_results import compare


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(
            256, size=(128, 160, 3), dtype="B"
        )
        self.parts = [(np.ones((16, 20), bool), None, 1)]

    def test_partial_examples_and_fit(self):
        rows = model.partial_examples([self.image] * 8, self.parts, 42)
        self.assertEqual(len(rows), 8)
        self.assertTrue(
            all(x.shape == (12,) and np.isfinite(x).all() for _, _, x, _ in rows)
        )
        trained = model.fit(rows, 42)
        self.assertEqual(
            model.gain(trained, rows[0][2]), model.gain(model.fit(rows, 42), rows[0][2])
        )
        alternate = [(i, m, x, [d[0], d[1], 0]) for i, m, x, d in rows]
        self.assertEqual(
            model.gain(trained, rows[0][2]),
            model.gain(model.fit(alternate, 42), rows[0][2]),
        )

    def test_missed_edits_count_as_zero_and_group_by_photo(self):
        with patch.object(model.patch, "proposals", return_value=None):
            rows = model.examples([self.image] * 3, self.parts, 7, 4)
        scores = model.validation(rows, [None])
        self.assertEqual(scores["proposals"], 0)
        self.assertEqual(scores["trials"], 12)
        self.assertEqual(len(scores["per_photo"]), 3)
        self.assertEqual(scores["means"], [0] * 4)

    def test_no_guard_or_overwrite(self):
        empty = np.zeros(self.image.shape[:2], bool)
        small = empty.copy()
        small[20:40, 20:40] = True
        big = ~empty
        with (
            patch.object(model.patch, "learn", return_value=self.parts),
            patch.object(model, "training", return_value=([], [])),
            patch.object(model, "fit", return_value=object()),
            patch.object(model, "gain", return_value=1),
            patch.object(
                model.patch, "proposals", return_value=(3, [small, big])
            ) as proposals,
        ):
            predict = model.inspector(None, 42)
            self.assertIs(predict(self.image, empty), big)
            self.assertIs(predict(self.image, small), small)
            proposals.assert_called_once_with(self.image, self.parts, guarded=False)

    def test_replay_selects_matching_seed(self):
        items = {"x": (10, [[0, 0]])}
        values = [1, [10, 6, 9], [10, 9, 12], [10, 9, 12]]
        old = {"limits": [5], "test": {"x": values}}
        record = {"test": {"x": [[-1, 1, 1, -1], values]}}
        self.assertEqual(
            compare(items, old, record, 42)["x"][1], [[9, 12], [6, 9], [9, 12]]
        )
        self.assertEqual(
            compare(items, old, record, 7)["x"][1], [[9, 12], [9, 12], [6, 9]]
        )
        record["test"]["x"][0][1] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid"):
            compare(items, old, record, 42)

    def test_share_synthetic_examples_and_preserve_existing_warning(self):
        ordinary = [(0, 0, None, [0, 0, 0])]
        partial = [(1, 0, None, [0, 0, 0])]
        with (
            patch.object(model.patch, "learn_images", return_value=self.parts),
            patch.object(model, "examples", return_value=ordinary) as edit,
            patch.object(model, "partial_examples", return_value=partial) as inside,
            patch.object(model, "fit", side_effect=[42, 7]) as learn,
            patch.object(model.patch, "proposals") as proposals,
        ):
            models = model.fit_images([self.image], [self.image], (42, 7))
            prior = np.ones(self.image.shape[:2], bool)
            self.assertIs(models[7](self.image, prior), prior)
            proposals.assert_not_called()
        edit.assert_called_once()
        inside.assert_called_once()
        self.assertEqual(
            [c.args for c in learn.call_args_list],
            [(ordinary + partial, s) for s in (42, 7)],
        )

    def test_skip_when_no_materials_recur(self):
        with patch.object(model.patch, "learn_images", return_value=None):
            self.assertIsNone(model.fit_images([], [], (42,)))
