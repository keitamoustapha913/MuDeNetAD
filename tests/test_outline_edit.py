import unittest

import numpy as np

from normal_parts.warning_cache import score
from outline_correspondence import fit
from outline_edit import connected, options
from outline_edit_report import compare, load, proposals, records


class EditTests(unittest.TestCase):
    def test_connected(self):
        field = np.full((7, 7), -1, dtype="f")
        field[0, :3] = 1
        field[3:, 3:] = 1
        mask = np.zeros_like(field, dtype=bool)
        self.assertIsNone(connected(field, mask))
        mask[0, :3] = True
        mask[-1, -1] = True
        selected = connected(field, mask)
        self.assertEqual(selected.sum(), 3)
        self.assertTrue(selected[0, 0])

    def test_counts(self):
        rng = np.random.default_rng(42)
        net = fit(np.array([[10, 10, 1, 0], [10, 10, 10, 1]]), 42, True, steps=50)
        cases = set()
        for _ in range(40):
            truth, prior, region = rng.random((3, 8, 8)) > 0.45
            edits = options(net, prior, region)
            _, h, a = score(region, truth)
            _, j, b = score(region & prior, truth)
            values = proposals(score(prior, truth), [h, a, j, b, int("match" in edits)])
            self.assertEqual(values, {k: score(v, truth) for k, v in edits.items()})
            cases.update(values)
        self.assertIn("grow", cases)
        with self.assertRaises(ValueError):
            proposals([4, 3, 5], [2, 4, 0, 4, 1])

    def test_archive(self):
        base = records(42)
        for seed in (42, 7):
            data = load(seed, base)
            self.assertEqual(set(data), set(base))
            for mode in ("all", "fixed", "match", "grow", "trim"):
                summary, _ = compare(base, data, mode)
                self.assertEqual(summary["all"]["combined"]["healthy_alarms"], 0)
                self.assertEqual(summary["all"]["combined"]["count"], 993)

    def test_vote(self):
        from unittest.mock import patch

        from outline_edit import boundary_edits

        prior = np.array([[True, True, False, False]])
        local = np.array([[False, False, True, True]])
        second = np.array([[False, True, False, True]])
        with patch("boundary_affinity.proposals", return_value={"strict": local}):
            edits = boundary_edits(None, None, prior, second)
            np.testing.assert_array_equal(edits["strict_vote"], second)
            self.assertIs(edits["strict"], local)
            self.assertEqual(boundary_edits(None, None, prior & False, second), {})

    def test_boundary_archive(self):
        from outline_edit_edge import audit

        rows = list(audit())
        self.assertEqual(len(rows), 12)
        for _, _, summary, _ in rows:
            self.assertEqual(summary["all"]["combined"]["healthy_alarms"], 0)
            self.assertEqual(summary["all"]["combined"]["count"], 993)

    def test_refine(self):
        from unittest.mock import Mock, patch

        from outline_edit import refine

        mask = np.array([[True, False]])
        model = Mock()
        model.propose.return_value = np.array([[True, True]])
        with patch("outline_edit.matches", return_value=[False]):
            self.assertIs(refine(None, model, None, None, mask), mask)
        with (
            patch("outline_edit.matches", return_value=[True]),
            patch(
                "boundary_affinity.proposals",
                return_value={"strict": model.propose.return_value},
            ),
        ):
            np.testing.assert_array_equal(
                refine(None, model, None, None, mask), model.propose.return_value
            )
