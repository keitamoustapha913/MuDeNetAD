import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.read_report import read_report
from normal_parts.span_links import Link, choose_position, features
from normal_parts.span_links_results import compare
from normal_parts.span_repairs import differences, limits


class TestLinks(unittest.TestCase):
    def test_measurement_choice(self):
        y = np.tile(np.arange(8), (2, 1)).T
        views = np.zeros((8, 2, 7))
        views[:, :, 2] = y
        views[:, 1, 2] *= -1
        views[:, :, 3:] = y[..., None]
        views[:, :, 4] = 90
        self.assertEqual(choose_position(views), 3)
        np.testing.assert_array_equal(features(views, 3)[:, :, 1], y)

    def test_shared_representation(self):
        x = np.tile(np.array([[0, 1], [1, 0], [1, 1], [0, 0]], "f"), (12, 1))
        state = torch.random.get_rng_state()
        link = Link.fit(x, x, x, x, 42, shared=True)
        self.assertIs(link.left, link.right)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertGreater(link.retrieval, 0.5)
        self.assertFalse(link.compatible(x[0], x[1]))

    def test_extent(self):
        self.assertIsNone(limits(np.ones(9)))
        self.assertEqual(limits([0, 0, 9, 9, 9, 9, 0, 0, 0]), (-2, 2))
        self.assertEqual(limits([9, 9, 0, 0, 0, 0, 9, 9, 9]), (-2, 2))

    def test_repair_directions(self):
        np.testing.assert_array_equal(
            differences(80, 100, 10, 0, 5, exchange=True), [0, 20]
        )
        np.testing.assert_array_equal(
            differences(100, 80, 0, 10, 5, exchange=True), [0, -20]
        )
        np.testing.assert_array_equal(
            differences(100, 60, 30, 0, 5, exchange=False), [-40, -15]
        )
        np.testing.assert_array_equal(
            differences(60, 100, 30, 0, 5, exchange=False), [40, 40]
        )

    def test_archived_counts(self):
        root = Path(__file__).resolve().parents[1]
        rows = read_report(root / "normal_parts_linked_scan_results.json.xz")
        links = json.loads((root / "normal_parts_span_links_results.json").read_text())
        self.assertEqual(set(rows), set(links))
        for name, runs in rows.items():
            for seed, r in runs.items():
                detail = links[name][seed]
                stats = compare(r, detail)
                if not detail:
                    self.assertEqual(stats["repair"], stats["routed"])
                    continue
                for (_, paired), (_, shuffled) in zip(
                    detail["paired"], detail["shuffled"], strict=True
                ):
                    self.assertGreater(paired, shuffled)
                self.assertFalse(
                    any("shuffled" in v for v in detail["images"].values())
                )
                self.assertEqual(stats["fallback"]["worse"], 0)
                for exclude in (False, True):
                    m = compare(r, detail, exclude_full=exclude)
                    for key in ("mean", "overlap", "dice"):
                        self.assertGreater(m["repair"][key], m["routed"][key])
