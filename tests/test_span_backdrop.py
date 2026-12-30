import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.read_report import read_report
from normal_parts.span_backdrop import Backdrop, crop, sides
from normal_parts.span_backdrop_results import audit, metrics
from normal_parts.span_break import inputs
from normal_parts.span_offset import train_offset


class TestBackdrop(unittest.TestCase):
    def test_blind_center(self):
        a = torch.zeros(1, 21, 21)
        b = a.clone()
        b[:, 7:14] = 1
        self.assertTrue(torch.equal(sides(a), sides(b)))
        b[:, 14] = 1
        self.assertFalse(torch.equal(sides(a), sides(b)))

    def test_upright_and_rotated(self):
        im = np.arange(121 * 121, dtype=np.uint8).reshape(121, 121)
        image = np.repeat(im[:, :, None], 3, axis=2)
        points = np.array([[60, 60]])
        a = crop(image, points, np.array([0.0, 1.0]), 10)
        b = crop(np.rot90(image), points, np.array([1.0, 0.0]), 10)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a[0, 10, 10], im[60, 60])

    def test_fallback(self):
        model = Backdrop(None, 10, np.array([[0.1, 0.4], [0.5, 0.3]]))
        np.testing.assert_array_equal(model.exposed([0.4, 0.6]), [False, True])

    def test_offset(self):
        x = np.ones((16, 2, 80), dtype=np.float32)
        state = torch.random.get_rng_state()
        net = train_offset(x, 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        query = torch.tensor(x[:1])
        query[:, 1, 30:] += 1
        with torch.no_grad():
            output = net(inputs(query))[0, 0]
        self.assertGreater(float(output[30]), float(output[10]))

    def test_partition_check(self):
        row = {
            key: [0, 0]
            for key in (
                "combined",
                "continuity",
                "shifted",
                "exposed",
                "surface",
                "routed",
                "all",
            )
        }
        row.update(truth=2, area=10)
        row["surface"] = [1, 1]
        with self.assertRaises(ValueError):
            audit({"one": row}, {})

    def test_archived_events(self):
        root = Path(__file__).resolve().parents[1]
        rows = read_report(root / "normal_parts_linked_scan_results.json.xz")
        ref = json.loads((root / "normal_parts_span_backdrop_results.json").read_text())
        for name, runs in rows.items():
            for seed, r in runs.items():
                detail = ref[name][seed]
                audit(r, detail)
                if detail:
                    self.assertLess(
                        metrics(r, "exposed")["structural"],
                        metrics(r, "continuity")["structural"],
                    )
                    self.assertEqual(
                        metrics(r, "routed")["clean"], metrics(r, "continuity")["clean"]
                    )
                else:
                    self.assertEqual(metrics(r, "continuity"), metrics(r, "routed"))
