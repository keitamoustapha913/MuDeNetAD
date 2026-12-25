import unittest

import numpy as np

from normal_parts.relief_range import backproject, regions, segment, views


class RangeTests(unittest.TestCase):
    def test_distinct_support(self):
        inner, outer = regions()
        self.assertFalse((inner & outer).any())
        self.assertTrue(inner[64, 64])
        self.assertTrue(outer[64, 105])
        self.assertFalse(outer[64, 127])

    def test_width_and_center(self):
        image = np.zeros((224, 224, 3), np.uint8)
        image[111:113, 111:113] = 255
        row = np.array([[111.5, 111.5, 1]])
        crop = views(image, row, 64)
        self.assertEqual(crop.shape, (1, 256, 256, 3))
        self.assertTrue((crop[0, 127:129, 127:129] == 255).all())
        mask = np.zeros((128, 128), bool)
        mask[62:66, 62:66] = True
        pred = backproject(mask, row[0], 64, image.shape[:2])
        self.assertEqual(np.nonzero(pred)[0].mean(), 111.5)
        self.assertEqual(np.nonzero(pred)[1].mean(), 111.5)

    def test_distant_response_excluded(self):
        field = np.full((128, 128), -2.0)
        field[64, 20:100] = 1
        field[64, 64] = 4
        field[69, 64] = 1
        result = segment(field, field > 3, 3.0)
        self.assertTrue(result[64, 69])
        self.assertFalse(result[64, 80])
        self.assertFalse(result[69, 64])


class ArchiveTests(unittest.TestCase):
    def test_controls(self):
        import json
        from pathlib import Path

        from normal_parts.evidence_context_results import verify
        from normal_parts.logical_scan_results import summarize
        from normal_parts.verified_pair_results import validate

        root = Path(__file__).resolve().parents[1]
        previous = verify(
            json.loads(
                (root / "normal_parts_evidence_context_results.json").read_text()
            ),
            root,
        )
        data = json.loads((root / "normal_parts_relief_range_results.json").read_text())
        self.assertEqual(set(data), {"splicing_connectors", "breakfast_box"})
        for name, records in data.items():
            for seed in ("42", "7"):
                record = records[seed]
                rows = previous[name][seed]
                self.assertEqual(record["reports"]["prior"], summarize(rows))
                self.assertTrue(
                    np.all(np.array(record["combined"]) >= record["limits"])
                )
                changes = record["changes"]
                self.assertEqual(
                    changes["separate"].keys(),
                    changes["inner"].keys() | changes["outer"].keys(),
                )
                for method, updates in changes.items():
                    self.assertEqual(
                        record["reports"][method], summarize(rows | updates)
                    )
                    for key, counts in updates.items():
                        t, _, p = rows[key]
                        self.assertEqual(p, 0)
                        validate(counts, t)
                        _, hits, area = counts
                        _, all_hits, all_area = changes["separate"][key]
                        self.assertLessEqual(hits, all_hits)
                        self.assertLessEqual(area - hits, all_area - all_hits)
