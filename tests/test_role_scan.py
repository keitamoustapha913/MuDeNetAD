import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.center_results import summary
from normal_parts.read_report import read_report
from normal_parts.role_scan import RoleScan
from normal_parts.scan_results import compare


class ScanTests(unittest.TestCase):
    def test_multiple_alarms_union_overlaps(self):
        image = np.zeros((4, 4, 3))
        masks = [np.eye(4, dtype=bool), np.arange(16).reshape(4, 4) < 5]
        vacancy = Mock(masks=masks)
        vacancy.project.side_effect = lambda shape, point, mask: mask
        model = RoleScan(vacancy, None, None)
        model.inspect = Mock(
            return_value=(
                [1, 2],
                {"a": np.array([0.1, 0.2]), "b": np.array([0.2, 0.3])},
            )
        )
        self.assertEqual(model.calibrate([image]), {"a": 0.1, "b": 0.2})
        out = model.masks(image, {"a": 0.3, "b": 0.3})
        self.assertEqual(out["a"][1], [0, 1])
        self.assertEqual(out["b"][1], [0])
        np.testing.assert_array_equal(out["a"][0], masks[0] | masks[1])
        np.testing.assert_array_equal(out["b"][0], masks[0])
        self.assertEqual(vacancy.project.call_count, 2)

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]

        def load(label):
            return json.loads((root / f"normal_parts_{label}_results.json").read_text())

        data = read_report(root / "normal_parts_center_evidence_results.json.xz")
        old = load("crop_evidence")
        scans = load("role_scan")
        base = load("contrast_benchmark")["runs"]
        self.assertEqual(scans.keys(), base.keys())
        for section in ("runs", "501", "502"):
            pins = summary({"pushpins": data[section]["pushpins"]})
            for seed, record in pins.items():
                self.assertGreater(record["spatial"]["dice"], record["visible"]["dice"])
                self.assertGreater(record["spatial"]["dice"], record["covered"]["dice"])
                if section != "502":
                    previous = old["runs" if section == "runs" else "fresh"][
                        "pushpins"
                    ][seed]
                    report = data[section]["pushpins"][seed]["shifted"]
                    for group, info in previous["shifted"]["groups"].items():
                        current = report["groups"][group]["candidates"]
                        self.assertEqual(current.keys(), info["candidates"].keys())
                        for key, prior in info["candidates"].items():
                            for name, value in prior.items():
                                self.assertEqual(current[key][name], value)
        for product, seeds in scans.items():
            self.assertEqual(set(seeds), {"42", "7"})
            for seed, item in seeds.items():
                self.assertEqual(item["usable"], product != "screw_bag")
                if not item["usable"]:
                    continue
                truth = base[product][seed]["counts"]
                for condition in ("original", "shifted"):
                    images = item[condition]["images"]
                    self.assertEqual(truth.keys(), images.keys())
                    for key, row in images.items():
                        if condition == "original":
                            self.assertEqual(truth[key][2], row["foreground"])
                        for name in item[condition]["limits"]:
                            if name not in row:
                                continue
                            h, p, roles = row[name]
                            self.assertTrue(0 <= h <= min(p, row["foreground"]))
                            self.assertTrue(roles and len(set(roles)) == len(roles))
                            self.assertTrue(
                                0 <= min(roles) <= max(roles) < item["roles"]
                            )
        results = compare(scans, data["runs"])
        for conditions in results["pushpins"].values():
            for record in conditions.values():
                spatial, prior = record["spatial"], record["single"]
                self.assertGreater(spatial["overlap"], prior["overlap"])
                self.assertGreater(spatial["multiple_with_overlap"], 0)
                self.assertGreater(spatial["mean"], prior["mean"])
                self.assertGreater(spatial["dice"], prior["dice"])
            self.assertEqual(conditions["original"]["spatial"]["clean_alarms"], 0)
