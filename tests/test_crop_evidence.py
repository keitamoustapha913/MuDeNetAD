import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.crop_evidence import CropEvidence, CropVacancy, crop, window


class CropEvidenceTests(unittest.TestCase):
    def test_padding_is_unobserved(self):
        y, x = np.mgrid[:16, :16]
        model = SimpleNamespace(coords=np.dstack([x, y]), scale=np.ones(2))
        sample = window(model, np.ones((16, 16), "f"), [-4, 3], (16, 16))
        np.testing.assert_array_equal(sample[0], sample[1])
        self.assertEqual(sample[1].sum(), 12 * 13 * 255)
        self.assertTrue((sample[:, :13, 4:] == 255).all())

    def test_crop_hides_both_channels_without_modifying_input(self):
        fields = torch.ones((2, 2, 16, 16))
        result = crop(fields, torch.tensor([[[16], [-16]], [[0], [0]]]))
        self.assertTrue((result[0, :, :8, 8:] == 1).all())
        self.assertEqual(result[0].sum(), 128)
        self.assertTrue((result[1] == 1).all())
        self.assertTrue((fields == 1).all())

    def test_training_is_local_and_repeatable(self):
        examples = np.random.default_rng(42).integers(
            256, size=(30, 2, 16, 16), dtype=np.uint8
        )
        examples[:, 1] = 255
        masks = [np.ones((32, 32), bool)]
        state = torch.get_rng_state()
        a, b = [CropEvidence.fit(examples, masks, 42, steps=6) for _ in range(2)]
        torch.testing.assert_close(state, torch.get_rng_state())
        np.testing.assert_array_equal(a.score(examples), b.score(examples))
        with self.assertRaises(ValueError):
            a.missing(examples[0])
        a.calibrate(examples)
        self.assertEqual(a.limit, min(float(a.score(x[None])[0]) for x in examples))
        self.assertFalse(any(a.missing(x) for x in examples))
        self.assertIsNone(CropEvidence.fit(examples, [~masks[0]], 42))

    def test_visibility_ablation(self):
        mask = torch.ones((16, 16), dtype=torch.bool)
        x = torch.ones((2, 2, 16, 16))
        x[0, 1] = 0
        for visible in (True, False):
            net = CropEvidence(mask, None, visible)
            f = net.features(x)
            torch.testing.assert_close(f[0, :-1], f[1, :-1])
            self.assertEqual(f[0, -1] != f[1, -1], visible)

    @patch("normal_parts.crop_evidence.registered_sample")
    def test_preserve_earlier_mask_and_abstention(self, sample):
        base = Mock(selected="visual", limits={"visual": 0.5})
        base.proposals.return_value = {"visual": (1, 2, 0.4), "registered": (3, 4, 0.1)}
        check = Mock()
        detector = CropVacancy(base, check)
        image = np.zeros((4, 5, 3))
        base.candidate.return_value = False
        self.assertIsNone(detector.predict(image, None))
        base.proposals.assert_not_called()
        base.candidate.return_value = True
        detector.predict(image, None)
        base.vacancy.project.assert_called_once_with((4, 5), 1, 2)
        sample.assert_not_called()
        base.limits["visual"] = 0.4
        check.missing.return_value = False
        self.assertIsNone(detector.predict(image, None))
        check.missing.return_value = True
        detector.predict(image, None)
        base.vacancy.project.assert_called_with((4, 5), 3, 4)


class ArchiveTests(unittest.TestCase):
    def test_paired_candidates_and_controls(self):
        import json
        from pathlib import Path

        from normal_parts.crop_evidence_check import summarize

        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "normal_parts_crop_evidence_results.json").read_text()
        )
        previous = json.loads(
            (root / "normal_parts_role_vacancy_results.json").read_text()
        )
        runs = data["runs"]
        self.assertEqual(runs.keys(), previous.keys())
        for product, seeds in runs.items():
            for seed, record in seeds.items():
                prior = previous[product][seed]
                self.assertEqual(record["usable"], prior["usable"])
                if not record["usable"]:
                    continue
                for condition in ("original", "shifted"):
                    old = prior[condition]
                    new = record[condition]
                    self.assertEqual(old["method"], new["method"])
                    for name, threshold in old["limits"].items():
                        self.assertEqual(new["limits"][name], threshold)
                    for group, details in old["groups"].items():
                        after = new["groups"][group]["candidates"]
                        self.assertEqual(details["candidates"].keys(), after.keys())
                        for key, example in details["candidates"].items():
                            for name, value in example.items():
                                self.assertEqual(after[key][name], value)
                            for method in ("blind", "visible"):
                                self.assertEqual(
                                    after[key][method][:2], example["registered"][:2]
                                )
        for seed in ("42", "7"):
            rows = [r[seed] for r in runs.values()]
            for group in ("good", "logical_anomalies", "structural_anomalies"):
                self.assertEqual(
                    summarize(rows, "original", group),
                    summarize(rows, "original", group, "visible"),
                )
            baseline = summarize(rows, "shifted", "logical_anomalies")
            learned = summarize(rows, "shifted", "logical_anomalies", "visible")
            self.assertGreater(learned["dice"], baseline["dice"])
            self.assertGreater(learned["mean"], baseline["mean"])
            self.assertEqual(learned["alarms"], baseline["alarms"] + 4)
            self.assertEqual(summarize(rows, "shifted", "good", "visible")["alarms"], 0)
            fresh = [data["fresh"]["pushpins"][seed]]
            self.assertEqual(fresh[0]["original"], runs["pushpins"][seed]["original"])
            self.assertGreater(
                summarize(fresh, "shifted", "logical_anomalies", "visible")["dice"],
                summarize(fresh, "shifted", "logical_anomalies")["dice"],
            )
