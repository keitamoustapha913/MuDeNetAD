from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import inference_mudenet_logical as inference


def score_row(category: str, name: str, value: float) -> dict[str, object]:
    return {
        "image": f"/dataset/test/{category}/{name}.png",
        "mean_score": value,
        "max_score": value,
        "p95_score": value,
    }


class InferenceMetricsReportTests(unittest.TestCase):
    def test_folder_labels_produce_all_requested_aurocs(self) -> None:
        rows = [
            score_row("good", "good-low", 0.1),
            score_row("good", "good-high", 0.2),
            score_row("logical_anomalies", "logical-low", 0.8),
            score_row("logical_anomalies", "logical-high", 0.9),
            score_row("structural_anomalies", "structural-low", 0.7),
            score_row("structural_anomalies", "structural-high", 0.95),
        ]

        report = inference.calculate_metrics_report(rows)

        logical = report["tasks"]["logical_anomalies"]
        structural = report["tasks"]["structural_anomalies"]
        self.assertEqual(logical["good_images"], 2)
        self.assertEqual(logical["anomaly_images"], 2)
        self.assertEqual(structural["good_images"], 2)
        self.assertEqual(structural["anomaly_images"], 2)
        self.assertEqual(
            logical["auroc"],
            {"mean": 1.0, "maximum": 1.0, "p95": 1.0},
        )
        self.assertEqual(
            structural["auroc"],
            {"mean": 1.0, "maximum": 1.0, "p95": 1.0},
        )
        class_means = report["class_score_means"]
        expected = {
            "good": 0.15,
            "logical_anomalies": 0.85,
            "structural_anomalies": 0.825,
        }
        for category, expected_value in expected.items():
            self.assertEqual(class_means[category]["images"], 2)
            for score_name in ("mean", "maximum", "p95"):
                self.assertAlmostEqual(
                    class_means[category]["scores"][score_name],
                    expected_value,
                )

    def test_each_task_ignores_the_other_anomaly_folder(self) -> None:
        rows = [
            score_row("good", "good", 0.2),
            score_row("logical_anomalies", "logical", 0.9),
            score_row("structural_anomalies", "structural", 0.1),
            score_row("unknown", "ignored", 100.0),
        ]

        report = inference.calculate_metrics_report(rows)

        self.assertEqual(report["tasks"]["logical_anomalies"]["images"], 2)
        self.assertEqual(report["tasks"]["logical_anomalies"]["auroc"]["p95"], 1.0)
        self.assertEqual(report["tasks"]["structural_anomalies"]["images"], 2)
        self.assertEqual(report["tasks"]["structural_anomalies"]["auroc"]["p95"], 0.0)
        self.assertEqual(report["ignored_images"], 1)

    def test_missing_required_folder_fails_instead_of_reporting_auroc(self) -> None:
        rows = [
            score_row("good", "good", 0.1),
            score_row("logical_anomalies", "logical", 0.9),
        ]

        with self.assertRaisesRegex(ValueError, "structural_anomalies"):
            inference.calculate_metrics_report(rows)

    def test_ground_truth_manifest_pairs_masks_and_resizes_them(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_image = root / "test/logical_anomalies/007.png"
            source_image.parent.mkdir(parents=True)
            Image.new("RGB", (4, 4)).save(source_image)
            mask_path = root / "ground_truth/logical_anomalies/007/007.png"
            mask_path.parent.mkdir(parents=True)
            Image.fromarray(
                np.array(
                    [
                        [0, 0, 0, 0],
                        [0, 254, 254, 0],
                        [0, 254, 254, 0],
                        [0, 0, 0, 0],
                    ],
                    dtype=np.uint8,
                )
            ).save(mask_path)
            manifest = [
                {
                    "test_image": str(source_image),
                    "class": "logical_anomalies",
                    "image_id": "007",
                    "ground_truth_source_masks": ["source/007.png"],
                    "merged_mask": "logical_anomalies/007/007.png",
                }
            ]
            manifest_path = root / "ground_truth/annotation_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            index = inference.load_ground_truth_manifest(root / "ground_truth")
            resized = inference.ground_truth_mask_for_image(
                source_image,
                "logical_anomalies",
                (2, 2),
                index,
            )

            self.assertEqual(resized.dtype, np.bool_)
            np.testing.assert_array_equal(
                resized,
                np.array([[True, False], [False, False]]),
            )

    def test_missing_anomaly_mask_fails_explicitly(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "logical_anomalies/404"):
            inference.ground_truth_mask_for_image(
                Path("/dataset/test/logical_anomalies/404.png"),
                "logical_anomalies",
                (2, 2),
                {},
            )

    def test_perfect_maps_produce_perfect_pixel_and_region_metrics(self) -> None:
        samples = [
            inference.LocalizationSample(
                category="good",
                anomaly_map=np.zeros((2, 2), dtype=np.float32),
                ground_truth=np.zeros((2, 2), dtype=bool),
            ),
            inference.LocalizationSample(
                category="logical_anomalies",
                anomaly_map=np.array([[0.1, 0.2], [0.3, 1.0]], dtype=np.float32),
                ground_truth=np.array([[False, False], [False, True]]),
            ),
            inference.LocalizationSample(
                category="structural_anomalies",
                anomaly_map=np.array([[0.1, 0.9], [0.2, 0.3]], dtype=np.float32),
                ground_truth=np.array([[False, True], [False, False]]),
            ),
        ]

        report = inference.calculate_localization_report(samples)

        for category in ("logical_anomalies", "structural_anomalies"):
            task = report["tasks"][category]
            self.assertEqual(task["good_images"], 1)
            self.assertEqual(task["anomaly_images"], 1)
            self.assertEqual(task["regions"], 1)
            self.assertEqual(task["pixel_auroc"], 1.0)
            self.assertEqual(task["pixel_average_precision"], 1.0)
            self.assertAlmostEqual(task["aupro_0_30_fpr"], 1.0)

    def test_localization_rejects_anomaly_images_without_foreground(self) -> None:
        samples = [
            inference.LocalizationSample(
                category="good",
                anomaly_map=np.zeros((2, 2), dtype=np.float32),
                ground_truth=np.zeros((2, 2), dtype=bool),
            ),
            inference.LocalizationSample(
                category="logical_anomalies",
                anomaly_map=np.ones((2, 2), dtype=np.float32),
                ground_truth=np.zeros((2, 2), dtype=bool),
            ),
            inference.LocalizationSample(
                category="structural_anomalies",
                anomaly_map=np.ones((2, 2), dtype=np.float32),
                ground_truth=np.array([[True, False], [False, False]]),
            ),
        ]

        with self.assertRaisesRegex(ValueError, "logical_anomalies.*foreground"):
            inference.calculate_localization_report(samples)

    def test_inverted_maps_produce_zero_pixel_auroc_and_aupro(self) -> None:
        samples = [
            inference.LocalizationSample(
                category="good",
                anomaly_map=np.ones((2, 2), dtype=np.float32),
                ground_truth=np.zeros((2, 2), dtype=bool),
            ),
            *(
                inference.LocalizationSample(
                    category=category,
                    anomaly_map=np.array(
                        [[1.0, 1.0], [1.0, 0.0]],
                        dtype=np.float32,
                    ),
                    ground_truth=np.array(
                        [[False, False], [False, True]],
                    ),
                )
                for category in ("logical_anomalies", "structural_anomalies")
            ),
        ]

        report = inference.calculate_localization_report(samples)

        for category in ("logical_anomalies", "structural_anomalies"):
            task = report["tasks"][category]
            self.assertEqual(task["pixel_auroc"], 0.0)
            self.assertEqual(task["aupro_0_30_fpr"], 0.0)

    def test_visual_overlap_reports_macro_and_source_mask_subgroups(self) -> None:
        rows = [
            inference.VisualLocalizationCounts(
                category="good",
                image_id="good",
                source_mask_count=0,
                true_positive=0,
                false_positive=0,
                false_negative=0,
                true_negative=4,
            ),
            inference.VisualLocalizationCounts(
                category="logical_anomalies",
                image_id="logical-one",
                source_mask_count=1,
                true_positive=2,
                false_positive=0,
                false_negative=0,
                true_negative=2,
            ),
            inference.VisualLocalizationCounts(
                category="logical_anomalies",
                image_id="logical-two",
                source_mask_count=2,
                true_positive=0,
                false_positive=2,
                false_negative=2,
                true_negative=0,
            ),
            inference.VisualLocalizationCounts(
                category="structural_anomalies",
                image_id="structural",
                source_mask_count=1,
                true_positive=1,
                false_positive=0,
                false_negative=0,
                true_negative=3,
            ),
        ]

        report = inference.calculate_visual_localization_report(rows)

        logical = report["tasks"]["logical_anomalies"]
        self.assertEqual(report["color_range"], "yellow_through_red")
        self.assertEqual(logical["macro_anomaly_images"]["dice"], 0.5)
        self.assertEqual(
            logical["anomaly_subgroups"]["1_source_masks"]
            ["macro_per_image"]["dice"],
            1.0,
        )
        self.assertEqual(
            logical["anomaly_subgroups"]["2_source_masks"]
            ["macro_per_image"]["dice"],
            0.0,
        )
        self.assertEqual(
            report["per_image"]["logical_anomalies/logical-one"]["dice"],
            1.0,
        )

    def test_yellow_color_starts_at_display_score_0625(self) -> None:
        values = torch.tensor([0.6249, 0.6250]).reshape(1, 1, 1, 2)

        colors = inference.colorize_anomaly_map(values)[0, :, 0].transpose(0, 1)

        self.assertGreater(float(colors[0, 1]), float(colors[0, 0]))
        self.assertEqual(float(colors[1, 0]), float(colors[1, 1]))
        self.assertEqual(float(colors[1, 2]), 0.0)


if __name__ == "__main__":
    unittest.main()
