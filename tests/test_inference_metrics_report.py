from __future__ import annotations

import unittest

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


if __name__ == "__main__":
    unittest.main()
