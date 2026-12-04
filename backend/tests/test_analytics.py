import unittest

from app.services.analytics import median_inference_ms, validation_metrics


class AnalyticsMetricTests(unittest.TestCase):
    def test_extracts_ultralytics_validation_metrics_and_calculates_f1(self):
        metrics = validation_metrics({
            "metrics/precision(B)": 0.4,
            "metrics/recall(B)": 0.6,
            "metrics/mAP50(B)": 0.35,
            "metrics/mAP50-95(B)": 0.13,
        })

        self.assertEqual(metrics, {
            "precision": 0.4,
            "recall": 0.6,
            "f1": 0.48,
            "map50": 0.35,
            "map50_95": 0.13,
        })

    def test_omits_non_numeric_and_non_finite_metrics(self):
        metrics = validation_metrics({
            "metrics/precision(B)": float("nan"),
            "metrics/recall(B)": "0.5",
        })

        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["f1"])

    def test_median_uses_even_and_odd_scan_counts(self):
        self.assertEqual(median_inference_ms([90, 110, 150]), 110)
        self.assertEqual(median_inference_ms([90, 110]), 100)
        self.assertIsNone(median_inference_ms([]))


if __name__ == "__main__":
    unittest.main()
