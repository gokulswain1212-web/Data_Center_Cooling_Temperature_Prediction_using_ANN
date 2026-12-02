import sys
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import static_server  # noqa: E402
from static_server import (  # noqa: E402
    APIValidationError,
    ModelArtifactError,
    RiskConfigurationError,
    build_feature_vector,
    build_evaluation_summary,
    cooling_risk_assessment,
    load_model_bundle,
    validate_observations,
)
from train_forecast_models import build_horizon_sequences  # noqa: E402
from train import aggregate_sensor_rows  # noqa: E402


def sample_observations():
    start = pd.Timestamp("2019-10-01 00:00:00")
    return [
        {
            "timestamp": (start + pd.Timedelta(minutes=10 * index)).isoformat(
                sep=" "
            ),
            "inlet": 20 + index,
            "outlet": 30 + index,
            "power": 100 + index,
        }
        for index in range(12)
    ]


class ForecastInputTests(unittest.TestCase):
    def test_risk_remains_unclassified_without_operator_thresholds(self):
        with patch.dict(os.environ, {}, clear=True):
            assessment = cooling_risk_assessment(42.0, 42.5)

        self.assertEqual(assessment["classification"], "Unclassified")
        self.assertEqual(assessment["temperature_difference"], 0.5)
        self.assertIsNone(assessment["thresholds"])
        self.assertFalse(assessment["provisional"])
        self.assertIn("No engineering thresholds", assessment["reason"])

    def test_provisional_risk_thresholds_are_configurable_and_validated(self):
        with patch.dict(
            os.environ,
            {
                "COOLING_OUTLET_WARNING_C": "44",
                "COOLING_OUTLET_CRITICAL_C": "48",
            },
            clear=True,
        ):
            assessment = cooling_risk_assessment(43.0, 48.0)
        self.assertEqual(assessment["classification"], "High")
        self.assertTrue(assessment["provisional"])
        self.assertEqual(assessment["thresholds"]["critical_c"], 48.0)

        with patch.dict(
            os.environ,
            {
                "COOLING_OUTLET_WARNING_C": "48",
                "COOLING_OUTLET_CRITICAL_C": "44",
            },
            clear=True,
        ):
            with self.assertRaises(RiskConfigurationError):
                cooling_risk_assessment(43.0, 45.0)

        with patch.dict(
            os.environ,
            {"COOLING_OUTLET_WARNING_C": "invalid"},
            clear=True,
        ):
            with self.assertRaises(RiskConfigurationError):
                cooling_risk_assessment(43.0, 45.0)

    def test_evaluation_summary_uses_existing_walk_forward_reports(self):
        summary = build_evaluation_summary()

        self.assertEqual(summary["fold_count"], 5)
        self.assertEqual(
            {row["model"] for row in summary["model_comparison"]},
            {"Linear Regression", "Random Forest", "ANN MLP"},
        )
        self.assertEqual(len(summary["multi_step"]), 6)
        self.assertIn("training fold", summary["evaluation_method"])

    def test_missing_forecast_model_artifact_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.object(
                static_server, "FORECAST_MODEL_DIR", Path(temporary_directory)
            ), patch.dict(static_server._model_cache, {}, clear=True):
                with self.assertRaisesRegex(ModelArtifactError, "models are missing"):
                    load_model_bundle(10)

    def test_sensor_aggregation_matches_numeric_stack_mean(self):
        readings = pd.DataFrame(
            {
                "sensor_a": [1.0, 2.0],
                "sensor_b": ["3.0", "invalid"],
                "sensor_c": [None, 6.0],
            }
        )
        expected = (
            pd.to_numeric(readings.stack(), errors="coerce")
            .groupby(level=0)
            .mean()
        )

        actual = aggregate_sensor_rows(readings)

        np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy())

    def test_accepts_12_ordered_rows_and_preserves_feature_order(self):
        observations = validate_observations(
            {"observations": sample_observations()}
        )

        matrix = build_feature_vector(observations)

        self.assertEqual(matrix.shape, (1, 36))
        np.testing.assert_array_equal(matrix[0, :6], [20, 30, 100, 21, 31, 101])

    def test_rejects_wrong_observation_count(self):
        with self.assertRaisesRegex(APIValidationError, "exactly 12"):
            validate_observations({"observations": sample_observations()[:-1]})

    def test_rejects_missing_or_non_numeric_features(self):
        rows = sample_observations()
        del rows[4]["power"]
        with self.assertRaisesRegex(APIValidationError, "missing fields: power"):
            validate_observations({"observations": rows})

        rows = sample_observations()
        rows[4]["power"] = "104"
        with self.assertRaisesRegex(APIValidationError, "must be numeric"):
            validate_observations({"observations": rows})

    def test_rejects_boolean_and_non_finite_feature_values(self):
        for invalid_value in (True, float("nan"), float("inf")):
            rows = sample_observations()
            rows[4]["power"] = invalid_value
            with self.subTest(value=invalid_value):
                with self.assertRaises(APIValidationError):
                    validate_observations({"observations": rows})

    def test_rejects_non_chronological_or_irregular_timestamps(self):
        rows = sample_observations()
        rows[6]["timestamp"] = rows[5]["timestamp"]
        with self.assertRaisesRegex(APIValidationError, "strictly chronological"):
            validate_observations({"observations": rows})

        rows = sample_observations()
        rows[6]["timestamp"] = (
            pd.Timestamp(rows[6]["timestamp"]) + pd.Timedelta(minutes=5)
        ).isoformat(sep=" ")
        with self.assertRaisesRegex(APIValidationError, "exactly 10 minutes"):
            validate_observations({"observations": rows})

    def test_direct_horizon_target_uses_the_exact_future_timestamp(self):
        timestamps = pd.date_range("2019-10-01", periods=15, freq="10min")
        data = pd.DataFrame(
            {
                "inlet": np.arange(15, dtype=np.float32),
                "outlet": np.arange(100, 115, dtype=np.float32),
                "power": np.arange(200, 215, dtype=np.float32),
            },
            index=timestamps,
        )

        features, target, target_times = build_horizon_sequences(data, 30)

        self.assertEqual(features.shape, (1, 36))
        self.assertEqual(target[0], 114)
        self.assertEqual(target_times[0], timestamps[14])

    def test_direct_horizon_skips_windows_with_missing_timestamps(self):
        timestamps = pd.date_range("2019-10-01", periods=23, freq="10min")
        timestamps = timestamps.delete(5)
        data = pd.DataFrame(
            {
                "inlet": np.arange(len(timestamps), dtype=np.float32),
                "outlet": np.arange(100, 100 + len(timestamps), dtype=np.float32),
                "power": np.arange(200, 200 + len(timestamps), dtype=np.float32),
            },
            index=timestamps,
        )

        features, target, target_times = build_horizon_sequences(data, 30)

        self.assertEqual(len(features), 3)
        self.assertEqual(target_times[0], timestamps[19])
        self.assertEqual(target[0], data.loc[timestamps[19], "outlet"])


if __name__ == "__main__":
    unittest.main()
