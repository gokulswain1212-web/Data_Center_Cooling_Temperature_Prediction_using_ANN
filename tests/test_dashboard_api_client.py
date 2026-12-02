from io import BytesIO
import json
import sys
import unittest
from pathlib import Path
from urllib.error import HTTPError, URLError
from unittest.mock import MagicMock, patch

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "frontend"))

from api_client import (  # noqa: E402
    DashboardAPIError,
    authenticate_dashboard,
    logout_dashboard,
    load_dashboard_snapshot,
    request_json,
    validate_evaluation_summary,
    validate_forecasts,
    validate_observations,
    validate_prediction_history,
)


def sample_observations():
    start = pd.Timestamp("2019-12-31 20:00:00")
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


def sample_forecasts(observed_at):
    return {
        "observed_at": observed_at.isoformat(),
        "forecasts": [
            {
                "horizon_minutes": horizon,
                "model_name": "Linear Regression",
                "timestamp": (
                    observed_at + pd.Timedelta(minutes=horizon)
                ).isoformat(),
                "predicted_outlet": 31.5 + horizon / 100,
            }
            for horizon in (10, 30, 60)
        ],
    }


def sample_risk(observed, predicted):
    return {
        "classification": "Unclassified",
        "provisional": True,
        "observed_outlet": observed,
        "predicted_outlet": predicted,
        "temperature_difference": predicted - observed,
        "thresholds": None,
        "reason": "No engineering thresholds are configured.",
    }


def sample_evaluations():
    return {
        "evaluation_method": "Chronological expanding-window walk-forward validation.",
        "fold_count": 5,
        "test_period_start": "2019-08-13 12:10:00",
        "test_period_end": "2019-12-31 22:50:00",
        "target": "Mean outlet air temperature (°C)",
        "window_size": 12,
        "model_comparison": [
            {"model": model, "mae": 0.15, "rmse": 0.26, "r2": 0.96}
            for model in ("Linear Regression", "Random Forest", "ANN MLP")
        ],
        "multi_step": [
            {
                "horizon_minutes": horizon,
                "model": model,
                "mae": 0.15,
                "rmse": 0.26,
                "r2": 0.96,
            }
            for horizon in (10, 30, 60)
            for model in ("Linear Regression", "ANN MLP")
        ],
    }


class DashboardAPIClientTests(unittest.TestCase):
    def test_signin_client_returns_backend_session_cookie(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b'{"authenticated": true}'
        response.headers.get.return_value = (
            "dashboard_session=opaque-token; Path=/; HttpOnly; SameSite=Strict"
        )

        with patch("api_client.urlopen", return_value=response):
            cookie = authenticate_dashboard(
                "http://127.0.0.1:8080",
                "test user",
                "test password",
            )

        self.assertEqual(cookie, "dashboard_session=opaque-token")

    def test_logout_client_sends_the_session_cookie(self):
        with patch(
            "api_client.request_json",
            return_value={"authenticated": False},
        ) as request:
            result = logout_dashboard(
                "http://127.0.0.1:8080",
                "dashboard_session=opaque-token",
            )

        self.assertEqual(result, {"authenticated": False})
        self.assertEqual(request.call_args.kwargs["cookie"], "dashboard_session=opaque-token")

    def test_validates_exactly_12_chronological_observations(self):
        rows = validate_observations({"observations": sample_observations()})

        self.assertEqual(len(rows), 12)
        self.assertEqual(
            list(rows[0]),
            ["timestamp", "inlet", "outlet", "power"],
        )
        self.assertEqual(
            rows[-1]["timestamp"] - rows[0]["timestamp"],
            pd.Timedelta(minutes=110),
        )

        with self.assertRaisesRegex(DashboardAPIError, "exactly 12"):
            validate_observations({"observations": sample_observations()[:-1]})

    def test_loads_actual_observations_and_both_prediction_types(self):
        observations = sample_observations()
        observed_at = pd.Timestamp(observations[-1]["timestamp"])
        dashboard = {
            "timestamp": observations[-1]["timestamp"],
            "inlet": observations[-1]["inlet"],
            "outlet": observations[-1]["outlet"],
            "power": observations[-1]["power"],
        }
        history = {"observations": observations[-3:]}
        ann_prediction = {
            "horizon_minutes": 10,
            "model_name": "ANN MLP",
            "timestamp": (observed_at + pd.Timedelta(minutes=10)).isoformat(),
            "predicted_outlet": 32.25,
            "risk": sample_risk(observations[-1]["outlet"], 32.25),
        }
        responses = {
            "/api/dashboard": dashboard,
            "/api/observations": {"observations": observations},
            "/api/history?limit=1008": history,
            "/api/forecast": sample_forecasts(observed_at),
            "/api/predict": ann_prediction,
        }
        posted_payloads = []

        def fake_request(
            _base_url, path, method="GET", payload=None, timeout=8, cookie=None
        ):
            if method == "POST":
                posted_payloads.append(payload)
                json.dumps(payload, allow_nan=False)
            return responses[path]

        with patch("api_client.request_json", side_effect=fake_request):
            snapshot = load_dashboard_snapshot("http://127.0.0.1:8080")

        self.assertEqual(len(snapshot["observations"]), 12)
        self.assertEqual(
            [row["horizon_minutes"] for row in snapshot["forecasts"]],
            [10, 30, 60],
        )
        self.assertTrue(
            all(
                row["model_name"] == "Linear Regression"
                for row in snapshot["forecasts"]
            )
        )
        self.assertEqual(snapshot["ann_prediction"]["model_name"], "ANN MLP")
        self.assertEqual(
            snapshot["ann_prediction"]["risk"]["classification"],
            "Unclassified",
        )
        self.assertEqual(len(posted_payloads), 2)
        self.assertEqual(len(posted_payloads[0]["observations"]), 12)
        self.assertEqual(
            posted_payloads[0]["observations"][0]["timestamp"],
            observations[0]["timestamp"],
        )

    def test_rejects_malformed_forecast_horizon_and_model(self):
        observed_at = pd.Timestamp("2019-12-31 21:50:00")
        response = sample_forecasts(observed_at)
        response["forecasts"][1]["horizon_minutes"] = 10

        with self.assertRaisesRegex(DashboardAPIError, "wrong 30-minute horizon"):
            validate_forecasts(response, observed_at)

    def test_reports_server_unavailability(self):
        with patch("api_client.urlopen", side_effect=URLError("connection refused")):
            with self.assertRaisesRegex(DashboardAPIError, "Could not reach"):
                request_json("http://127.0.0.1:8080", "/api/dashboard")

    def test_validates_model_and_horizon_evaluation_metrics(self):
        summary = validate_evaluation_summary(sample_evaluations())

        self.assertEqual(summary["fold_count"], 5)
        self.assertEqual(len(summary["model_comparison"]), 3)
        self.assertEqual(len(summary["multi_step"]), 6)

        invalid = sample_evaluations()
        invalid["multi_step"].pop()
        with self.assertRaisesRegex(DashboardAPIError, "both models at all horizons"):
            validate_evaluation_summary(invalid)

    def test_validates_chronological_actual_prediction_history(self):
        rows = [
            {"timestamp": "2019-12-31 21:00:00", "actual": 41.0, "predicted": 41.2},
            {"timestamp": "2019-12-31 21:10:00", "actual": 42.0, "predicted": 41.9},
        ]
        parsed = validate_prediction_history(rows)
        self.assertEqual(parsed[0]["timestamp"], pd.Timestamp(rows[0]["timestamp"]))

        rows[1]["timestamp"] = rows[0]["timestamp"]
        with self.assertRaisesRegex(DashboardAPIError, "strictly chronological"):
            validate_prediction_history(rows)

    def test_surfaces_backend_errors_for_missing_data_or_model_artifacts(self):
        for detail in (
            "Sensor data is unavailable.",
            "The trained forecast model artifact is missing.",
        ):
            error_body = json.dumps({"error": detail}).encode("utf-8")
            http_error = HTTPError(
                "http://127.0.0.1:8080/api/forecast",
                503,
                "Service Unavailable",
                {},
                BytesIO(error_body),
            )
            with self.subTest(detail=detail):
                with patch("api_client.urlopen", side_effect=http_error):
                    with self.assertRaisesRegex(DashboardAPIError, detail):
                        request_json("http://127.0.0.1:8080", "/api/forecast")


if __name__ == "__main__":
    unittest.main()
