import json
import os
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import static_server  # noqa: E402
import auth  # noqa: E402
from static_server import DataUnavailableError, ModelArtifactError  # noqa: E402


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


class DashboardEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["DASHBOARD_USERNAME"] = "dashboard test user"
        os.environ["DASHBOARD_PASSWORD_HASH"] = auth.create_password_hash(
            "dashboard-test-password"
        )
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), static_server.DashboardHandler
        )
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"
        request = Request(
            cls.base_url + "/api/login",
            data=json.dumps(
                {
                    "username": "dashboard test user",
                    "password": "dashboard-test-password",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=3) as response:
            cls.session_cookie = response.headers["Set-Cookie"].split(";", 1)[0]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def post_json(self, path, payload):
        headers = {"Content-Type": "application/json"}
        if hasattr(self, "session_cookie"):
            headers["Cookie"] = self.session_cookie
        request = Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            response = urlopen(request, timeout=3)
        except HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))
        with response:
            return response.status, json.loads(response.read().decode("utf-8"))

    def get_json(self, path):
        request = Request(
            self.base_url + path,
            headers={"Cookie": self.session_cookie},
        )
        try:
            response = urlopen(request, timeout=3)
        except HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))
        with response:
            return response.status, json.loads(response.read().decode("utf-8"))

    def test_dashboard_and_api_require_a_valid_session(self):
        with urlopen(self.base_url + "/", timeout=3) as response:
            self.assertEqual(response.status, 200)
            self.assertTrue(response.url.endswith("/signin.html"))

        with urlopen(
            Request(
                self.base_url + "/",
                headers={"Cookie": self.session_cookie},
            ),
            timeout=3,
        ) as response:
            self.assertEqual(response.status, 200)
            self.assertTrue(response.url.endswith("/"))

        request = Request(self.base_url + "/api/dashboard")
        with self.assertRaises(HTTPError) as raised:
            urlopen(request, timeout=3)
        self.assertEqual(raised.exception.code, 401)

        self.assertEqual(self.get_json("/api/dashboard")[0], 200)

    def test_login_rejects_invalid_credentials(self):
        request = Request(
            self.base_url + "/api/login",
            data=json.dumps(
                {"username": "dashboard test user", "password": "wrong"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as raised:
            urlopen(request, timeout=3)
        self.assertEqual(raised.exception.code, 401)

    def test_logout_revokes_the_session_cookie(self):
        request = Request(
            self.base_url + "/api/login",
            data=json.dumps(
                {
                    "username": "dashboard test user",
                    "password": "dashboard-test-password",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=3) as response:
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]

        logout_request = Request(
            self.base_url + "/api/logout",
            data=b"",
            headers={"Cookie": cookie},
            method="POST",
        )
        with urlopen(logout_request, timeout=3) as response:
            self.assertEqual(
                json.loads(response.read().decode("utf-8")),
                {"authenticated": False},
            )

        protected_request = Request(
            self.base_url + "/api/dashboard",
            headers={"Cookie": cookie},
        )
        with self.assertRaises(HTTPError) as raised:
            urlopen(protected_request, timeout=3)
        self.assertEqual(raised.exception.code, 401)

    def test_health_endpoint_reports_model_readiness(self):
        with urlopen(self.base_url + "/api/health", timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))

        self.assertEqual(response.status, 200)
        self.assertEqual(payload["status"], "ready")
        self.assertEqual(payload["sensor_data"], "available")
        self.assertEqual(payload["ann_model"], "available")
        self.assertEqual(payload["forecast_models"], "available")

    def test_invalid_prediction_sequence_returns_http_400(self):
        status, response = self.post_json("/api/predict", {"observations": []})

        self.assertEqual(status, 400)
        self.assertIn("exactly 12", response["error"])

    def test_missing_ann_artifact_returns_http_503(self):
        with patch.object(
            static_server,
            "predict_ann",
            side_effect=ModelArtifactError("The trained ANN artifact is missing."),
        ):
            status, response = self.post_json(
                "/api/predict",
                {"observations": sample_observations()},
            )

        self.assertEqual(status, 503)
        self.assertIn("ANN artifact is missing", response["error"])

    def test_missing_sensor_data_returns_http_503(self):
        with patch.object(
            static_server,
            "get_latest_observations",
            side_effect=DataUnavailableError("Sensor data is unavailable."),
        ):
            try:
                urlopen(
                    Request(
                        self.base_url + "/api/dashboard",
                        headers={"Cookie": self.session_cookie},
                    ),
                    timeout=3,
                )
            except HTTPError as error:
                status = error.code
                response = json.loads(error.read().decode("utf-8"))
            else:
                self.fail("Expected missing sensor data to return HTTP 503.")

        self.assertEqual(status, 503)
        self.assertEqual(response["error"], "Sensor data is unavailable.")

    def test_missing_evaluation_report_returns_http_503(self):
        with patch.object(
            static_server,
            "build_evaluation_summary",
            side_effect=FileNotFoundError("Evaluation report is missing."),
        ):
            try:
                urlopen(
                    Request(
                        self.base_url + "/api/evaluations",
                        headers={"Cookie": self.session_cookie},
                    ),
                    timeout=3,
                )
            except HTTPError as error:
                status = error.code
                response = json.loads(error.read().decode("utf-8"))
            else:
                self.fail("Expected missing evaluation data to return HTTP 503.")

        self.assertEqual(status, 503)
        self.assertIn("Evaluation report is missing", response["error"])


if __name__ == "__main__":
    unittest.main()
