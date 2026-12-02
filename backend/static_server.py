import json
import math
import mimetypes
import os
import pickle
import threading
import logging
from http.cookies import CookieError, SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd

from train_forecast_models import (
    FEATURE_NAMES,
    WINDOW_SIZE,
    load_sensor_data,
)
from auth import (
    AuthenticationConfigurationError,
    create_session,
    is_valid_session,
    revoke_session,
    verify_credentials,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MODEL_DIR = PROJECT_ROOT / "backend" / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FORECAST_MODEL_DIR = MODEL_DIR / "forecast_horizons"
HORIZONS_MINUTES = (10, 30, 60)
INTERVAL = pd.Timedelta(minutes=10)
MAX_HISTORY_ROWS = 4320
MAX_REQUEST_BYTES = 65536
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
SESSION_COOKIE_NAME = "dashboard_session"

LOGGER = logging.getLogger("data-center-dashboard")

_sensor_data_cache = None
_model_cache = {}
_sensor_data_lock = threading.Lock()


class APIValidationError(ValueError):
    """The request contains missing or invalid observation data."""


class DataUnavailableError(RuntimeError):
    """The requested forecast cannot be produced from available sensor data."""


class ModelArtifactError(RuntimeError):
    """A saved model artifact is missing or incompatible with inference."""


class RiskConfigurationError(ValueError):
    """Configured cooling thresholds are invalid."""


def sanitize_json(value):
    if isinstance(value, dict):
        return {key: sanitize_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_json(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.floating, np.integer)):
        return sanitize_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def get_sensor_data():
    global _sensor_data_cache
    if _sensor_data_cache is None:
        with _sensor_data_lock:
            if _sensor_data_cache is None:
                try:
                    _sensor_data_cache = load_sensor_data()
                except FileNotFoundError as error:
                    raise DataUnavailableError(
                        "Sensor datasets are unavailable. Check the files in data/raw/."
                    ) from error
                except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
                    raise DataUnavailableError(
                        "Sensor datasets could not be read. Check the files in data/raw/."
                    ) from error
                except ValueError as error:
                    raise DataUnavailableError(
                        f"Sensor datasets are invalid: {error}"
                    ) from error
    return _sensor_data_cache


def observations_from_frame(frame):
    return [
        {
            "timestamp": timestamp,
            "inlet": float(row["inlet"]),
            "outlet": float(row["outlet"]),
            "power": float(row["power"]),
        }
        for timestamp, row in frame.iterrows()
    ]


def get_latest_observations():
    data = get_sensor_data()
    if len(data) < WINDOW_SIZE:
        raise DataUnavailableError(
            f"At least {WINDOW_SIZE} complete observations are required."
        )

    recent = data.loc[:, list(FEATURE_NAMES)].tail(WINDOW_SIZE)
    if not (recent.index.to_series().diff().dropna() == INTERVAL).all():
        raise DataUnavailableError(
            "The latest 12 observations are not all exactly 10 minutes apart."
        )
    return observations_from_frame(recent)


def validate_observations(payload):
    if not isinstance(payload, dict) or set(payload) != {"observations"}:
        raise APIValidationError(
            "Request JSON must contain only an 'observations' array."
        )
    rows = payload["observations"]
    if not isinstance(rows, list) or len(rows) != WINDOW_SIZE:
        raise APIValidationError(
            f"'observations' must contain exactly {WINDOW_SIZE} chronological rows."
        )

    required_keys = {"timestamp", *FEATURE_NAMES}
    validated = []
    for row_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise APIValidationError(f"Observation {row_number} must be an object.")
        if set(row) != required_keys:
            missing = sorted(required_keys - set(row))
            unexpected = sorted(set(row) - required_keys)
            details = []
            if missing:
                details.append(f"missing fields: {', '.join(missing)}")
            if unexpected:
                details.append(f"unexpected fields: {', '.join(unexpected)}")
            raise APIValidationError(
                f"Observation {row_number} has invalid fields ({'; '.join(details)})."
            )

        timestamp_value = row["timestamp"]
        if not isinstance(timestamp_value, str):
            raise APIValidationError(
                f"Observation {row_number} timestamp must be an ISO date-time string."
            )
        try:
            timestamp = pd.Timestamp(timestamp_value)
        except (TypeError, ValueError, OverflowError) as error:
            raise APIValidationError(
                f"Observation {row_number} has an invalid timestamp."
            ) from error
        if pd.isna(timestamp) or timestamp.tzinfo is not None:
            raise APIValidationError(
                f"Observation {row_number} timestamp must be a valid timezone-naive value."
            )

        validated_row = {"timestamp": timestamp}
        for feature in FEATURE_NAMES:
            value = row[feature]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise APIValidationError(
                    f"Observation {row_number} field '{feature}' must be numeric."
                )
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise APIValidationError(
                    f"Observation {row_number} field '{feature}' must be finite."
                )
            validated_row[feature] = numeric_value
        validated.append(validated_row)

    timestamps = [row["timestamp"] for row in validated]
    for index in range(1, len(timestamps)):
        if timestamps[index] <= timestamps[index - 1]:
            raise APIValidationError(
                "Observation timestamps must be strictly chronological."
            )
        if timestamps[index] - timestamps[index - 1] != INTERVAL:
            raise APIValidationError(
                "Observation timestamps must be exactly 10 minutes apart."
            )
    return validated


def build_feature_vector(observations):
    values = [
        [observation[name] for name in FEATURE_NAMES]
        for observation in observations
    ]
    return np.asarray(values, dtype=np.float64).reshape(1, -1)


def load_model_bundle(horizon_minutes):
    if horizon_minutes in _model_cache:
        return _model_cache[horizon_minutes]

    model_path = FORECAST_MODEL_DIR / f"horizon_{horizon_minutes}_minutes.joblib"
    if not model_path.is_file():
        raise ModelArtifactError(
            "The direct forecast models are missing. "
            "Run python backend/train_forecast_models.py."
        )
    try:
        bundle = joblib.load(model_path)
    except (
        OSError, EOFError, ValueError, KeyError, AttributeError, ImportError,
        TypeError, pickle.UnpicklingError,
    ) as error:
        raise ModelArtifactError(
            f"The saved {horizon_minutes}-minute model artifact could not be loaded."
        ) from error

    expected_features = WINDOW_SIZE * len(FEATURE_NAMES)
    if (
        not isinstance(bundle, dict)
        or
        bundle.get("model_name") != "Linear Regression"
        or bundle.get("horizon_minutes") != horizon_minutes
        or bundle.get("window_size") != WINDOW_SIZE
        or bundle.get("feature_names") != list(FEATURE_NAMES)
        or getattr(bundle.get("model"), "n_features_in_", None) != expected_features
        or getattr(bundle.get("feature_scaler"), "n_features_in_", None)
        != expected_features
    ):
        raise ModelArtifactError(
            f"The saved {horizon_minutes}-minute model has incompatible input metadata."
        )

    _model_cache[horizon_minutes] = bundle
    return bundle


def load_ann_bundle():
    cache_key = "ann_10"
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    paths = (
        MODEL_DIR / "outlet_temperature_model.joblib",
        MODEL_DIR / "feature_scaler.joblib",
        MODEL_DIR / "target_scaler.joblib",
    )
    if not all(path.is_file() for path in paths):
        raise ModelArtifactError(
            "The trained 10-minute ANN artifacts are missing. Run backend/train.py."
        )
    try:
        bundle = {
            "model": joblib.load(paths[0]),
            "feature_scaler": joblib.load(paths[1]),
            "target_scaler": joblib.load(paths[2]),
            "model_name": "ANN MLP",
            "horizon_minutes": 10,
            "window_size": WINDOW_SIZE,
            "feature_names": list(FEATURE_NAMES),
        }
    except (
        OSError, EOFError, ValueError, KeyError, AttributeError, ImportError,
        TypeError, pickle.UnpicklingError,
    ) as error:
        raise ModelArtifactError(
            "The saved 10-minute ANN artifacts could not be loaded."
        ) from error

    expected_features = WINDOW_SIZE * len(FEATURE_NAMES)
    if (
        getattr(bundle["model"], "n_features_in_", None) != expected_features
        or getattr(bundle["feature_scaler"], "n_features_in_", None)
        != expected_features
        or getattr(bundle["target_scaler"], "n_features_in_", None) != 1
    ):
        raise ModelArtifactError(
            "The saved 10-minute ANN has incompatible input metadata."
        )
    _model_cache[cache_key] = bundle
    return bundle


def predict_with_bundle(observations, horizon_minutes, bundle):
    try:
        feature_vector = build_feature_vector(observations)
        scaled_features = bundle["feature_scaler"].transform(feature_vector)
        scaled_prediction = bundle["model"].predict(scaled_features).reshape(-1, 1)
        prediction = float(
            bundle["target_scaler"].inverse_transform(scaled_prediction)[0, 0]
        )
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ModelArtifactError("A saved model artifact is incompatible with inference.") from error
    if not math.isfinite(prediction):
        raise ModelArtifactError("A saved model returned a non-finite prediction.")
    forecast_timestamp = (
        observations[-1]["timestamp"]
        + pd.Timedelta(minutes=horizon_minutes)
    )
    return {
        "horizon_minutes": horizon_minutes,
        "model_name": bundle["model_name"],
        "timestamp": forecast_timestamp.isoformat(),
        "predicted_outlet": prediction,
    }


def predict_horizon(observations, horizon_minutes):
    bundle = load_model_bundle(horizon_minutes)
    return predict_with_bundle(observations, horizon_minutes, bundle)


def predict_ann(observations):
    return predict_with_bundle(observations, 10, load_ann_bundle())


def cooling_risk_assessment(observed_outlet, predicted_outlet):
    warning_value = os.environ.get("COOLING_OUTLET_WARNING_C", "").strip()
    critical_value = os.environ.get("COOLING_OUTLET_CRITICAL_C", "").strip()
    delta = predicted_outlet - observed_outlet
    thresholds = None
    warning = None
    critical = None
    if warning_value and critical_value:
        try:
            warning = float(warning_value)
            critical = float(critical_value)
        except ValueError as error:
            raise RiskConfigurationError(
                "Cooling thresholds must be numeric Celsius values."
            ) from error
        if (
            not math.isfinite(warning)
            or not math.isfinite(critical)
            or critical <= warning
        ):
            raise RiskConfigurationError(
                "The critical cooling threshold must be finite and greater "
                "than the warning threshold."
            )
    elif warning_value or critical_value:
        configured_value = warning_value or critical_value
        try:
            parsed_value = float(configured_value)
        except ValueError as error:
            raise RiskConfigurationError(
                "Cooling thresholds must be numeric Celsius values."
            ) from error
        if not math.isfinite(parsed_value):
            raise RiskConfigurationError(
                "Configured cooling thresholds must be finite Celsius values."
            )

    if warning is not None and critical is not None:
        thresholds = {"warning_c": warning, "critical_c": critical}
        if predicted_outlet >= critical:
            classification = "High"
            reason = (
                f"Predicted outlet temperature {predicted_outlet:.2f} °C is at "
                f"or above the provisional critical threshold of {critical:.2f} °C."
            )
        elif predicted_outlet >= warning:
            classification = "Elevated"
            reason = (
                f"Predicted outlet temperature {predicted_outlet:.2f} °C is at "
                f"or above the provisional warning threshold of {warning:.2f} °C."
            )
        else:
            classification = "Normal"
            reason = (
                f"Predicted outlet temperature {predicted_outlet:.2f} °C is below "
                f"the provisional warning threshold of {warning:.2f} °C."
            )
    else:
        classification = "Unclassified"
        if warning is None and critical is None and (warning_value or critical_value):
            reason = (
                "Both provisional cooling thresholds must be configured before "
                "a risk classification can be calculated."
            )
        else:
            reason = (
                "No engineering thresholds are configured. Risk is unclassified; "
                "this prediction does not indicate equipment failure."
            )

    return {
        "classification": classification,
        "provisional": thresholds is not None,
        "observed_outlet": observed_outlet,
        "predicted_outlet": predicted_outlet,
        "temperature_difference": delta,
        "thresholds": thresholds,
        "reason": reason,
    }


def create_forecast(observations):
    return {
        "observed_at": observations[-1]["timestamp"].isoformat(),
        "forecasts": [
            predict_horizon(observations, horizon)
            for horizon in HORIZONS_MINUTES
        ],
    }


def build_evaluation_summary():
    comparison_path = REPORT_DIR / "model_comparison" / "model_comparison.csv"
    multistep_path = REPORT_DIR / "multi_step_forecasting" / "multi_step_results.csv"
    for path in (comparison_path, multistep_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Evaluation report is missing: {path.name}. "
                "Run the corresponding backend evaluation script."
            )

    try:
        comparison = pd.read_csv(comparison_path)
        multistep = pd.read_csv(multistep_path)
    except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise DataUnavailableError("Evaluation reports could not be read.") from error
    required_comparison = {"model", "fold", "test_start", "test_end", "mae", "rmse", "r2"}
    required_multistep = {
        "horizon_minutes", "model", "fold", "test_start", "test_end",
        "mae", "rmse", "r2",
    }
    if not required_comparison.issubset(comparison.columns):
        raise DataUnavailableError("The model-comparison report has an invalid schema.")
    if not required_multistep.issubset(multistep.columns):
        raise DataUnavailableError("The multi-step evaluation report has an invalid schema.")

    comparison_average = comparison.loc[
        comparison["fold"].astype(str) == "Average"
    ]
    multistep_average = multistep.loc[
        multistep["fold"].astype(str) == "Average"
    ]
    comparison_folds = comparison.loc[
        comparison["fold"].astype(str) != "Average"
    ]
    if comparison_average.empty or multistep_average.empty or comparison_folds.empty:
        raise DataUnavailableError("Evaluation reports contain no usable metrics.")

    test_starts = pd.to_datetime(comparison_folds["test_start"], errors="coerce").dropna()
    test_ends = pd.to_datetime(comparison_folds["test_end"], errors="coerce").dropna()
    if test_starts.empty or test_ends.empty:
        raise DataUnavailableError("Evaluation reports do not contain valid test timestamps.")
    if set(comparison_average["model"]) != {
        "Linear Regression", "Random Forest", "ANN MLP"
    }:
        raise DataUnavailableError(
            "The model-comparison report must contain LR, Random Forest, and ANN results."
        )
    expected_horizons = {
        (horizon, model)
        for horizon in HORIZONS_MINUTES
        for model in ("Linear Regression", "ANN MLP")
    }
    if set(zip(multistep_average["horizon_minutes"], multistep_average["model"])) != expected_horizons:
        raise DataUnavailableError(
            "The multi-step report must contain LR and ANN metrics for all three horizons."
        )

    def metric_rows(frame, include_horizon=False):
        columns = ["model", "mae", "rmse", "r2"]
        if include_horizon:
            columns.insert(0, "horizon_minutes")
        selected = frame.loc[:, columns].copy()
        selected["mae"] = pd.to_numeric(selected["mae"], errors="coerce")
        selected["rmse"] = pd.to_numeric(selected["rmse"], errors="coerce")
        selected["r2"] = pd.to_numeric(selected["r2"], errors="coerce")
        metric_values = selected[["mae", "rmse", "r2"]].to_numpy(dtype=float)
        if not np.isfinite(metric_values).all() or (metric_values[:, :2] < 0).any():
            raise DataUnavailableError("Evaluation reports contain invalid metric values.")
        return selected.to_dict(orient="records")

    return {
        "evaluation_method": (
            "Chronological expanding-window walk-forward validation; "
            "preprocessing is fitted on each training fold only."
        ),
        "fold_count": int(comparison_folds["fold"].nunique()),
        "test_period_start": test_starts.min().isoformat(sep=" "),
        "test_period_end": test_ends.max().isoformat(sep=" "),
        "target": "Mean outlet air temperature (°C)",
        "window_size": WINDOW_SIZE,
        "model_comparison": metric_rows(comparison_average),
        "multi_step": metric_rows(multistep_average, include_horizon=True),
    }


def read_csv_records(path):
    if not path.is_file():
        return []
    frame = pd.read_csv(path)
    return frame.where(pd.notna(frame), None).to_dict(orient="records")


def read_prediction_records(path):
    if not path.is_file():
        raise FileNotFoundError(
            "The ANN holdout prediction report is missing. Run backend/train.py."
        )
    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise DataUnavailableError(
            "The ANN holdout prediction report could not be read."
        ) from error
    required_columns = {"timestamp", "actual", "predicted"}
    if not required_columns.issubset(frame.columns) or frame.empty:
        raise DataUnavailableError(
            "The ANN holdout prediction report has an invalid or empty schema."
        )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame["actual"] = pd.to_numeric(frame["actual"], errors="coerce")
    frame["predicted"] = pd.to_numeric(frame["predicted"], errors="coerce")
    if (
        frame[["timestamp", "actual", "predicted"]].isna().any().any()
        or not np.isfinite(frame[["actual", "predicted"]].to_numpy(dtype=float)).all()
        or not frame["timestamp"].is_monotonic_increasing
        or frame["timestamp"].duplicated().any()
    ):
        raise DataUnavailableError(
            "The ANN holdout prediction report contains invalid or unordered data."
        )
    return frame.to_dict(orient="records")


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def send_json(self, payload, status=200):
        body = json.dumps(sanitize_json(payload), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            LOGGER.debug("Client disconnected before the response was delivered.")

    def session_token(self):
        cookie_header = self.headers.get("Cookie", "")
        cookie = SimpleCookie()
        try:
            cookie.load(cookie_header)
        except CookieError:
            return None
        morsel = cookie.get(SESSION_COOKIE_NAME)
        return morsel.value if morsel else None

    def authenticated(self):
        return is_valid_session(self.session_token())

    def send_redirect(self, location):
        self.send_response(303)
        self.send_header("Location", location)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def send_session_cookie(self, token, max_age):
        cookie = (
            f"{SESSION_COOKIE_NAME}={token}; Path=/; HttpOnly; "
            f"SameSite=Strict; Max-Age={max_age}"
        )
        if os.environ.get("DASHBOARD_COOKIE_SECURE", "").lower() == "true":
            cookie += "; Secure"
        self.send_header("Set-Cookie", cookie)

    def handle_login(self):
        origin = self.headers.get("Origin")
        host = self.headers.get("Host")
        if origin and host and urlparse(origin).netloc != host:
            self.send_json({"error": "Login request origin is invalid."}, status=403)
            return
        try:
            payload = self.read_json_body()
            if (
                not isinstance(payload, dict)
                or set(payload) != {"username", "password"}
                or not isinstance(payload["username"], str)
                or not isinstance(payload["password"], str)
                or len(payload["username"]) > 256
                or len(payload["password"]) > 1024
            ):
                raise APIValidationError(
                    "Login JSON must contain a username and password."
                )
            if not verify_credentials(payload["username"], payload["password"]):
                self.send_json({"error": "Incorrect username or password."}, status=401)
                return
            token = create_session(payload["username"])
        except APIValidationError as error:
            self.send_json({"error": str(error)}, status=400)
            return
        except AuthenticationConfigurationError as error:
            self.send_json({"error": str(error)}, status=503)
            return

        body = json.dumps({"authenticated": True}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_session_cookie(token, 8 * 60 * 60)
        self.end_headers()
        self.wfile.write(body)

    def health_payload(self):
        sensor_available = True
        try:
            get_sensor_data()
        except (DataUnavailableError, FileNotFoundError, OSError):
            sensor_available = False

        ann_available = all(
            (MODEL_DIR / name).is_file()
            for name in (
                "outlet_temperature_model.joblib",
                "feature_scaler.joblib",
                "target_scaler.joblib",
            )
        )
        forecasts_available = all(
            (FORECAST_MODEL_DIR / f"horizon_{horizon}_minutes.joblib").is_file()
            for horizon in HORIZONS_MINUTES
        )
        ready = sensor_available and ann_available and forecasts_available
        return {
            "status": "ready" if ready else "degraded",
            "sensor_data": "available" if sensor_available else "unavailable",
            "ann_model": "available" if ann_available else "missing",
            "forecast_models": "available" if forecasts_available else "missing",
        }, ready

    def read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise APIValidationError("Content-Length must be a valid integer.") from error
        if length <= 0:
            raise APIValidationError("A JSON request body is required.")
        if length > MAX_REQUEST_BYTES:
            raise APIValidationError("The JSON request body is too large.")
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise APIValidationError("Request body must contain valid JSON.") from error

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/signin.html", "/login.css", "/login.js", "/cooling-room.svg"):
            if path == "/signin.html" and self.authenticated():
                self.send_redirect("/")
                return
        elif path == "/api/health":
            pass
        elif not self.authenticated():
            if path.startswith("/api/"):
                self.send_json({"error": "Sign in is required."}, status=401)
            else:
                self.send_redirect("/signin.html")
            return

        try:
            if path == "/api/health":
                payload, ready = self.health_payload()
                self.send_json(payload, status=200 if ready else 503)
                return

            if path == "/api/dashboard":
                observations = get_latest_observations()
                latest = observations[-1]
                self.send_json(
                    {
                        "timestamp": latest["timestamp"],
                        "inlet": latest["inlet"],
                        "outlet": latest["outlet"],
                        "power": latest["power"],
                    }
                )
                return

            if path == "/api/observations":
                self.send_json({"observations": get_latest_observations()})
                return

            if path == "/api/forecast":
                self.send_json(create_forecast(get_latest_observations()))
                return

            if path == "/api/history":
                query = parse_qs(parsed.query)
                try:
                    limit = int(query.get("limit", ["144"])[0])
                except ValueError:
                    self.send_json(
                        {"error": "'limit' must be a positive integer."}, status=400
                    )
                    return
                if limit < 1 or limit > MAX_HISTORY_ROWS:
                    self.send_json(
                        {
                            "error": (
                                f"'limit' must be between 1 and {MAX_HISTORY_ROWS}."
                            )
                        },
                        status=400,
                    )
                    return
                self.send_json(
                    {"observations": observations_from_frame(get_sensor_data().tail(limit))}
                )
                return

            if path == "/api/predictions":
                predictions = read_prediction_records(
                    MODEL_DIR / "test_predictions.csv"
                )
                self.send_json(predictions[-3000:])
                return

            if path == "/api/model-comparison":
                comparison_path = REPORT_DIR / "model_comparison" / "model_comparison.csv"
                self.send_json(read_csv_records(comparison_path))
                return

            if path == "/api/multi-step":
                multi_path = REPORT_DIR / "multi_step_forecasting" / "multi_step_results.csv"
                self.send_json(read_csv_records(multi_path))
                return

            if path == "/api/evaluations":
                self.send_json(build_evaluation_summary())
                return

            if path == "/":
                path = "/index.html"

            frontend_root = FRONTEND_DIR.resolve()
            file_path = (frontend_root / path.lstrip("/")).resolve()
            try:
                file_path.relative_to(frontend_root)
            except ValueError:
                self.send_error(404)
                return
            if not file_path.is_file():
                self.send_error(404)
                return

            body = file_path.read_bytes()
            content_type = mimetypes.guess_type(str(file_path))[0]
            self.send_response(200)
            self.send_header(
                "Content-Type", content_type or "application/octet-stream"
            )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except DataUnavailableError as error:
            self.send_json({"error": str(error)}, status=503)
        except FileNotFoundError as error:
            self.send_json({"error": str(error)}, status=503)
        except ModelArtifactError as error:
            self.send_json({"error": str(error)}, status=503)
        except Exception:
            LOGGER.exception("Unexpected dashboard GET error.")
            self.send_json(
                {"error": "An unexpected server error occurred."},
                status=500,
            )

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/login":
            self.handle_login()
            return
        if path == "/api/logout":
            token = self.session_token()
            revoke_session(token)
            body = json.dumps({"authenticated": False}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_session_cookie("", 0)
            self.end_headers()
            self.wfile.write(body)
            return
        if not self.authenticated():
            self.send_json({"error": "Sign in is required."}, status=401)
            return
        if path not in ("/api/predict", "/api/forecast"):
            self.send_json({"error": "Endpoint not found."}, status=404)
            return

        try:
            observations = validate_observations(self.read_json_body())
            if path == "/api/predict":
                result = predict_ann(observations)
                result["risk"] = cooling_risk_assessment(
                    observations[-1]["outlet"],
                    result["predicted_outlet"],
                )
            else:
                result = create_forecast(observations)
            self.send_json(result)
        except APIValidationError as error:
            self.send_json({"error": str(error)}, status=400)
        except (DataUnavailableError, FileNotFoundError) as error:
            self.send_json({"error": str(error)}, status=503)
        except (ModelArtifactError, RiskConfigurationError) as error:
            self.send_json({"error": str(error)}, status=503)
        except Exception:
            LOGGER.exception("Unexpected dashboard POST error.")
            self.send_json(
                {"error": "An unexpected server error occurred."},
                status=500,
            )

    def log_message(self, format, *args):
        print(f"[static-server] {format % args}")


def main():
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    host = os.environ.get("DATA_CENTER_HOST", DEFAULT_HOST)
    try:
        port = int(os.environ.get("DATA_CENTER_PORT", str(DEFAULT_PORT)))
    except ValueError as error:
        raise SystemExit("DATA_CENTER_PORT must be an integer.") from error
    if not 1 <= port <= 65535:
        raise SystemExit("DATA_CENTER_PORT must be between 1 and 65535.")

    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"Neon dashboard: http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
