import json
import math
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd


FEATURE_NAMES = ("inlet", "outlet", "power")
WINDOW_SIZE = 12
HORIZONS_MINUTES = (10, 30, 60)
FORECAST_MODEL_NAME = "Linear Regression"
ANN_MODEL_NAME = "ANN MLP"


class DashboardAPIError(RuntimeError):
    """The dashboard API is unreachable or returned invalid data."""


def request_json(base_url, path, method="GET", payload=None, timeout=8, cookie=None):
    if not base_url.startswith(("http://", "https://")):
        raise DashboardAPIError("The dashboard API URL must use HTTP or HTTPS.")

    body = None
    headers = {"Accept": "application/json"}
    if cookie:
        headers["Cookie"] = cookie
    if payload is not None:
        try:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as error:
            raise DashboardAPIError("The API request could not be encoded as JSON.") from error
        headers["Content-Type"] = "application/json"

    request = Request(
        base_url.rstrip("/") + path,
        data=body,
        headers=headers,
        method=method,
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            response_body = response.read()
    except HTTPError as error:
        response_body = error.read()
        try:
            error_payload = json.loads(response_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            error_payload = {}
        detail = (
            error_payload.get("error")
            if isinstance(error_payload, dict)
            else None
        )
        message = detail or f"HTTP {error.code}"
        raise DashboardAPIError(f"Dashboard API returned {error.code}: {message}") from error
    except (URLError, TimeoutError, OSError) as error:
        raise DashboardAPIError(
            f"Could not reach the dashboard API at {base_url}: {error}"
        ) from error

    try:
        return json.loads(response_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DashboardAPIError("The dashboard API returned invalid JSON.") from error


def authenticate_dashboard(base_url, username, password, timeout=8):
    payload = {"username": username, "password": password}
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    request = Request(
        base_url.rstrip("/") + "/api/login",
        data=body,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
            set_cookie = response.headers.get("Set-Cookie", "")
    except HTTPError as error:
        try:
            error_payload = json.loads(error.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            error_payload = {}
        detail = error_payload.get("error") if isinstance(error_payload, dict) else None
        raise DashboardAPIError(detail or f"Sign-in failed with HTTP {error.code}.") from error
    except (URLError, TimeoutError, OSError) as error:
        raise DashboardAPIError(
            f"Could not reach the dashboard API at {base_url}: {error}"
        ) from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DashboardAPIError("The sign-in API returned invalid JSON.") from error

    cookie = set_cookie.split(";", 1)[0]
    if not isinstance(result, dict) or result.get("authenticated") is not True:
        raise DashboardAPIError("The sign-in API returned an invalid response.")
    if not cookie.startswith("dashboard_session=") or not cookie.split("=", 1)[1]:
        raise DashboardAPIError("The sign-in API did not issue a session cookie.")
    return cookie


def logout_dashboard(base_url, cookie, timeout=8):
    return request_json(
        base_url,
        "/api/logout",
        method="POST",
        timeout=timeout,
        cookie=cookie,
    )


def _parse_timestamp(value, field_name):
    if not isinstance(value, str):
        raise DashboardAPIError(f"API field '{field_name}' must be an ISO timestamp.")
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise DashboardAPIError(
            f"API field '{field_name}' contains an invalid timestamp."
        ) from error
    if pd.isna(timestamp) or timestamp.tzinfo is not None:
        raise DashboardAPIError(
            f"API field '{field_name}' must be a valid timezone-naive timestamp."
        )
    return timestamp


def _parse_finite_number(value, field_name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DashboardAPIError(f"API field '{field_name}' must be numeric.")
    result = float(value)
    if not math.isfinite(result):
        raise DashboardAPIError(f"API field '{field_name}' must be finite.")
    return result


def _parse_observation(row, row_number, allow_extra_fields=False):
    if not isinstance(row, dict):
        raise DashboardAPIError(f"Observation {row_number} must be an object.")
    required_fields = {"timestamp", *FEATURE_NAMES}
    if not required_fields.issubset(row):
        missing = sorted(required_fields - set(row))
        raise DashboardAPIError(
            f"Observation {row_number} is missing: {', '.join(missing)}."
        )
    if not allow_extra_fields and set(row) != required_fields:
        unexpected = sorted(set(row) - required_fields)
        raise DashboardAPIError(
            f"Observation {row_number} has unexpected fields: {', '.join(unexpected)}."
        )

    observation = {
        "timestamp": _parse_timestamp(
            row["timestamp"], f"observations[{row_number - 1}].timestamp"
        )
    }
    for feature in FEATURE_NAMES:
        observation[feature] = _parse_finite_number(
            row[feature], f"observations[{row_number - 1}].{feature}"
        )
    return observation


def validate_observations(payload):
    if not isinstance(payload, dict) or not isinstance(
        payload.get("observations"), list
    ):
        raise DashboardAPIError("The observations API response must contain an array.")

    rows = payload["observations"]
    if len(rows) != WINDOW_SIZE:
        raise DashboardAPIError(
            f"The observations API must return exactly {WINDOW_SIZE} rows."
        )
    observations = [
        _parse_observation(row, row_number)
        for row_number, row in enumerate(rows, start=1)
    ]

    interval = pd.Timedelta(minutes=10)
    for previous, current in zip(observations, observations[1:]):
        difference = current["timestamp"] - previous["timestamp"]
        if difference <= pd.Timedelta(0):
            raise DashboardAPIError(
                "Observation timestamps must be strictly chronological."
            )
        if difference != interval:
            raise DashboardAPIError(
                "Observation timestamps must be exactly 10 minutes apart."
            )
    return observations


def validate_dashboard(payload):
    if not isinstance(payload, dict):
        raise DashboardAPIError("The dashboard API response must be an object.")
    required_fields = {"timestamp", *FEATURE_NAMES}
    if not required_fields.issubset(payload):
        missing = sorted(required_fields - set(payload))
        raise DashboardAPIError(
            f"The dashboard API response is missing: {', '.join(missing)}."
        )

    result = {
        "timestamp": _parse_timestamp(payload["timestamp"], "timestamp")
    }
    for feature in FEATURE_NAMES:
        result[feature] = _parse_finite_number(payload[feature], feature)
    return result


def validate_history(payload):
    if not isinstance(payload, dict) or not isinstance(
        payload.get("observations"), list
    ):
        raise DashboardAPIError("The history API response must contain an array.")

    rows = [
        _parse_observation(row, row_number)
        for row_number, row in enumerate(payload["observations"], start=1)
    ]
    for previous, current in zip(rows, rows[1:]):
        if current["timestamp"] <= previous["timestamp"]:
            raise DashboardAPIError(
                "History timestamps must be strictly chronological."
            )
    return rows


def _validate_prediction(payload, model_name, horizon_minutes, expected_timestamp):
    required_fields = {
        "horizon_minutes",
        "model_name",
        "timestamp",
        "predicted_outlet",
    }
    if not isinstance(payload, dict) or not required_fields.issubset(payload):
        raise DashboardAPIError("The prediction API response has an invalid shape.")
    if payload["horizon_minutes"] != horizon_minutes:
        raise DashboardAPIError(
            f"The prediction API returned the wrong {horizon_minutes}-minute horizon."
        )
    if payload["model_name"] != model_name:
        raise DashboardAPIError(
            f"The {horizon_minutes}-minute prediction used an unexpected model."
        )

    timestamp = _parse_timestamp(payload["timestamp"], "timestamp")
    if timestamp != expected_timestamp:
        raise DashboardAPIError(
            f"The {horizon_minutes}-minute prediction timestamp is inconsistent."
        )
    return {
        "horizon_minutes": horizon_minutes,
        "model_name": model_name,
        "timestamp": timestamp,
        "predicted_outlet": _parse_finite_number(
            payload["predicted_outlet"], "predicted_outlet"
        ),
    }


def validate_forecasts(payload, observed_at):
    if not isinstance(payload, dict) or not isinstance(
        payload.get("forecasts"), list
    ):
        raise DashboardAPIError("The forecast API response must contain an array.")
    response_observed_at = _parse_timestamp(
        payload.get("observed_at"), "observed_at"
    )
    if response_observed_at != observed_at:
        raise DashboardAPIError(
            "The forecast response does not match the requested observation window."
        )
    if len(payload["forecasts"]) != len(HORIZONS_MINUTES):
        raise DashboardAPIError("The forecast API must return all three horizons.")

    forecasts = []
    for row, horizon in zip(payload["forecasts"], HORIZONS_MINUTES):
        expected_timestamp = observed_at + pd.Timedelta(minutes=horizon)
        forecasts.append(
            _validate_prediction(
                row,
                FORECAST_MODEL_NAME,
                horizon,
                expected_timestamp,
            )
        )
    return forecasts


def validate_ann_prediction(payload, observed_at, expected_observed_outlet=None):
    prediction = _validate_prediction(
        payload,
        ANN_MODEL_NAME,
        10,
        observed_at + pd.Timedelta(minutes=10),
    )
    risk = payload.get("risk") if isinstance(payload, dict) else None
    required_fields = {
        "classification",
        "provisional",
        "observed_outlet",
        "predicted_outlet",
        "temperature_difference",
        "thresholds",
        "reason",
    }
    if not isinstance(risk, dict) or not required_fields.issubset(risk):
        raise DashboardAPIError("The ANN response has an invalid risk-assessment shape.")
    if risk["classification"] not in {"Normal", "Elevated", "High", "Unclassified"}:
        raise DashboardAPIError("The risk assessment has an unknown classification.")
    if not isinstance(risk["provisional"], bool):
        raise DashboardAPIError("The risk assessment must identify provisional thresholds.")
    if not isinstance(risk["reason"], str) or not risk["reason"].strip():
        raise DashboardAPIError("The risk assessment must include a reason.")

    risk_observed_outlet = _parse_finite_number(
        risk["observed_outlet"], "risk.observed_outlet"
    )
    predicted_outlet = _parse_finite_number(
        risk["predicted_outlet"], "risk.predicted_outlet"
    )
    temperature_difference = _parse_finite_number(
        risk["temperature_difference"], "risk.temperature_difference"
    )
    if not math.isclose(
        predicted_outlet,
        prediction["predicted_outlet"],
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise DashboardAPIError("The risk assessment does not match the ANN prediction.")
    if not math.isclose(
        temperature_difference,
        predicted_outlet - risk_observed_outlet,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise DashboardAPIError("The risk assessment temperature difference is inconsistent.")
    if expected_observed_outlet is not None and not math.isclose(
        risk_observed_outlet,
        _parse_finite_number(expected_observed_outlet, "observed_outlet"),
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise DashboardAPIError("The observed outlet value is invalid.")
    thresholds = risk["thresholds"]
    if thresholds is not None:
        if not isinstance(thresholds, dict) or not {
            "warning_c", "critical_c"
        }.issubset(thresholds):
            raise DashboardAPIError("The risk thresholds have an invalid shape.")
        warning = _parse_finite_number(thresholds["warning_c"], "risk.warning_c")
        critical = _parse_finite_number(thresholds["critical_c"], "risk.critical_c")
        if critical <= warning or not risk["provisional"]:
            raise DashboardAPIError("The configured risk thresholds are inconsistent.")
        thresholds = {"warning_c": warning, "critical_c": critical}
        expected_classification = (
            "High" if predicted_outlet >= critical
            else "Elevated" if predicted_outlet >= warning
            else "Normal"
        )
        if risk["classification"] != expected_classification:
            raise DashboardAPIError(
                "The risk classification does not match the configured thresholds."
            )
    elif risk["classification"] != "Unclassified":
        raise DashboardAPIError(
            "A risk classification requires both configured thresholds."
        )
    prediction["risk"] = {
        "classification": risk["classification"],
        "provisional": risk["provisional"],
        "observed_outlet": risk_observed_outlet,
        "predicted_outlet": predicted_outlet,
        "temperature_difference": temperature_difference,
        "thresholds": thresholds,
        "reason": risk["reason"],
    }
    return prediction


def validate_evaluation_summary(payload):
    if not isinstance(payload, dict):
        raise DashboardAPIError("The evaluation API response must be an object.")
    required_fields = {
        "evaluation_method",
        "fold_count",
        "test_period_start",
        "test_period_end",
        "target",
        "window_size",
        "model_comparison",
        "multi_step",
    }
    if not required_fields.issubset(payload):
        raise DashboardAPIError("The evaluation API response is missing required fields.")
    if not isinstance(payload["evaluation_method"], str) or not payload["evaluation_method"]:
        raise DashboardAPIError("The evaluation method must be described.")
    if isinstance(payload["fold_count"], bool) or not isinstance(payload["fold_count"], int):
        raise DashboardAPIError("The evaluation fold count must be an integer.")
    if payload["fold_count"] < 1:
        raise DashboardAPIError("The evaluation fold count must be positive.")
    if payload["window_size"] != WINDOW_SIZE:
        raise DashboardAPIError("The evaluation input window does not match the model.")
    start = _parse_timestamp(payload["test_period_start"], "test_period_start")
    end = _parse_timestamp(payload["test_period_end"], "test_period_end")
    if end < start:
        raise DashboardAPIError("The evaluation test period is invalid.")

    expected_models = {"Linear Regression", "Random Forest", "ANN MLP"}
    model_rows = payload["model_comparison"]
    if not isinstance(model_rows, list):
        raise DashboardAPIError("Model comparison metrics must be an array.")
    models = set()
    parsed_models = []
    for row in model_rows:
        if not isinstance(row, dict) or not {"model", "mae", "rmse", "r2"}.issubset(row):
            raise DashboardAPIError("A model-comparison metric row is invalid.")
        if not isinstance(row["model"], str):
            raise DashboardAPIError("A model name must be a string.")
        if row["model"] in models:
            raise DashboardAPIError("Model-comparison metrics contain duplicate models.")
        models.add(row["model"])
        parsed_models.append({
            "model": row["model"],
            "mae": _parse_finite_number(row["mae"], "mae"),
            "rmse": _parse_finite_number(row["rmse"], "rmse"),
            "r2": _parse_finite_number(row["r2"], "r2"),
        })
    if models != expected_models or any(
        row["mae"] < 0 or row["rmse"] < 0 for row in parsed_models
    ):
        raise DashboardAPIError("Model-comparison metrics are incomplete or invalid.")

    horizon_rows = payload["multi_step"]
    expected_horizons = {
        (horizon, model)
        for horizon in HORIZONS_MINUTES
        for model in (FORECAST_MODEL_NAME, ANN_MODEL_NAME)
    }
    if not isinstance(horizon_rows, list):
        raise DashboardAPIError("Multi-horizon metrics must be an array.")
    parsed_horizons = []
    for row in horizon_rows:
        if not isinstance(row, dict) or not {
            "horizon_minutes", "model", "mae", "rmse", "r2"
        }.issubset(row):
            raise DashboardAPIError("A multi-horizon metric row is invalid.")
        horizon = row["horizon_minutes"]
        if (
            isinstance(horizon, bool)
            or not isinstance(horizon, int)
            or not isinstance(row["model"], str)
        ):
            raise DashboardAPIError("A metric horizon must be an integer.")
        parsed_horizons.append({
            "horizon_minutes": horizon,
            "model": row["model"],
            "mae": _parse_finite_number(row["mae"], "mae"),
            "rmse": _parse_finite_number(row["rmse"], "rmse"),
            "r2": _parse_finite_number(row["r2"], "r2"),
        })
    actual_horizons = {
        (row["horizon_minutes"], row["model"])
        for row in parsed_horizons
    }
    if actual_horizons != expected_horizons or len(parsed_horizons) != len(expected_horizons):
        raise DashboardAPIError("Multi-horizon metrics must cover both models at all horizons.")
    if any(row["mae"] < 0 or row["rmse"] < 0 for row in parsed_horizons):
        raise DashboardAPIError("Multi-horizon metrics contain invalid values.")

    return {
        "evaluation_method": payload["evaluation_method"],
        "fold_count": payload["fold_count"],
        "test_period_start": start,
        "test_period_end": end,
        "target": str(payload["target"]),
        "window_size": payload["window_size"],
        "model_comparison": parsed_models,
        "multi_step": parsed_horizons,
    }


def load_evaluation_summary(base_url, timeout=8, cookie=None):
    return validate_evaluation_summary(
        request_json(base_url, "/api/evaluations", timeout=timeout, cookie=cookie)
    )


def validate_prediction_history(payload):
    if not isinstance(payload, list):
        raise DashboardAPIError("The ANN test-prediction API response must be an array.")
    rows = []
    for row_number, row in enumerate(payload, start=1):
        if not isinstance(row, dict) or not {"timestamp", "actual", "predicted"}.issubset(row):
            raise DashboardAPIError(
                f"Test prediction row {row_number} has an invalid shape."
            )
        rows.append({
            "timestamp": _parse_timestamp(
                row["timestamp"], f"predictions[{row_number - 1}].timestamp"
            ),
            "actual": _parse_finite_number(row["actual"], "actual"),
            "predicted": _parse_finite_number(row["predicted"], "predicted"),
        })
    for previous, current in zip(rows, rows[1:]):
        if current["timestamp"] <= previous["timestamp"]:
            raise DashboardAPIError(
                "Test prediction timestamps must be strictly chronological."
            )
    return rows


def load_prediction_history(base_url, timeout=8, cookie=None):
    return validate_prediction_history(
        request_json(base_url, "/api/predictions", timeout=timeout, cookie=cookie)
    )


def load_dashboard_snapshot(base_url, timeout=8, history_limit=1008, cookie=None):
    dashboard = validate_dashboard(
        request_json(base_url, "/api/dashboard", timeout=timeout, cookie=cookie)
    )
    observations = validate_observations(
        request_json(base_url, "/api/observations", timeout=timeout, cookie=cookie)
    )
    latest = observations[-1]
    if dashboard["timestamp"] != latest["timestamp"]:
        raise DashboardAPIError(
            "Dashboard readings and the latest observation have different timestamps."
        )
    for feature in FEATURE_NAMES:
        if not math.isclose(
            dashboard[feature], latest[feature], rel_tol=1e-9, abs_tol=1e-9
        ):
            raise DashboardAPIError(
                f"Dashboard field '{feature}' does not match the latest observation."
            )

    history = validate_history(
        request_json(
            base_url,
            f"/api/history?limit={history_limit}",
            timeout=timeout,
            cookie=cookie,
        )
    )
    if history and history[-1]["timestamp"] != dashboard["timestamp"]:
        raise DashboardAPIError(
            "The latest history row does not match the dashboard timestamp."
        )

    request_payload = {
        "observations": [
            {
                **observation,
                "timestamp": observation["timestamp"].isoformat(sep=" "),
            }
            for observation in observations
        ]
    }
    forecasts = validate_forecasts(
        request_json(
            base_url,
            "/api/forecast",
            method="POST",
            payload=request_payload,
            timeout=timeout,
            cookie=cookie,
        ),
        latest["timestamp"],
    )
    ann_prediction = validate_ann_prediction(
        request_json(
            base_url,
            "/api/predict",
            method="POST",
            payload=request_payload,
            timeout=timeout,
            cookie=cookie,
        ),
        latest["timestamp"],
        latest["outlet"],
    )
    return {
        "dashboard": dashboard,
        "observations": observations,
        "history": history,
        "forecasts": forecasts,
        "ann_prediction": ann_prediction,
    }
