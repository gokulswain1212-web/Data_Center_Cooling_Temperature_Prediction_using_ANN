import math
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from auth import (
    AuthenticationConfigurationError,
    create_session,
    is_valid_session,
    revoke_session,
    verify_credentials,
)
from static_server import (
    DataUnavailableError,
    ModelArtifactError,
    RiskConfigurationError,
    build_evaluation_summary,
    cooling_risk_assessment,
    create_forecast,
    get_latest_observations,
    get_sensor_data,
    observations_from_frame,
    predict_ann,
    read_prediction_records,
    validate_observations,
)
from static_server import MODEL_DIR, MAX_HISTORY_ROWS


SESSION_COOKIE_NAME = "dashboard_session"


def _authenticated(request: Request) -> bool:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return is_valid_session(token)


def _require_auth(request: Request) -> None:
    if not _authenticated(request):
        raise HTTPException(status_code=401, detail="Sign in is required.")


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(
    title="Data Center Cooling Temperature Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:3000",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(DataUnavailableError)
async def data_unavailable_handler(_: Request, error: DataUnavailableError):
    return JSONResponse(status_code=503, content={"error": str(error)})


@app.exception_handler(ModelArtifactError)
async def model_artifact_handler(_: Request, error: ModelArtifactError):
    return JSONResponse(status_code=503, content={"error": str(error)})


@app.post("/api/login")
async def login(payload: dict[str, Any], response: Response):
    if set(payload) != {"username", "password"}:
        raise HTTPException(status_code=400, detail="Username and password are required.")
    username = payload["username"]
    password = payload["password"]
    if not isinstance(username, str) or not isinstance(password, str):
        raise HTTPException(status_code=400, detail="Username and password must be strings.")
    try:
        authenticated = verify_credentials(username, password)
    except AuthenticationConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    if not authenticated:
        raise HTTPException(status_code=401, detail="Incorrect username or password.")
    try:
        token = create_session(username)
    except AuthenticationConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=8 * 60 * 60,
        httponly=True,
        samesite="strict",
    )
    return {"authenticated": True, "username": username.strip()}


@app.post("/api/logout")
async def logout(request: Request, response: Response):
    revoke_session(request.cookies.get(SESSION_COOKIE_NAME))
    response.delete_cookie(SESSION_COOKIE_NAME)
    return {"authenticated": False}


@app.get("/api/health")
async def health():
    try:
        data = get_sensor_data()
        observations = get_latest_observations()
        data_ready = len(data) > 0 and len(observations) == 12
        ann_ready = (MODEL_DIR / "outlet_temperature_model.joblib").is_file()
        forecast_ready = all(
            (MODEL_DIR / "forecast_horizons" / f"horizon_{horizon}_minutes.joblib").is_file()
            for horizon in (10, 30, 60)
        )
        ready = data_ready and ann_ready and forecast_ready
        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "ready" if ready else "not_ready",
                "sensor_data": "available" if data_ready else "unavailable",
                "ann_model": "available" if ann_ready else "unavailable",
                "forecast_models": "available" if forecast_ready else "unavailable",
            },
        )
    except (DataUnavailableError, FileNotFoundError) as error:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "error": str(error)},
        )


@app.get("/api/dashboard")
async def dashboard(request: Request):
    _require_auth(request)
    latest = get_latest_observations()[-1]
    return _sanitize({
        "timestamp": latest["timestamp"],
        "inlet": latest["inlet"],
        "outlet": latest["outlet"],
        "power": latest["power"],
    })


@app.get("/api/observations")
async def observations(request: Request):
    _require_auth(request)
    return {"observations": _sanitize(get_latest_observations())}


@app.get("/api/forecast")
async def forecast(request: Request):
    _require_auth(request)
    return _sanitize(create_forecast(get_latest_observations()))


@app.get("/api/history")
async def history(request: Request, limit: int = 144):
    _require_auth(request)
    if limit < 1 or limit > MAX_HISTORY_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"'limit' must be between 1 and {MAX_HISTORY_ROWS}.",
        )
    rows = observations_from_frame(get_sensor_data().tail(limit))
    return {"observations": _sanitize(rows)}


@app.get("/api/predictions")
async def prediction_history(request: Request):
    _require_auth(request)
    return _sanitize(read_prediction_records(MODEL_DIR / "test_predictions.csv")[-3000:])


@app.get("/api/evaluations")
async def evaluations(request: Request):
    _require_auth(request)
    return _sanitize(build_evaluation_summary())


@app.post("/api/predict")
async def predict(payload: dict[str, Any], request: Request):
    _require_auth(request)
    try:
        rows = validate_observations(payload)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    try:
        result = predict_ann(rows)
        result["risk"] = cooling_risk_assessment(
            rows[-1]["outlet"],
            result["predicted_outlet"],
        )
        return _sanitize(result)
    except (RiskConfigurationError, ModelArtifactError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/forecast")
async def direct_forecast(payload: dict[str, Any], request: Request):
    _require_auth(request)
    try:
        rows = validate_observations(payload)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return _sanitize(create_forecast(rows))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("fastapi_server:app", host="127.0.0.1", port=8000, reload=False)
