# Data Center Cooling Temperature Prediction using ANN

An end-to-end AI/ML project for forecasting mean outlet air temperature from historical data-center sensor aggregates. The project includes an ANN model, Linear Regression and Random Forest baselines, direct 10-, 30-, and 60-minute forecasting, two dashboards, a local HTTP API, evaluation reports, and automated tests.

## Problem statement

Data-center cooling systems need advance estimates of outlet air temperature so operators can understand likely thermal trends. This project predicts and compares outlet-temperature forecasts using historical inlet temperature, outlet temperature, and power-consumption aggregates.

## Objectives

- Build an ANN for 10-minute outlet-temperature prediction.
- Build timestamp-based direct forecasting for 10, 30, and 60 minutes.
- Compare ANN, Linear Regression, and Random Forest performance.
- Preserve chronological validation and prevent train/test leakage.
- Provide static and Streamlit dashboards with clear historical-data labeling.
- Validate API inputs and expose deployment and health information.

## System architecture

```text
Raw sensor CSV.gz files
        |
        v
Aggregation and timestamp alignment
        |
        +--> ANN training artifacts --> HTTP API --> Dashboards
        |
        +--> Direct horizon models --> HTTP API --> Dashboards
        |
        +--> Chronological evaluation reports --> Dashboards
```

The static dashboard is served from `frontend/index.html` by `backend/static_server.py`. The Streamlit dashboard is in `frontend/app.py` and uses `frontend/api_client.py`.

The sensor values are aggregate means across the 3,312 dataset columns. This repository is not connected to a live telemetry source. Historical observations end on 2019-12-31.

## Technology stack

- Python
- pandas and NumPy
- scikit-learn
- Joblib
- Streamlit and Altair
- HTML, CSS, and JavaScript
- Python standard-library HTTP server
- unittest

## Dataset

Place these files in `data/raw/`:

- `Marconi_A2_Inlet_Air_Temp.csv.gz`
- `Marconi_A2_Outlet_Air_Temp.csv.gz`
- `Marconi_A2_Power_Consumption.csv.gz`

The raw files contain many sensor columns. At each timestamp, the project calculates the mean of the numeric sensor readings for inlet temperature, outlet temperature, and power consumption. Missing observations are excluded rather than invented by interpolation.

The processed aggregate cache is at `data/processed/aggregated_sensor_readings.csv`.

## Data preprocessing

- Parse timestamps and sort them chronologically.
- Align inlet, outlet, and power readings by timestamp.
- Remove duplicate timestamps and incomplete rows.
- Aggregate all sensor columns with the numeric mean.
- Create 12-row chronological windows.
- Require exact 10-minute spacing for direct forecast inputs.
- Fit feature and target scalers only on training data.
- Use expanding chronological validation; no timestamps are shuffled.

## ANN architecture

The primary model is an `MLPRegressor` with:

- Hidden layers: 64 and 32 neurons
- ReLU activation
- Adam solver
- Standardized features and target
- A 12-row input window containing inlet, outlet, and power values

The saved artifacts are:

- `backend/models/outlet_temperature_model.joblib`
- `backend/models/feature_scaler.joblib`
- `backend/models/target_scaler.joblib`
- `backend/models/test_predictions.csv`
- `backend/models/metrics.json`

## Baseline and multi-step models

Linear Regression and Random Forest baselines are compared using chronological expanding-window validation.

Direct forecast artifacts for 10, 30, and 60 minutes use timestamp offsets and exact 10-minute input intervals:

- `backend/models/forecast_horizons/horizon_10_minutes.joblib`
- `backend/models/forecast_horizons/horizon_30_minutes.joblib`
- `backend/models/forecast_horizons/horizon_60_minutes.joblib`

The direct horizon evaluation uses Linear Regression and ANN MLP on the same dataset and chronology. Existing reports show Linear Regression performed best in the 10-, 30-, and 60-minute comparisons.

## Evaluation metrics

- MAE: mean absolute temperature error in °C.
- RMSE: root mean squared temperature error in °C.
- R²: proportion of target variance explained by the model.

Existing walk-forward comparison averages:

| Model | MAE °C | RMSE °C | R² |
|---|---:|---:|---:|
| Linear Regression | 0.149497 | 0.260800 | 0.965764 |
| Random Forest | 0.171471 | 0.289350 | 0.957674 |
| ANN MLP | 0.170434 | 0.275409 | 0.961359 |

Metrics are historical validation results, not guarantees of future performance.

## Installation

Run from the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To reproduce or refresh trained artifacts:

```powershell
python backend/train.py
python backend/train_forecast_models.py
python backend/model_comparison.py
python backend/multi_step_forecasting.py
```

Do not retrain or replace existing artifacts unless a code or data issue is measurable.

## Run locally

Static dashboard and API:

```powershell
python backend/static_server.py
```

Open `http://127.0.0.1:8080`.

Streamlit dashboard:

```powershell
streamlit run frontend/app.py --server.headless true
```

Open `http://127.0.0.1:8501`.

On Windows, both can be launched with:

```powershell
.\run_project.ps1
```

## Configuration

The backend and Streamlit app load `.env` from the project root. The checked-out `.env.example` is a template; copy it to `.env` and set your own credentials and deployment settings. The local `.env` is ignored by Git.

| Variable | Default | Description |
|---|---|---|
| `DATA_CENTER_HOST` | `127.0.0.1` | HTTP server bind address |
| `DATA_CENTER_PORT` | `8080` | HTTP server port |
| `DATA_CENTER_API_URL` | `http://127.0.0.1:8080` | Streamlit API base URL |
| `LOG_LEVEL` | `INFO` | Backend logging level |
| `DASHBOARD_USERNAME` | unset | Configured dashboard username |
| `DASHBOARD_PASSWORD_HASH` | unset | PBKDF2-SHA256 password hash (never store the plaintext password) |
| `DASHBOARD_COOKIE_SECURE` | `false` | Set to `true` when served over HTTPS |
| `COOLING_OUTLET_WARNING_C` | unset | Optional provisional warning threshold |
| `COOLING_OUTLET_CRITICAL_C` | unset | Optional provisional critical threshold |

Sign-in is required for both dashboards and protected API routes. Passwords are checked against a salted PBKDF2-SHA256 hash; successful sign-ins receive an HttpOnly, SameSite=Strict, eight-hour session cookie. Sessions are held in process memory and are cleared when the backend restarts. Configure TLS and `DASHBOARD_COOKIE_SECURE=true` before exposing the app beyond a trusted local network.

The local developer environment is configured for the requested account. Its password is not stored in the repository; replace the local `.env` credential hash before sharing or deploying this workspace. The supplied password is short and should not be reused for any other account.

To generate a new PBKDF2 hash using the project helper:

```powershell
python -c "import sys; sys.path.insert(0, 'backend'); from auth import create_password_hash; print(create_password_hash(input('Password: ')))"
```

Paste the generated hash in your ignored `.env` file as `DASHBOARD_PASSWORD_HASH=...`.

Example format:

```text
DATA_CENTER_HOST=127.0.0.1
DATA_CENTER_PORT=8080
LOG_LEVEL=INFO
```

The following are illustrative example values only:

```text
COOLING_OUTLET_WARNING_C=44
COOLING_OUTLET_CRITICAL_C=48
```

They are not validated facility-specific limits. Never enable risk classification in production until facility engineers provide and approve limits. Both values must be finite numeric Celsius values, and critical must be greater than warning. One configured threshold or invalid configuration leaves the classification unclassified or returns a configuration error.

## API

### Health

`GET /api/health`

Returns readiness status and whether sensor data and model artifacts are available.

`POST /api/login` and `POST /api/logout` are public session-management endpoints. All other dashboard and forecasting API endpoints require the sign-in session cookie.

### Dashboard

- `GET /api/dashboard`
- `GET /api/observations`
- `GET /api/history?limit=144`
- `GET /api/predictions`
- `GET /api/evaluations`

### Forecasting

`GET /api/forecast` forecasts 10, 30, and 60 minutes from the latest observations.

`POST /api/predict` accepts:

```json
{
  "observations": [
    {
      "timestamp": "2019-12-31 22:00:00",
      "inlet": 33.5,
      "outlet": 43.5,
      "power": 276.0
    }
  ]
}
```

The array must contain exactly 12 rows. Timestamps must be timezone-naive, strictly chronological, and exactly 10 minutes apart. Numeric values must be finite.

Missing models return HTTP 503, invalid inputs return HTTP 400, missing sensor data returns HTTP 503, and unexpected server errors return a generic HTTP 500 response without internal details.

## Testing

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python -m compileall -q backend frontend tests main.py
```

Tests cover API validation, missing artifacts, threshold configuration, forecasting edge cases, dashboard client validation, and endpoint error handling.

## Dashboard verification

The static dashboard should be checked at desktop and narrow viewport widths. Verify:

- Temperature and power cards display aggregate readings.
- The 24-hour, 7-day, and 30-day chart controls work.
- ANN and Linear Regression predictions display.
- Model comparison and horizon metrics render.
- The cooling-risk panel remains unclassified without approved thresholds.
- API outages show a visible error instead of silently showing stale values.

The Streamlit dashboard can be tested at `http://127.0.0.1:8501` after the API is running.

## Limitations

- This is an historical-forecasting demonstration, not live telemetry.
- The sensor inputs are means across the dataset, not individual real-time sensors.
- Cooling-risk thresholds are not operationally validated.
- 2019 data may not represent current facility conditions.
- The dashboard models cannot guarantee future thermal safety.
- The HTTP server is suitable for local deployment and controlled environments, not as a substitute for a hardened production API gateway.
- Live sensor integration requires a real authenticated sensor or SCADA source.

## Future improvements

- Integrate a real, authorized telemetry source.
- Add deployment-grade authentication and TLS at a reverse proxy.
- Add prediction uncertainty intervals and drift monitoring.
- Add facility-specific, engineer-approved thresholds.
- Add monitoring, structured logs, and CI/CD.
- Compare additional temporal models if production data is available.
