import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from train import load_aggregated_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "aggregated_sensor_readings.csv"
MODEL_DIR = PROJECT_ROOT / "backend" / "models" / "forecast_horizons"
FEATURE_NAMES = ("inlet", "outlet", "power")
WINDOW_SIZE = 12
INTERVAL = pd.Timedelta(minutes=10)
HORIZONS_MINUTES = (10, 30, 60)
DATA_FILES = (
    "Marconi_A2_Inlet_Air_Temp.csv.gz",
    "Marconi_A2_Outlet_Air_Temp.csv.gz",
    "Marconi_A2_Power_Consumption.csv.gz",
)


def load_sensor_data():
    """Load actual mean sensor readings aligned on their timestamps."""
    raw_paths = [DATA_DIR / filename for filename in DATA_FILES]
    missing_paths = [path for path in raw_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing sensor dataset(s): "
            + ", ".join(str(path) for path in missing_paths)
        )

    newest_raw_mtime = max(path.stat().st_mtime for path in raw_paths)
    if (
        DATA_CACHE_PATH.is_file()
        and DATA_CACHE_PATH.stat().st_mtime >= newest_raw_mtime
    ):
        data = pd.read_csv(
            DATA_CACHE_PATH,
            parse_dates=["timestamp"],
            index_col="timestamp",
        )
        data = data.loc[:, list(FEATURE_NAMES)]
    else:
        inlet = load_aggregated_csv(DATA_FILES[0]).rename(
            columns={"value": "inlet"}
        )
        outlet = load_aggregated_csv(DATA_FILES[1]).rename(
            columns={"value": "outlet"}
        )
        power = load_aggregated_csv(DATA_FILES[2]).rename(
            columns={"value": "power"}
        )
        data = pd.concat([inlet, outlet, power], axis=1).sort_index().dropna()
        DATA_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = DATA_CACHE_PATH.with_suffix(".tmp")
        data.to_csv(temporary_path, index_label="timestamp")
        temporary_path.replace(DATA_CACHE_PATH)

    if data.empty:
        raise ValueError("No complete sensor observations are available.")
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("Sensor timestamps must be unique and chronological.")
    return data.loc[:, FEATURE_NAMES]


def build_horizon_sequences(data, horizon_minutes, window=WINDOW_SIZE):
    """Create real history-to-future examples with exact timestamp intervals."""
    if window < 1:
        raise ValueError("window must be at least 1.")
    if horizon_minutes not in (10, 30, 60):
        raise ValueError("horizon_minutes must be 10, 30, or 60.")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Sensor data must use a DatetimeIndex.")
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("Sensor timestamps must be unique and chronological.")

    timestamps = data.index
    timestamp_ns = timestamps.astype("datetime64[ns]").asi8
    step_ns = INTERVAL.value
    horizon_ns = pd.Timedelta(minutes=horizon_minutes).value
    row_by_timestamp = {timestamp: row for row, timestamp in enumerate(timestamp_ns)}
    features = data.loc[:, FEATURE_NAMES].to_numpy(dtype=np.float32)
    targets = data["outlet"].to_numpy(dtype=np.float32)
    x_rows = []
    y_rows = []
    target_timestamps = []

    for end_row in range(window - 1, len(data)):
        start_row = end_row - window + 1
        if np.any(np.diff(timestamp_ns[start_row : end_row + 1]) != step_ns):
            continue

        target_row = row_by_timestamp.get(timestamp_ns[end_row] + horizon_ns)
        if target_row is None:
            continue

        x_rows.append(features[start_row : end_row + 1].reshape(-1))
        y_rows.append(targets[target_row])
        target_timestamps.append(timestamps[target_row])

    if not x_rows:
        raise ValueError(
            f"No valid {horizon_minutes}-minute training sequences were found."
        )

    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.float32),
        pd.DatetimeIndex(target_timestamps),
    )


def train_horizon_models():
    """Fit direct horizon models on examples with exact timestamp offsets."""
    data = load_sensor_data()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []

    for horizon_minutes in HORIZONS_MINUTES:
        x, y, target_timestamps = build_horizon_sequences(
            data, horizon_minutes
        )
        feature_scaler = StandardScaler()
        target_scaler = StandardScaler()
        x_scaled = feature_scaler.fit_transform(x)
        y_scaled = target_scaler.fit_transform(y.reshape(-1, 1)).ravel()

        model = LinearRegression()
        model.fit(x_scaled, y_scaled)

        model_path = MODEL_DIR / f"horizon_{horizon_minutes}_minutes.joblib"
        joblib.dump(
            {
                "model": model,
                "feature_scaler": feature_scaler,
                "target_scaler": target_scaler,
                "model_name": "Linear Regression",
                "horizon_minutes": horizon_minutes,
                "window_size": WINDOW_SIZE,
                "feature_names": list(FEATURE_NAMES),
            },
            model_path,
        )
        summary = {
            "horizon_minutes": horizon_minutes,
            "model_name": "Linear Regression",
            "training_sequences": int(len(x)),
            "first_target_timestamp": target_timestamps[0].isoformat(sep=" "),
            "last_target_timestamp": target_timestamps[-1].isoformat(sep=" "),
            "model_path": str(model_path),
        }
        summaries.append(summary)
        print(json.dumps(summary, indent=2))

    summary_path = MODEL_DIR / "training_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"Training summary saved to: {summary_path}")
    return summaries


if __name__ == "__main__":
    train_horizon_models()
