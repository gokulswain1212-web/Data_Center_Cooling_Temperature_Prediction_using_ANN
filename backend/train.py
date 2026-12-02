import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODEL_DIR = PROJECT_ROOT / "backend" / "models"


def aggregate_sensor_rows(sensor_values):
    if sensor_values.select_dtypes(include=[np.number]).shape[1] == len(
        sensor_values.columns
    ):
        return sensor_values.mean(axis=1)
    return sensor_values.apply(pd.to_numeric, errors="coerce").mean(axis=1)


def load_aggregated_csv(filename):
    chunks = []
    path = DATA_DIR / filename
    for chunk in pd.read_csv(path, compression="gzip", chunksize=5000):
        chunk["index"] = pd.to_datetime(chunk["index"], errors="raise")
        sensor_values = chunk.drop(columns=["index"])
        row_means = aggregate_sensor_rows(sensor_values)
        chunks.append(
            pd.DataFrame(
                {
                    "timestamp": chunk["index"],
                    "value": row_means,
                }
            )
        )
    result = pd.concat(chunks, ignore_index=True)
    result = result.sort_values("timestamp").drop_duplicates("timestamp")
    return result.set_index("timestamp")


def build_sequences(data, window):
    values = data[["inlet", "outlet", "power"]].to_numpy(dtype=np.float32)
    target = data["outlet"].to_numpy(dtype=np.float32)
    x = np.array([values[i - window : i].reshape(-1) for i in range(window, len(data))])
    y = np.array([target[i] for i in range(window, len(data))], dtype=np.float32)
    timestamps = data.index[window:]
    return x, y, timestamps


def train(window=12):
    inlet = load_aggregated_csv("Marconi_A2_Inlet_Air_Temp.csv.gz").rename(columns={"value": "inlet"})
    outlet = load_aggregated_csv("Marconi_A2_Outlet_Air_Temp.csv.gz").rename(columns={"value": "outlet"})
    power = load_aggregated_csv("Marconi_A2_Power_Consumption.csv.gz").rename(columns={"value": "power"})

    data = pd.concat([inlet, outlet, power], axis=1).sort_index().dropna()
    x, y, timestamps = build_sequences(data, window)

    split = int(len(x) * 0.8)
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_train_scaled = scaler_x.fit_transform(x_train)
    x_test_scaled = scaler_x.transform(x_test)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

    model = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )
    model.fit(x_train_scaled, y_train_scaled)

    predictions_scaled = model.predict(x_test_scaled).reshape(-1, 1)
    predictions = scaler_y.inverse_transform(predictions_scaled).ravel()

    metrics = {
        "window_size": window,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "outlet_temperature_model.joblib")
    joblib.dump(scaler_x, MODEL_DIR / "feature_scaler.joblib")
    joblib.dump(scaler_y, MODEL_DIR / "target_scaler.joblib")
    pd.DataFrame(
        {
            "timestamp": timestamps[split:].to_numpy(),
            "actual": y_test,
            "predicted": predictions,
        }
    ).to_csv(MODEL_DIR / "test_predictions.csv", index=False)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the outlet air temperature ANN")
    parser.add_argument("--window", type=int, default=12)
    args = parser.parse_args()
    train(window=args.window)