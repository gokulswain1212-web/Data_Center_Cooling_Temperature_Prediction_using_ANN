import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from train import load_aggregated_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports" / "multi_step_forecasting"
RESULTS_PATH = REPORT_DIR / "multi_step_results.csv"
WINDOW = 12
HORIZONS_MINUTES = (10, 30, 60)


def create_model(model_name):
    if model_name == "Linear Regression":
        return LinearRegression()
    if model_name == "ANN MLP":
        return MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=300,
            shuffle=False,
            early_stopping=False,
            random_state=42,
        )
    raise ValueError(f"Unknown model: {model_name}")


def build_timestamp_sequences(data, horizon_minutes, window=WINDOW):
    """
    Build direct multi-step samples by exact timestamp offsets.

    A sample is valid only when all 12 input timestamps are exactly 10 minutes
    apart and the requested target timestamp exists in the dataset.
    """
    x_rows = []
    y_rows = []
    target_times = []
    horizon = pd.Timedelta(minutes=horizon_minutes)
    interval = pd.Timedelta(minutes=10)
    feature_names = ["inlet", "outlet", "power"]

    for end_timestamp in data.index:
        input_times = [
            end_timestamp - pd.Timedelta(minutes=10 * (window - 1 - index))
            for index in range(window)
        ]

        if not all(timestamp in data.index for timestamp in input_times):
            continue

        actual_intervals = [
            input_times[index] - input_times[index - 1]
            for index in range(1, window)
        ]
        if any(step != interval for step in actual_intervals):
            continue

        target_timestamp = end_timestamp + horizon
        if target_timestamp not in data.index:
            continue

        input_values = data.loc[input_times, feature_names].to_numpy(
            dtype=np.float32
        )
        x_rows.append(input_values.reshape(-1))
        y_rows.append(
            np.float32(data.loc[target_timestamp, "outlet"])
        )
        target_times.append(target_timestamp)

    if not x_rows:
        raise ValueError(
            f"No valid sequences found for the {horizon_minutes}-minute horizon."
        )

    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.float32),
        pd.DatetimeIndex(target_times),
    )


def verify_timestamp_intervals(data):
    intervals = data.index.to_series().diff().dropna()
    counts = intervals.value_counts().sort_values(ascending=False)
    print("Timestamp interval verification:")
    print(f"Start: {data.index.min()}")
    print(f"End: {data.index.max()}")
    print(f"Median interval: {intervals.median()}")
    print(f"Intervals other than 10 minutes: "
          f"{int((intervals != pd.Timedelta(minutes=10)).sum())}")
    print(f"Most common intervals:\n{counts.head()}")


def create_comparison_charts(average_results):
    metrics = [
        ("mae", "MAE (°C)", "mae_comparison.png"),
        ("rmse", "RMSE (°C)", "rmse_comparison.png"),
        ("r2", "R²", "r2_comparison.png"),
    ]

    for horizon in HORIZONS_MINUTES:
        horizon_name = f"{horizon}-minute"
        horizon_results = average_results[
            average_results["horizon_minutes"] == horizon
        ]

        for metric, label, filename in metrics:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.bar(
                horizon_results["model"],
                horizon_results[metric],
                color=["#4C78A8", "#54A24B"],
            )
            ax.set_title(f"{horizon_name} forecast - average {label}")
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(
                REPORT_DIR / f"{horizon_name.replace(' ', '_')}_{filename}",
                dpi=150,
            )
            plt.close(fig)


def run_multi_step_forecasting(
    window=WINDOW,
    n_splits=5,
    initial_train_fraction=0.60,
):
    # Load the same raw datasets used by training and model comparison.
    inlet = load_aggregated_csv("Marconi_A2_Inlet_Air_Temp.csv.gz").rename(
        columns={"value": "inlet"}
    )
    outlet = load_aggregated_csv("Marconi_A2_Outlet_Air_Temp.csv.gz").rename(
        columns={"value": "outlet"}
    )
    power = load_aggregated_csv("Marconi_A2_Power_Consumption.csv.gz").rename(
        columns={"value": "power"}
    )

    data = pd.concat(
        [inlet, outlet, power],
        axis=1,
    ).sort_index().dropna()

    # Never synthesize a target or feature by interpolation.
    verify_timestamp_intervals(data)

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if not 0 < initial_train_fraction < 1:
        raise ValueError("initial_train_fraction must be between 0 and 1.")

    fold_results = []

    for horizon_minutes in HORIZONS_MINUTES:
        x, y, target_times = build_timestamp_sequences(
            data,
            horizon_minutes,
            window,
        )

        initial_train_size = int(len(x) * initial_train_fraction)
        remaining_rows = len(x) - initial_train_size
        test_size = remaining_rows // n_splits

        if test_size < 1:
            raise ValueError(
                f"Not enough samples for {horizon_minutes}-minute validation."
            )

        print(
            f"\n{horizon_minutes}-minute horizon: "
            f"{len(x)} valid direct-forecast sequences"
        )

        for fold_number in range(n_splits):
            train_end = initial_train_size + fold_number * test_size
            test_end = train_end + test_size

            x_train = x[:train_end]
            y_train = y[:train_end]
            x_test = x[train_end:test_end]
            y_test = y[train_end:test_end]

            for model_name in ("Linear Regression", "ANN MLP"):
                feature_scaler = StandardScaler()
                target_scaler = StandardScaler()

                x_train_scaled = feature_scaler.fit_transform(x_train)
                x_test_scaled = feature_scaler.transform(x_test)
                y_train_scaled = target_scaler.fit_transform(
                    y_train.reshape(-1, 1)
                ).ravel()

                model = create_model(model_name)
                model.fit(x_train_scaled, y_train_scaled)

                predictions_scaled = np.asarray(
                    model.predict(x_test_scaled)
                ).reshape(-1, 1)
                predictions = target_scaler.inverse_transform(
                    predictions_scaled
                ).ravel()

                mae = float(mean_absolute_error(y_test, predictions))
                rmse = float(
                    np.sqrt(mean_squared_error(y_test, predictions))
                )
                r2 = float(r2_score(y_test, predictions))

                fold_results.append(
                    {
                        "horizon_minutes": horizon_minutes,
                        "model": model_name,
                        "fold": fold_number + 1,
                        "train_rows": int(len(x_train)),
                        "test_rows": int(len(x_test)),
                        "test_start": str(target_times[train_end]),
                        "test_end": str(target_times[test_end - 1]),
                        "mae": mae,
                        "rmse": rmse,
                        "r2": r2,
                    }
                )

                print(
                    f"{horizon_minutes} min / {model_name} / "
                    f"fold {fold_number + 1}: "
                    f"MAE={mae:.6f}, RMSE={rmse:.6f}, R2={r2:.6f}"
                )

    results = pd.DataFrame(fold_results)
    average_rows = []

    print("\nAverage metrics:")
    for horizon_minutes in HORIZONS_MINUTES:
        for model_name in ("Linear Regression", "ANN MLP"):
            subset = results[
                (results["horizon_minutes"] == horizon_minutes)
                & (results["model"] == model_name)
            ]
            average_rows.append(
                {
                    "horizon_minutes": horizon_minutes,
                    "model": model_name,
                    "fold": "Average",
                    "train_rows": "",
                    "test_rows": "",
                    "test_start": "",
                    "test_end": "",
                    "mae": float(subset["mae"].mean()),
                    "rmse": float(subset["rmse"].mean()),
                    "r2": float(subset["r2"].mean()),
                }
            )
            average = average_rows[-1]
            print(
                f"{horizon_minutes} min / {model_name}: "
                f"MAE={average['mae']:.6f}, "
                f"RMSE={average['rmse']:.6f}, "
                f"R2={average['r2']:.6f}"
            )

    results = pd.concat(
        [results, pd.DataFrame(average_rows)],
        ignore_index=True,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    average_results = results.loc[results["fold"] == "Average"].copy()
    create_comparison_charts(average_results)

    print(f"\nResults saved to: {RESULTS_PATH}")
    print(f"Charts saved under: {REPORT_DIR}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare direct 10-, 30-, and 60-minute forecasts"
    )
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--initial-train-fraction", type=float, default=0.60)
    args = parser.parse_args()

    run_multi_step_forecasting(
        window=args.window,
        n_splits=args.splits,
        initial_train_fraction=args.initial_train_fraction,
    )
