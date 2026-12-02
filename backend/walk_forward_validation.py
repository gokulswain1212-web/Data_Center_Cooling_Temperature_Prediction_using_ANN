import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from train import build_sequences, load_aggregated_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "backend" / "models"
RESULTS_PATH = MODEL_DIR / "walk_forward_results.csv"


def run_walk_forward_validation(window=12, n_splits=5, initial_train_fraction=0.60):
    # Load and combine the three sensor datasets at matching timestamps.
    inlet = load_aggregated_csv("Marconi_A2_Inlet_Air_Temp.csv.gz").rename(
        columns={"value": "inlet"}
    )
    outlet = load_aggregated_csv("Marconi_A2_Outlet_Air_Temp.csv.gz").rename(
        columns={"value": "outlet"}
    )
    power = load_aggregated_csv("Marconi_A2_Power_Consumption.csv.gz").rename(
        columns={"value": "power"}
    )

    data = pd.concat([inlet, outlet, power], axis=1).sort_index().dropna()
    x, y, timestamps = build_sequences(data, window)

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if not 0 < initial_train_fraction < 1:
        raise ValueError("initial_train_fraction must be between 0 and 1.")

    initial_train_size = int(len(x) * initial_train_fraction)
    remaining_rows = len(x) - initial_train_size
    test_size = remaining_rows // n_splits

    if test_size < 1:
        raise ValueError("Not enough rows for the requested number of folds.")

    fold_results = []

    print(
        f"Walk-forward validation: {n_splits} folds, "
        f"{len(x)} chronological sequences"
    )

    for fold_number in range(n_splits):
        train_end = initial_train_size + fold_number * test_size
        test_end = train_end + test_size

        # The test fold begins after all training observations.
        # This expanding-window approach adds each completed test fold to future training.
        x_train = x[:train_end]
        y_train = y[:train_end]
        x_test = x[train_end:test_end]
        y_test = y[train_end:test_end]

        # These scalers are fitted only on the current training fold.
        feature_scaler = StandardScaler()
        target_scaler = StandardScaler()

        x_train_scaled = feature_scaler.fit_transform(x_train)
        x_test_scaled = feature_scaler.transform(x_test)
        y_train_scaled = target_scaler.fit_transform(
            y_train.reshape(-1, 1)
        ).ravel()

        model = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=300,
            shuffle=False,
            early_stopping=False,
            random_state=42,
        )

        model.fit(x_train_scaled, y_train_scaled)

        predictions_scaled = model.predict(x_test_scaled).reshape(-1, 1)
        predictions = target_scaler.inverse_transform(
            predictions_scaled
        ).ravel()

        mae = float(mean_absolute_error(y_test, predictions))
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        r2 = float(r2_score(y_test, predictions))

        fold_result = {
            "fold": fold_number + 1,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "test_start": str(timestamps[train_end]),
            "test_end": str(timestamps[test_end - 1]),
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
        }
        fold_results.append(fold_result)

        print(
            f"Fold {fold_number + 1}: MAE={mae:.6f}, "
            f"RMSE={rmse:.6f}, R2={r2:.6f}, "
            f"train={len(x_train)}, test={len(x_test)}"
        )

    average_mae = float(np.mean([result["mae"] for result in fold_results]))
    average_rmse = float(np.mean([result["rmse"] for result in fold_results]))
    average_r2 = float(np.mean([result["r2"] for result in fold_results]))

    print("\nAverage metrics:")
    print(f"MAE={average_mae:.6f}")
    print(f"RMSE={average_rmse:.6f}")
    print(f"R2={average_r2:.6f}")

    results = pd.DataFrame(fold_results)
    average_row = pd.DataFrame(
        [{
            "fold": "Average",
            "train_rows": "",
            "test_rows": "",
            "test_start": "",
            "test_end": "",
            "mae": average_mae,
            "rmse": average_rmse,
            "r2": average_r2,
        }]
    )
    results = pd.concat([results, average_row], ignore_index=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run chronological walk-forward validation for the ANN"
    )
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--initial-train-fraction", type=float, default=0.60)
    args = parser.parse_args()

    run_walk_forward_validation(
        window=args.window,
        n_splits=args.splits,
        initial_train_fraction=args.initial_train_fraction,
    )
