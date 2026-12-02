import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from train import build_sequences, load_aggregated_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports" / "model_comparison"
RESULTS_PATH = REPORT_DIR / "model_comparison.csv"


def create_model(model_name):
    """Create a fresh model instance for each fold."""
    if model_name == "Linear Regression":
        return LinearRegression()
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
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


def run_model_comparison(window=12, n_splits=5, initial_train_fraction=0.60):
    # Load the same three datasets and merge them by timestamp.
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

    # This recreates the fold boundaries used by walk-forward validation.
    initial_train_size = int(len(x) * initial_train_fraction)
    remaining_rows = len(x) - initial_train_size
    test_size = remaining_rows // n_splits

    if test_size < 1:
        raise ValueError("Not enough rows for the requested number of folds.")

    model_names = ["Linear Regression", "Random Forest", "ANN MLP"]
    fold_results = []

    print(
        f"Comparing {len(model_names)} models over {n_splits} chronological folds"
    )

    for fold_number in range(n_splits):
        train_end = initial_train_size + fold_number * test_size
        test_end = train_end + test_size

        x_train = x[:train_end]
        y_train = y[:train_end]
        x_test = x[train_end:test_end]
        y_test = y[train_end:test_end]

        print(
            f"\nFold {fold_number + 1}: "
            f"train={len(x_train)}, test={len(x_test)}, "
            f"{timestamps[train_end]} to {timestamps[test_end - 1]}"
        )

        for model_name in model_names:
            # Scalers are recreated for every model and fold.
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
            rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
            r2 = float(r2_score(y_test, predictions))

            fold_results.append(
                {
                    "model": model_name,
                    "fold": fold_number + 1,
                    "train_rows": int(len(x_train)),
                    "test_rows": int(len(x_test)),
                    "test_start": str(timestamps[train_end]),
                    "test_end": str(timestamps[test_end - 1]),
                    "mae": mae,
                    "rmse": rmse,
                    "r2": r2,
                }
            )

            print(
                f"{model_name}: MAE={mae:.6f}, "
                f"RMSE={rmse:.6f}, R2={r2:.6f}"
            )

    results = pd.DataFrame(fold_results)
    average_rows = []

    print("\nAverage metrics:")
    for model_name in model_names:
        model_results = results.loc[results["model"] == model_name]
        average_rows.append(
            {
                "model": model_name,
                "fold": "Average",
                "train_rows": "",
                "test_rows": "",
                "test_start": "",
                "test_end": "",
                "mae": float(model_results["mae"].mean()),
                "rmse": float(model_results["rmse"].mean()),
                "r2": float(model_results["r2"].mean()),
            }
        )
        average = average_rows[-1]
        print(
            f"{model_name}: MAE={average['mae']:.6f}, "
            f"RMSE={average['rmse']:.6f}, R2={average['r2']:.6f}"
        )

    results = pd.concat(
        [results, pd.DataFrame(average_rows)],
        ignore_index=True,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)

    average_results = results.loc[results["fold"] == "Average"].copy()
    create_comparison_charts(average_results)

    print(f"\nComparison results saved to: {RESULTS_PATH}")
    print(f"Charts saved under: {REPORT_DIR}")
    return results


def create_comparison_charts(average_results):
    metric_labels = {
        "mae": ("MAE (°C)", "mae_comparison.png"),
        "rmse": ("RMSE (°C)", "rmse_comparison.png"),
        "r2": ("R²", "r2_comparison.png"),
    }

    for metric, (title, filename) in metric_labels.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#4C78A8", "#F58518", "#54A24B"]
        ax.bar(
            average_results["model"],
            average_results[metric],
            color=colors,
        )
        ax.set_title(f"Average {title} across walk-forward folds")
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(REPORT_DIR / filename, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare baseline and ANN models using chronological folds"
    )
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--initial-train-fraction", type=float, default=0.60)
    args = parser.parse_args()

    run_model_comparison(
        window=args.window,
        n_splits=args.splits,
        initial_train_fraction=args.initial_train_fraction,
    )
