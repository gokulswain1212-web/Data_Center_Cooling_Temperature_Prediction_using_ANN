
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("backend/models/test_predictions.csv")

# Calculate residual
data["residual"] = data["actual"] - data["predicted"]

# Plot residuals
plt.figure(figsize=(12, 5))

plt.plot(data["residual"].values[:200])

plt.axhline(y=0, color="red", linestyle="--")

plt.title("ANN Prediction Residuals")

plt.xlabel("Time Steps")
plt.ylabel("Error (°C)")

plt.grid()
plt.show()

print(data["residual"].describe())
print("Mean residual:", data["residual"].mean())

print("Maximum error:", data["residual"].max())

print("Minimum error:", data["residual"].min())

print("Mean absolute error:", data["residual"].abs().mean())


# Find absolute prediction errors

data["absolute_error"] = data["residual"].abs()

# Display 10 observations with highest errors

worst_predictions = data.nlargest(
    10,
    "absolute_error"
)

print("\nTop 10 worst predictions:")

print(
    worst_predictions[
        ["actual", "predicted", "residual", "absolute_error"]
    ]
)

# Count large errors

print("\nErrors greater than 1 degree:")

print((data["absolute_error"] > 1).sum())

print("\nErrors greater than 2 degrees:")

print((data["absolute_error"] > 2).sum())



# Load original prediction data
predictions = pd.read_csv(
    "backend/models/test_predictions.csv"
)

# Add residuals
predictions["residual"] = (
    predictions["actual"] - predictions["predicted"]
)

# Inspect observations around index 4011
print("\nObservations around index 4011:")

print(
    predictions.iloc[4006:4021][
        ["timestamp", "actual", "predicted", "residual"]
    ].to_string(index=True)
)


# Inspect observations around index 8910
print("\nObservations around index 8910:")

print(
    predictions.iloc[8904:8930][
        ["timestamp", "actual", "predicted", "residual"]
    ].to_string(index=True)
)


# Import the data loading function
from train import load_aggregated_csv

# Load all three datasets again
inlet = load_aggregated_csv(
    "Marconi_A2_Inlet_Air_Temp.csv.gz"
).rename(columns={"value": "inlet"})

outlet = load_aggregated_csv(
    "Marconi_A2_Outlet_Air_Temp.csv.gz"
).rename(columns={"value": "outlet"})

power = load_aggregated_csv(
    "Marconi_A2_Power_Consumption.csv.gz"
).rename(columns={"value": "power"})

# Combine datasets
sensor_data = pd.concat(
    [inlet, outlet, power],
    axis=1
).sort_index().dropna()

# Investigate first event
print("\nFIRST EVENT - 19 NOVEMBER 2019")

print(
    sensor_data.loc[
        "2019-11-19 13:30:00":"2019-11-19 15:30:00"
    ]
)

# Investigate second event
print("\nSECOND EVENT - 23 DECEMBER 2019")

print(
    sensor_data.loc[
        "2019-12-23 13:30:00":"2019-12-23 17:00:00"
    ]
)


from train import load_aggregated_csv

# Load sensor datasets
inlet = load_aggregated_csv(
    "Marconi_A2_Inlet_Air_Temp.csv.gz"
).rename(columns={"value": "inlet"})

outlet = load_aggregated_csv(
    "Marconi_A2_Outlet_Air_Temp.csv.gz"
).rename(columns={"value": "outlet"})

power = load_aggregated_csv(
    "Marconi_A2_Power_Consumption.csv.gz"
).rename(columns={"value": "power"})

# Merge datasets
sensor_data = pd.concat(
    [inlet, outlet, power],
    axis=1
).sort_index().dropna()

# First event
print("\nFIRST EVENT - 19 NOVEMBER 2019")

print(
    sensor_data.loc[
        "2019-11-19 13:30":"2019-11-19 15:30"
    ]
)

# Second event
print("\nSECOND EVENT - 23 DECEMBER 2019")

print(
    sensor_data.loc[
        "2019-12-23 13:30":"2019-12-23 17:00"
    ]
)
