
import pandas as pd
from train import load_aggregated_csv

print("Loading sensor datasets...")

# Load inlet temperature
inlet = load_aggregated_csv(
    "Marconi_A2_Inlet_Air_Temp.csv.gz"
).rename(columns={"value": "inlet"})

print("Inlet loaded")

# Load outlet temperature
outlet = load_aggregated_csv(
    "Marconi_A2_Outlet_Air_Temp.csv.gz"
).rename(columns={"value": "outlet"})

print("Outlet loaded")

# Load power consumption
power = load_aggregated_csv(
    "Marconi_A2_Power_Consumption.csv.gz"
).rename(columns={"value": "power"})

print("Power loaded")

# Combine datasets
data = pd.concat(
    [inlet, outlet, power],
    axis=1
).sort_index().dropna()

print("\nCombined dataset shape:")
print(data.shape)

# First temperature event
print("\nFIRST EVENT")

print(
    data.loc[
        "2019-11-19 13:30":"2019-11-19 15:30"
    ].to_string()
)

# Second temperature event
print("\nSECOND EVENT")

print(
    data.loc[
        "2019-12-23 13:30":"2019-12-23 17:00"
    ].to_string()
)

print("\nInvestigation completed!")
