
import pandas as pd
import matplotlib.pyplot as plt

# Load predictions
data = pd.read_csv("backend/models/test_predictions.csv")

# Display first five rows
print(data.head())

# Plot actual vs predicted
plt.figure(figsize=(14, 6))

plt.plot(
    data["actual"].values[:200],
    label="Actual Temperature"
)

plt.plot(
    data["predicted"].values[:200],
    label="Predicted Temperature"
)

plt.xlabel("Time Steps")
plt.ylabel("Outlet Temperature (°C)")

plt.title("Actual vs Predicted Temperature")

plt.legend()
plt.grid()

plt.show()
