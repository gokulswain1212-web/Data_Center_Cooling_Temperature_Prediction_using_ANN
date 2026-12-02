
import matplotlib.pyplot as plt

from inspect_events import data

# First event
first_event = data.loc[
    "2019-11-19 13:00":"2019-11-19 16:00"
]

# Second event
second_event = data.loc[
    "2019-12-23 13:00":"2019-12-23 17:30"
]

# Plot first event
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

for ax, column in zip(axes, ["inlet", "outlet", "power"]):
    ax.plot(first_event.index, first_event[column], marker="o")
    ax.set_ylabel(column.capitalize())
    ax.grid(True)

fig.suptitle("First Event: November 19, 2019")
plt.tight_layout()
plt.show()

# Plot second event
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

for ax, column in zip(axes, ["inlet", "outlet", "power"]):
    ax.plot(second_event.index, second_event[column], marker="o")
    ax.set_ylabel(column.capitalize())
    ax.grid(True)

fig.suptitle("Second Event: December 23, 2019")
plt.tight_layout()
plt.show()
