from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports" / "sensor_investigation"

EVENTS = [
    {
        "name": "november_19_2019",
        "title": "November 19, 2019 around 14:00",
        "before": ("2019-11-19 13:00:00", "2019-11-19 13:50:00"),
        "during": ("2019-11-19 14:00:00", "2019-11-19 14:50:00"),
        "after": ("2019-11-19 15:00:00", "2019-11-19 15:50:00"),
    },
    {
        "name": "december_23_2019",
        "title": "December 23, 2019 from 14:20 to 15:00",
        "before": ("2019-12-23 13:20:00", "2019-12-23 14:10:00"),
        "during": ("2019-12-23 14:20:00", "2019-12-23 15:00:00"),
        "after": ("2019-12-23 15:10:00", "2019-12-23 16:00:00"),
    },
]


def load_event_window(filename, start, end):
    """Read only the relevant time window from a compressed raw sensor CSV."""
    pieces = []
    path = DATA_DIR / filename
    for chunk in pd.read_csv(path, compression="gzip", chunksize=1000):
        chunk["index"] = pd.to_datetime(chunk["index"], errors="coerce")
        selected = chunk.loc[
            (chunk["index"] >= start) & (chunk["index"] <= end)
        ].copy()
        if not selected.empty:
            pieces.append(selected.set_index("index"))

    if not pieces:
        raise ValueError(f"No readings found for {start} to {end} in {filename}")

    result = pd.concat(pieces).sort_index()
    result.columns = [str(column) for column in result.columns]
    return result.apply(pd.to_numeric, errors="coerce")


def sensor_statistics(readings):
    """Calculate summary statistics for every individual sensor."""
    return pd.DataFrame(
        {
            "sensor": readings.columns,
            "mean": readings.mean(axis=0).values,
            "median": readings.median(axis=0).values,
            "standard_deviation": readings.std(axis=0).values,
            "minimum": readings.min(axis=0).values,
            "maximum": readings.max(axis=0).values,
            "reading_count": readings.count(axis=0).values,
        }
    )


def classify_outliers(before, during):
    """
    Compare each sensor's during-period median with its before-period baseline.

    The median absolute deviation is a robust outlier measure. A 0.5 degree
    minimum tolerance avoids labeling tiny normal variations when MAD is zero.
    """
    baseline_median = before.median(axis=0)
    mad = (before - baseline_median).abs().median(axis=0)
    threshold = np.maximum(3 * 1.4826 * mad, 0.5)
    during_median = during.median(axis=0)
    difference = during_median - baseline_median

    return pd.DataFrame(
        {
            "sensor": before.columns,
            "baseline_median": baseline_median.values,
            "during_median": during_median.values,
            "difference_during_minus_before": difference.values,
            "threshold_c": threshold.values,
            "classification": np.where(
                difference > threshold,
                "unusually high",
                np.where(difference < -threshold, "unusually low", "normal"),
            ),
        }
    )


def save_distribution_chart(
    event_dir,
    event_name,
    sensor_type,
    phase_readings,
):
    fig, ax = plt.subplots(figsize=(12, 6))

    data = []
    labels = []
    for phase_name, readings in phase_readings.items():
        values = readings.to_numpy(dtype=float).ravel()
        values = values[np.isfinite(values)]
        data.append(values)
        labels.append(phase_name)

    ax.boxplot(data, tick_labels=labels, showfliers=True)
    ax.set_title(
        f"{sensor_type.capitalize()} sensor distribution - {event_name}"
    )
    ax.set_ylabel("Temperature (°C)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        event_dir / f"{event_name}_{sensor_type}_distribution.png",
        dpi=150,
    )
    plt.close(fig)


def save_sensor_timeline_chart(event_dir, event_name, sensor_type, data, phases):
    mean_by_timestamp = data.mean(axis=1)
    std_by_timestamp = data.std(axis=1)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(
        mean_by_timestamp.index,
        mean_by_timestamp.values,
        marker="o",
        linewidth=2,
        label="Mean across sensors",
    )
    ax.fill_between(
        mean_by_timestamp.index,
        mean_by_timestamp.values - std_by_timestamp.values,
        mean_by_timestamp.values + std_by_timestamp.values,
        alpha=0.20,
        label="One sensor standard deviation",
    )

    colors = {"Before": "tab:green", "During": "tab:red", "After": "tab:blue"}
    for phase_name, (start, end) in phases.items():
        ax.axvspan(
            pd.Timestamp(start),
            pd.Timestamp(end),
            color=colors[phase_name],
            alpha=0.10,
            label=phase_name,
        )

    ax.set_title(f"{sensor_type.capitalize()} sensor readings - {event_name}")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(ncol=4)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(
        event_dir / f"{event_name}_{sensor_type}_timeline.png",
        dpi=150,
    )
    plt.close(fig)


def investigate_event(event):
    event_dir = REPORT_DIR / event["name"]
    event_dir.mkdir(parents=True, exist_ok=True)
    event_start = min(event["before"][0], event["during"][0], event["after"][0])
    event_end = max(event["before"][1], event["during"][1], event["after"][1])

    summary_rows = []
    findings = [f"Event: {event['title']}", ""]

    for sensor_type, filename in [
        ("inlet", "Marconi_A2_Inlet_Air_Temp.csv.gz"),
        ("outlet", "Marconi_A2_Outlet_Air_Temp.csv.gz"),
    ]:
        data = load_event_window(filename, event_start, event_end)

        phases = {
            "Before": event["before"],
            "During": event["during"],
            "After": event["after"],
        }
        phase_readings = {}

        for phase_name, (start, end) in phases.items():
            readings = data.loc[
                (data.index >= pd.Timestamp(start))
                & (data.index <= pd.Timestamp(end))
            ]
            phase_readings[phase_name] = readings

            statistics = sensor_statistics(readings)
            statistics.insert(0, "sensor_type", sensor_type)
            statistics.insert(1, "phase", phase_name)
            summary_rows.append(statistics)

        outliers = classify_outliers(
            phase_readings["Before"],
            phase_readings["During"],
        )
        outliers.insert(0, "sensor_type", sensor_type)
        outliers.to_csv(
            event_dir / f"{event['name']}_{sensor_type}_outlier_flags.csv",
            index=False,
        )

        high_count = int((outliers["classification"] == "unusually high").sum())
        low_count = int((outliers["classification"] == "unusually low").sum())
        normal_count = int((outliers["classification"] == "normal").sum())

        before_mean = float(phase_readings["Before"].to_numpy().mean())
        during_mean = float(phase_readings["During"].to_numpy().mean())
        after_mean = float(phase_readings["After"].to_numpy().mean())

        findings.append(
            f"{sensor_type.capitalize()} sensors: before mean={before_mean:.3f} C, "
            f"during mean={during_mean:.3f} C, after mean={after_mean:.3f} C."
        )
        findings.append(
            f"{sensor_type.capitalize()} outlier counts: "
            f"{high_count} unusually high, {low_count} unusually low, "
            f"{normal_count} normal."
        )

        save_distribution_chart(
            event_dir,
            event["name"],
            sensor_type,
            phase_readings,
        )
        save_sensor_timeline_chart(
            event_dir,
            event["name"],
            sensor_type,
            data,
            phases,
        )

    if summary_rows:
        pd.concat(summary_rows, ignore_index=True).to_csv(
            event_dir / f"{event['name']}_sensor_statistics.csv",
            index=False,
        )

    findings.append(
        "An unusually high or low reading is only a statistical change and "
        "does not by itself prove sensor or hardware failure."
    )

    (event_dir / f"{event['name']}_findings.txt").write_text(
        "\n".join(findings),
        encoding="utf-8",
    )


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for event in EVENTS:
        investigate_event(event)
        print(f"Completed: {event['title']}")

    print(f"Reports saved under: {REPORT_DIR}")


if __name__ == "__main__":
    main()
