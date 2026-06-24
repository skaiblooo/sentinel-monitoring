"""
Feature engineering + labeling for failure prediction.

Reads raw events from monitoring.db, builds rolling-window features
per service (so the model can see *trends*, not just instant values),
and creates a forward-shifted label: "will this service fail within
the next HORIZON_SECONDS seconds?"

This forward-shifted label is the core trick behind predictive
maintenance / early-warning systems in general - the same technique
works whether HORIZON_SECONDS is 30 or 21600 (6 hours), you'd just
need historical data spanning that horizon to train on.
"""

import sqlite3
import pandas as pd
import numpy as np
import bisect
import os

DATA_DIR = os.environ.get("DATA_DIR", ".")
DB_PATH = os.path.join(DATA_DIR, "monitoring.db")
# How far ahead we want to predict failure. Our simulated leak cycle
# is compressed into minutes, so we use a short horizon here - but the
# same code works unchanged with a longer horizon given slower-building
# real-world data.
HORIZON_SECONDS = 15

# Rolling window size for computing trend features (in rows, since our
# events arrive at roughly fixed intervals during steady traffic).
WINDOW = 10


def load_events():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT timestamp, service, event, status_code, response_time_ms, leak_factor "
        "FROM events ORDER BY timestamp", conn
    )
    conn.close()
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
    df["is_error"] = (df["event"] == "request_failed").astype(int)
    return df


def build_features_for_service(df, service_name):
    sub = df[df["service"] == service_name].copy().reset_index(drop=True)
    if len(sub) < WINDOW + 1:
        return pd.DataFrame()

    # Rolling features: trend over the last WINDOW requests, not just
    # the current value. This is what lets the model see something
    # "building" rather than reacting only after things are already bad.
    sub["rolling_latency_avg"] = sub["response_time_ms"].rolling(WINDOW).mean()
    sub["rolling_latency_std"] = sub["response_time_ms"].rolling(WINDOW).std()
    sub["rolling_error_rate"] = sub["is_error"].rolling(WINDOW).mean()

    # Slope of latency over the window - positive means things are
    # actively getting worse, which is a stronger signal than the
    # absolute latency value alone.
    sub["latency_slope"] = sub["response_time_ms"].rolling(WINDOW).apply(
        lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) == WINDOW else np.nan
    )

    # Forward-shifted label: does a failure occur within the next
    # HORIZON_SECONDS seconds from this row's timestamp?
    #
    # pandas .rolling() only looks BACKWARD in time, so we can't use it
    # directly for a forward-looking label. Instead: get the timestamps
    # of every error event for this service, then for each row, binary-
    # search for whether any error timestamp falls within the next
    # HORIZON_SECONDS - this is correct regardless of how unevenly
    # spaced the events are.
    error_times = sub.loc[sub["is_error"] == 1, "timestamp"].sort_values().tolist()
    horizon = pd.Timedelta(seconds=HORIZON_SECONDS)

    def will_fail_soon(row_time):
        window_end = row_time + horizon
        # index of first error timestamp strictly after row_time
        i = bisect.bisect_right(error_times, row_time)
        if i < len(error_times) and error_times[i] <= window_end:
            return 1.0
        return 0.0

    sub["will_fail_soon"] = sub["timestamp"].apply(will_fail_soon)
    sub["service"] = service_name
    return sub.dropna(subset=[
        "rolling_latency_avg", "rolling_latency_std",
        "rolling_error_rate", "latency_slope", "will_fail_soon"
    ])


def build_dataset():
    df = load_events()
    frames = []
    for service in df["service"].unique():
        frames.append(build_features_for_service(df, service))
    full = pd.concat(frames, ignore_index=True)
    return full


if __name__ == "__main__":
    dataset = build_dataset()
    print(dataset[[
        "timestamp", "service", "response_time_ms", "rolling_latency_avg",
        "latency_slope", "rolling_error_rate", "will_fail_soon"
    ]].tail(20))
    print(f"\nTotal rows: {len(dataset)}")
    print(f"Positive label rate: {dataset['will_fail_soon'].mean():.2%}")
    dataset.to_csv(os.path.join(DATA_DIR, "features.csv"), index=False)
    print("Saved to features.csv")