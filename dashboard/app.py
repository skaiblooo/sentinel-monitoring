"""
Dashboard backend.

Serves a live status API: for each service, pulls the most recent
events, computes the same rolling features used in training, runs
the trained model to get a "failure probability in the next N seconds"
score, and serves a simple auto-refreshing frontend to visualize it.
"""

import sqlite3
import os
import numpy as np
import pandas as pd
import joblib
from flask import Flask, jsonify, render_template

app = Flask(__name__)

DATA_DIR = os.environ.get("DATA_DIR", ".")
DB_PATH = os.path.join(DATA_DIR, "monitoring.db")
MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")
WINDOW = 10  # must match the WINDOW used in features.py during training

FEATURES = [
    "response_time_ms", "rolling_latency_avg", "rolling_latency_std",
    "rolling_error_rate", "latency_slope"
]

SERVICES = ["service_a", "service_b", "service_c"]


def load_model():
    """Returns the model if it exists, or None if it hasn't been trained
    yet - lets the dashboard start immediately on a fresh server instead
    of crashing while waiting for the first training cycle to finish."""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def get_recent_events(service, limit=WINDOW + 1):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT timestamp, status_code, response_time_ms FROM events "
        "WHERE service = ? ORDER BY timestamp DESC LIMIT ?",
        conn, params=(service, limit)
    )
    conn.close()
    return df.iloc[::-1].reset_index(drop=True)  # back to chronological order


def compute_live_features(df):
    """Mirrors the feature logic in features.py, but only needs to
    compute the single latest feature row for live prediction."""
    if len(df) < WINDOW:
        return None

    recent = df.tail(WINDOW).copy()
    recent["is_error"] = (recent["status_code"] != 200).astype(int)

    latest_latency = recent["response_time_ms"].iloc[-1]
    rolling_latency_avg = recent["response_time_ms"].mean()
    rolling_latency_std = recent["response_time_ms"].std()
    rolling_error_rate = recent["is_error"].mean()
    latency_slope = np.polyfit(range(len(recent)), recent["response_time_ms"], 1)[0]

    return {
        "response_time_ms": latest_latency,
        "rolling_latency_avg": rolling_latency_avg,
        "rolling_latency_std": 0.0 if pd.isna(rolling_latency_std) else rolling_latency_std,
        "rolling_error_rate": rolling_error_rate,
        "latency_slope": latency_slope,
    }


@app.route("/api/status")
def status():
    model = load_model()
    results = {}
    for service in SERVICES:
        df = get_recent_events(service)
        if df.empty:
            results[service] = {"status": "no_data"}
            continue

        feats = compute_live_features(df)
        if feats is None:
            results[service] = {
                "status": "warming_up",
                "latest_latency_ms": round(df["response_time_ms"].iloc[-1], 2)
            }
            continue

        if model is None:
            results[service] = {
                "status": "model_training",
                "latest_latency_ms": round(feats["response_time_ms"], 2)
            }
            continue

        X = pd.DataFrame([feats])[FEATURES]
        fail_prob = float(model.predict_proba(X)[0][1])

        if fail_prob > 0.7:
            health = "danger"
        elif fail_prob > 0.3:
            health = "warning"
        else:
            health = "healthy"

        results[service] = {
            "status": health,
            "fail_probability": round(fail_prob, 3),
            "latest_latency_ms": round(feats["response_time_ms"], 2),
            "rolling_avg_latency_ms": round(feats["rolling_latency_avg"], 2),
            "rolling_error_rate": round(feats["rolling_error_rate"], 3),
        }

    return jsonify(results)


@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)