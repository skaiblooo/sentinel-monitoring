"""
Service A - a fake microservice that simulates a real API,
including a slow-building failure pattern (like a memory leak).

This exists so we have realistic logs + metrics to feed our
anomaly detection model later. The "leak_factor" grows over time
to simulate degrading performance before a crash, then resets -
just like a real service that gets restarted after an incident.
"""

import time
import random
import logging
import json
from datetime import datetime
from flask import Flask, jsonify, request

app = Flask(__name__)

# --- Logging setup: structured JSON logs, like a real production service ---
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[
        logging.FileHandler("/app/logs/service_a.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("service_a")
# --- Simulated internal "health" state ---
state = {
    "leak_factor": 0.0,       # grows over time, simulates memory leak
    "start_time": time.time(),
}


def log_event(event_type, status_code, response_time_ms, extra=None):
    """Emit a structured JSON log line - mimics what real services log."""
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "service": "service_a",
        "event": event_type,
        "status_code": status_code,
        "response_time_ms": round(response_time_ms, 2),
    }
    if extra:
        entry.update(extra)
    logger.info(json.dumps(entry))


@app.route("/api/work", methods=["GET"])
def do_work():
    start = time.time()

    # Leak factor slowly increases response time and error chance over time
    # until it "crashes" (simulated restart), then resets - just like real
    # incidents where a service degrades for hours before failing.
    state["leak_factor"] += 0.001

    base_latency = 50  # ms baseline
    degraded_latency = base_latency + (state["leak_factor"] ** 2) * 500
    jitter = random.uniform(-10, 10)
    simulated_latency = max(5, degraded_latency + jitter)

    # Simulate the actual delay (scaled down so testing isn't painfully slow)
    time.sleep(simulated_latency / 1000 / 5)

    # Error probability increases as leak_factor grows
    error_chance = 0.0 if state["leak_factor"] < 1.2 else min(0.9, (state["leak_factor"] - 1.2) * 0.6)
    failed = random.random() < error_chance

    elapsed_ms = (time.time() - start) * 1000

    if failed:
        log_event("request_failed", 500, elapsed_ms,
                   {"leak_factor": round(state["leak_factor"], 4)})
        # Simulate a "crash and restart" once things get bad enough
        if state["leak_factor"] > 2.0:
            state["leak_factor"] = 0.0
            logger.info(json.dumps({
                "timestamp": datetime.utcnow().isoformat(),
                "service": "service_a",
                "event": "service_restarted",
            }))
        return jsonify({"error": "internal server error"}), 500

    log_event("request_success", 200, elapsed_ms,
               {"leak_factor": round(state["leak_factor"], 4)})
    return jsonify({"status": "ok", "latency_ms": round(elapsed_ms, 2)})


@app.route("/metrics", methods=["GET"])
def metrics():
    """A simple metrics endpoint - in a real system, Prometheus would scrape this."""
    uptime = time.time() - state["start_time"]
    return jsonify({
        "uptime_seconds": round(uptime, 1),
        "leak_factor": round(state["leak_factor"], 4),
        "simulated_cpu_percent": min(99, 20 + state["leak_factor"] * 30),
        "simulated_memory_mb": 100 + state["leak_factor"] * 200,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)