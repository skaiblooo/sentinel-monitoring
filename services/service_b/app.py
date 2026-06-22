"""
Service B - simulates a business-logic layer that depends on service_a
(like a backend service calling a database service).

When service_a degrades, service_b's own latency and error rate rise too,
even though service_b's own code never changes - this is the cascading
failure pattern we want our ML model to eventually predict.
"""

import time
import logging
import json
import requests
from datetime import datetime
from flask import Flask, jsonify

app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[
        logging.FileHandler("/app/logs/service_b.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("service_b")

# In Docker Compose, services can reach each other by service name (DNS).
SERVICE_A_URL = "http://service_a:5000/api/work"


def log_event(event_type, status_code, response_time_ms, extra=None):
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "service": "service_b",
        "event": event_type,
        "status_code": status_code,
        "response_time_ms": round(response_time_ms, 2),
    }
    if extra:
        entry.update(extra)
    logger.info(json.dumps(entry))


@app.route("/api/process", methods=["GET"])
def process():
    start = time.time()

    try:
        # Service B's own small processing overhead
        time.sleep(0.005)

        # Call downstream service_a - if it's slow/failing, that pain
        # propagates here too, just like real dependent services.
        upstream_resp = requests.get(SERVICE_A_URL, timeout=5)
        upstream_ok = upstream_resp.status_code == 200

    except requests.exceptions.RequestException:
        upstream_ok = False

    elapsed_ms = (time.time() - start) * 1000

    if not upstream_ok:
        log_event("request_failed", 502, elapsed_ms, {"upstream": "service_a"})
        return jsonify({"error": "upstream service_a failure"}), 502

    log_event("request_success", 200, elapsed_ms)
    return jsonify({"status": "ok", "latency_ms": round(elapsed_ms, 2)})


@app.route("/metrics", methods=["GET"])
def metrics():
    return jsonify({"service": "service_b", "status": "running"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)