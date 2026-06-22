"""
Service C - simulates a gateway/frontend-facing layer that depends on
service_b (which itself depends on service_a). This is the outermost
layer - if service_a degrades, the pain should show up here too,
just delayed and possibly amplified.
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
        logging.FileHandler("/app/logs/service_c.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("service_c")

SERVICE_B_URL = "http://service_b:5001/api/process"


def log_event(event_type, status_code, response_time_ms, extra=None):
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "service": "service_c",
        "event": event_type,
        "status_code": status_code,
        "response_time_ms": round(response_time_ms, 2),
    }
    if extra:
        entry.update(extra)
    logger.info(json.dumps(entry))


@app.route("/api/request", methods=["GET"])
def handle_request():
    start = time.time()

    try:
        time.sleep(0.003)
        upstream_resp = requests.get(SERVICE_B_URL, timeout=5)
        upstream_ok = upstream_resp.status_code == 200
    except requests.exceptions.RequestException:
        upstream_ok = False

    elapsed_ms = (time.time() - start) * 1000

    if not upstream_ok:
        log_event("request_failed", 502, elapsed_ms, {"upstream": "service_b"})
        return jsonify({"error": "upstream service_b failure"}), 502

    log_event("request_success", 200, elapsed_ms)
    return jsonify({"status": "ok", "latency_ms": round(elapsed_ms, 2)})


@app.route("/metrics", methods=["GET"])
def metrics():
    return jsonify({"service": "service_c", "status": "running"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002)