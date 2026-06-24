"""
Traffic generator - simulates real user load hitting service_a continuously.
"""

import time
import random
import requests
import os

SERVICE_URL = os.environ.get("SERVICE_URL", "http://localhost:5002/api/request")
def run():
    print(f"Sending traffic to {SERVICE_URL} ... Ctrl+C to stop")
    while True:
        try:
            resp = requests.get(SERVICE_URL, timeout=5)
            print(f"[{resp.status_code}] {resp.text.strip()}")
        except requests.exceptions.RequestException as e:
            print(f"[ERROR] request failed: {e}")
        time.sleep(random.uniform(0.1, 0.5))

if __name__ == "__main__":
    run()