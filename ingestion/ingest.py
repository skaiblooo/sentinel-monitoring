"""
Log ingestion pipeline.

Continuously tails the log files from all three services, parses each
JSON line, and writes unified records into a local SQLite database.

This mimics the real pattern: log shippers -> central store -> queryable data.
We're using SQLite instead of Elasticsearch/Loki/etc because it requires
zero extra infrastructure, but the unified schema is the real lesson here.

Run this from the sentinel/ project root.
"""

import json
import time
import sqlite3
import os

DATA_DIR = os.environ.get("DATA_DIR", ".")
DB_PATH = os.path.join(DATA_DIR, "monitoring.db")

LOG_FILES = {
    "service_a": os.environ.get("LOG_A", "services/service_a/logs/service_a.log"),
    "service_b": os.environ.get("LOG_B", "services/service_b/logs/service_b.log"),
    "service_c": os.environ.get("LOG_C", "services/service_c/logs/service_c.log"),
}


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            service TEXT,
            event TEXT,
            status_code INTEGER,
            response_time_ms REAL,
            leak_factor REAL,
            upstream TEXT,
            ingested_at TEXT
        )
    """)
    conn.commit()
    return conn


def insert_record(conn, record):
    conn.execute("""
        INSERT INTO events
        (timestamp, service, event, status_code, response_time_ms, leak_factor, upstream, ingested_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        record.get("timestamp"),
        record.get("service"),
        record.get("event"),
        record.get("status_code"),
        record.get("response_time_ms"),
        record.get("leak_factor"),
        record.get("upstream"),
        time.strftime("%Y-%m-%dT%H:%M:%S"),
    ))
    conn.commit()


def parse_line(line):
    """Parse a JSON log line, skipping anything that isn't valid JSON
    (e.g. Flask's own dev-server access logs)."""
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def run():
    conn = init_db()
    print(f"Ingestion pipeline started. Writing to {DB_PATH}")

    # Poll all three log files in a simple round-robin loop, reading any
    # new lines appended since the last check - like a lightweight `tail -f`
    # across multiple files at once.
    handles = {}
    positions = {}
    for name, path in LOG_FILES.items():
        while not os.path.exists(path):
            print(f"Waiting for log file: {path}")
            time.sleep(1)
        handles[name] = open(path, "r")
        handles[name].seek(0, os.SEEK_END)

    try:
        while True:
            any_new = False
            for name, fh in handles.items():
                line = fh.readline()
                if line:
                    any_new = True
                    record = parse_line(line.strip())
                    if record:
                        insert_record(conn, record)
                        print(f"[{name}] ingested: {record.get('event')} "
                              f"({record.get('response_time_ms')}ms)")
            if not any_new:
                time.sleep(0.3)
    except KeyboardInterrupt:
        print("\nIngestion stopped.")
    finally:
        for fh in handles.values():
            fh.close()
        conn.close()


if __name__ == "__main__":
    run()