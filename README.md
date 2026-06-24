Sentinel — Real-Time System Monitoring with AI Failure Prediction
Sentinel is a small distributed system that simulates cascading microservice failures, ingests the resulting logs through a real data pipeline, and trains a machine learning model to predict failures before they happen — surfaced through a live, auto-refreshing dashboard.
This project was built to demonstrate full end-to-end ownership of a system: infrastructure, data engineering, machine learning, and product-facing visualization — not just a model in a notebook.
What it does

Three containerized microservices call each other in a chain (service_c → service_b → service_a), simulating a real backend dependency graph.
service_a has a simulated memory-leak-like degradation pattern: latency and error rate slowly climb, then the service "restarts" and the cycle repeats — and because of the dependency chain, this failure cascades upward into service_b and service_c.
A traffic generator continuously hits the system, like real user load.
A log ingestion pipeline tails all three services' logs in real time and writes unified, structured records into a SQLite database.
A feature engineering step computes rolling-window trend features (average latency, latency slope, recent error rate) and labels each moment with whether a failure occurs in the near future — a forward-shifted label, the same technique used in real predictive-maintenance systems.
A Random Forest classifier is trained on this data and evaluated with a chronological train/test split (not randomly shuffled — that would leak future information into training).
A live dashboard polls the system every two seconds, runs the trained model on live data, and shows each service's current health and predicted failure risk — with the model periodically retraining in the background to stay current.

Architecture
Traffic generator sends continuous requests into service_c (the gateway), which calls service_b (business logic), which calls service_a (the service with the simulated leak/failure pattern). All three services write structured JSON logs. ingest.py tails those logs and writes unified records into monitoring.db (SQLite). features.py and train.py read from that database, engineer rolling-window features, and train model.pkl (a Random Forest classifier). The dashboard reads live data, runs it through model.pkl, and displays each service's health and predicted failure risk.
The ML approach, honestly
The headline goal — predicting failures "hours or days in advance" — is a claim about the technique, not this specific demo's timescale. The simulated failure cycle here runs over minutes rather than hours, because that's what's practical to demo and iterate on. The underlying method (rolling-window trend features → forward-shifted binary label → classifier) is the same approach used in real predictive-maintenance and early-warning systems; the prediction horizon is just a parameter, and the same pipeline would work on slower, noisier real-world data — with a correspondingly lower (and more realistic) accuracy ceiling than what's shown here.
The model evaluation on this synthetic data shows very high recall and ROC-AUC, which is expected given the deterministic nature of the simulated failure curve — not a claim that this approach would perform identically on messy production data.
Tech stack

Infrastructure: Docker, Docker Compose
Backend services: Python, Flask
Data pipeline: Python, SQLite
ML: pandas, NumPy, scikit-learn (Random Forest, Logistic Regression baseline)
Dashboard: Flask + vanilla JS (deliberately framework-free — the project's value is in the pipeline and model, not the frontend)
Deployment: Google Cloud Compute Engine

Running it locally
Clone the repo, then from the project root run docker compose up --build. Wait about 3 minutes for the initial training cycle to complete, then visit http://localhost:8080.
Project structure

services/ — the three simulated microservices (service_a has the leak/failure pattern, service_b depends on service_a, service_c depends on service_b)
load_testing/ — continuous traffic generator
ingestion/ — log ingestion to SQLite pipeline
trainer/ — periodic feature engineering and model training
dashboard/ — live monitoring UI
features.py, train.py, ingest.py — same logic as above, used for local development outside containers
docker-compose.yml — orchestrates all services

Key engineering decisions worth highlighting

Forward-shifted labeling implemented with a bisect-based time lookup, not pandas' rolling() — rolling windows only look backward in time, so a naive approach silently produces incorrect "future" labels. This was caught and fixed by validating the label distribution against known-healthy and known-failing periods.
Tuned the failure-injection curve to produce a realistic healthy/unhealthy time ratio (roughly 25-40% positive labels) rather than a near-constant failure state — without this, the classification problem becomes trivial and uninformative.
Chronological (not random) train/test split, since shuffling time-series data before splitting leaks future information into training and produces falsely optimistic metrics.
Configurable DATA_DIR across all scripts so the same code runs identically in local development and inside containers sharing a Docker volume.

What I'd improve with more time

Compare the model against a naive threshold-based baseline to quantify the actual lift from ML over a simple alerting rule
Add a proper time-series database (e.g. Prometheus) instead of polling SQLite
Extend to genuinely longer failure horizons using slower-building synthetic patterns
Add authentication and HTTPS for the dashboard if used beyond a demo