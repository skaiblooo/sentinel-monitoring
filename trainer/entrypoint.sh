#!/bin/sh
echo "Trainer started. Waiting for initial data..."
sleep 180

while true; do
    echo "Running feature engineering..."
    python features.py

    echo "Training model..."
    python train.py

    echo "Training cycle complete. Sleeping before next retrain..."
    sleep 600
done