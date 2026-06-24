"""
Train and evaluate failure-prediction models on features.csv.

Key design choices explained inline:
- Chronological train/test split (NOT random shuffle) - this is critical
  for time-series data, otherwise the model can "see the future" during
  training and your evaluation numbers will be falsely optimistic.
- We evaluate with precision/recall/ROC-AUC, not just accuracy, because
  accuracy is misleading on imbalanced classes and doesn't tell you
  what actually matters for an early-warning system: did we catch the
  real incidents (recall), and how often did we cry wolf (precision)?
"""

import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix
)
import joblib

DATA_DIR = os.environ.get("DATA_DIR", ".")

FEATURES = [
    "response_time_ms", "rolling_latency_avg", "rolling_latency_std",
    "rolling_error_rate", "latency_slope"
]
LABEL = "will_fail_soon"


def load_data():
    df = pd.read_csv(os.path.join(DATA_DIR, "features.csv"), parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def chronological_split(df, train_frac=0.7):
    """Split by time, not randomly - train on the earlier portion,
    test on the later portion, per service so each service's timeline
    is respected independently."""
    train_parts, test_parts = [], []
    for service in df["service"].unique():
        sub = df[df["service"] == service].sort_values("timestamp")
        cutoff = int(len(sub) * train_frac)
        train_parts.append(sub.iloc[:cutoff])
        test_parts.append(sub.iloc[cutoff:])
    return pd.concat(train_parts), pd.concat(test_parts)


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print(f"\n=== {name} ===")
    print(classification_report(y_test, preds, target_names=["healthy", "will_fail_soon"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))
    print(f"ROC-AUC: {roc_auc_score(y_test, probs):.3f}")


def main():
    df = load_data()
    train_df, test_df = chronological_split(df)

    print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)}")
    print(f"Train positive rate: {train_df[LABEL].mean():.2%}")
    print(f"Test positive rate: {test_df[LABEL].mean():.2%}")

    X_train, y_train = train_df[FEATURES], train_df[LABEL]
    X_test, y_test = test_df[FEATURES], test_df[LABEL]

    # Logistic Regression needs scaled features to converge well and
    # for its coefficients to be comparably interpretable.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logreg = LogisticRegression(max_iter=1000, class_weight="balanced")
    logreg.fit(X_train_scaled, y_train)
    evaluate("Logistic Regression (baseline)", logreg, X_test_scaled, y_test)

    # Show which features the baseline model leaned on most - good
    # for understanding (and explaining in an interview) what signal
    # actually drives the prediction.
    print("\nLogistic Regression coefficients (higher = stronger 'failure soon' signal):")
    for feat, coef in sorted(zip(FEATURES, logreg.coef_[0]), key=lambda x: -abs(x[1])):
        print(f"  {feat}: {coef:.3f}")

    # Random Forest doesn't need scaling, and generally handles
    # nonlinear trend patterns (like our slope/std features) better.
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
    )
    rf.fit(X_train, y_train)
    evaluate("Random Forest (improved)", rf, X_test, y_test)

    print("\nRandom Forest feature importances:")
    for feat, imp in sorted(zip(FEATURES, rf.feature_importances_), key=lambda x: -x[1]):
        print(f"  {feat}: {imp:.3f}")

    # Save the better model + scaler for use in the dashboard later.
    joblib.dump(rf, os.path.join(DATA_DIR, "model.pkl"))
    joblib.dump(scaler, os.path.join(DATA_DIR, "scaler.pkl"))
    print("\nSaved model.pkl (Random Forest)")


if __name__ == "__main__":
    main()