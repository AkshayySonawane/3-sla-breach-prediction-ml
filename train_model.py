"""
SLA Breach Prediction — Model Training

Trains a classifier to predict whether a new IT support ticket will
breach its SLA, based on department, priority, location, agent workload,
time of creation, and day of week.

Business use case: flag high-risk tickets at creation time so they can
be proactively escalated or reassigned before they breach SLA.

Usage:
    python train_model.py
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)
import joblib
from pathlib import Path

Path("output").mkdir(exist_ok=True)
Path("model").mkdir(exist_ok=True)

df = pd.read_csv("data/tickets_for_ml.csv")

# Target: 1 = breached SLA, 0 = within SLA
df["Breached"] = (df["Within SLA"] == "No").astype(int)

# Features
categorical_cols = ["Department", "Priority", "Location", "Agent", "Day of Week"]
numeric_cols = ["Hour Created", "Agent Workload", "SLA Target (hrs)"]

encoders = {}
df_encoded = df.copy()
for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    encoders[col] = le

feature_cols = categorical_cols + numeric_cols
X = df_encoded[feature_cols]
y = df_encoded["Breached"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200, max_depth=8, random_state=42, class_weight="balanced"
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("=== Model Performance ===")
print(f"Accuracy : {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall   : {rec:.3f}")
print(f"F1 Score : {f1:.3f}")
print()
print(classification_report(y_test, y_pred, target_names=["Within SLA", "Breached"]))

with open("output/model_report.txt", "w") as f:
    f.write("SLA Breach Prediction - Model Performance\n")
    f.write("=" * 45 + "\n\n")
    f.write(f"Accuracy : {acc:.3f}\n")
    f.write(f"Precision: {prec:.3f}\n")
    f.write(f"Recall   : {rec:.3f}\n")
    f.write(f"F1 Score : {f1:.3f}\n\n")
    f.write(classification_report(y_test, y_pred, target_names=["Within SLA", "Breached"]))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Within SLA", "Breached"])
fig, ax = plt.subplots(figsize=(5, 5))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("Confusion Matrix - SLA Breach Prediction")
plt.tight_layout()
plt.savefig("output/confusion_matrix.png", dpi=150)
plt.close()

# Feature importance
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
importances.plot(kind="barh", ax=ax, color="#1F3864")
plt.title("Feature Importance - What Drives SLA Breaches")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("output/feature_importance.png", dpi=150)
plt.close()

joblib.dump({"model": model, "encoders": encoders, "feature_cols": feature_cols},
            "model/sla_breach_model.pkl")

print("\nSaved: model/sla_breach_model.pkl")
print("Saved: output/confusion_matrix.png")
print("Saved: output/feature_importance.png")
print("Saved: output/model_report.txt")
