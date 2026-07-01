"""
Predict SLA breach risk for a new ticket using the trained model.

Usage:
    python predict.py --department Networking --priority High --location Pune \
        --agent "A. Sonavane" --workload 5 --hour 18 --day Friday --sla-target 8
"""
import argparse
import joblib
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Predict SLA breach risk for a new ticket.")
    parser.add_argument("--department", required=True,
                         choices=["Networking", "Hardware", "Software", "Access Management", "Cloud Support"])
    parser.add_argument("--priority", required=True, choices=["Low", "Medium", "High", "Critical"])
    parser.add_argument("--location", required=True,
                         choices=["Mumbai", "Pune", "Bengaluru", "Hyderabad", "Remote - US Client"])
    parser.add_argument("--agent", required=True)
    parser.add_argument("--workload", type=int, required=True, help="Agent's current open ticket count")
    parser.add_argument("--hour", type=int, required=True, help="Hour ticket created (0-23)")
    parser.add_argument("--day", required=True,
                         choices=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    parser.add_argument("--sla-target", type=float, required=True, help="SLA target in hours")
    args = parser.parse_args()

    bundle = joblib.load("model/sla_breach_model.pkl")
    model, encoders, feature_cols = bundle["model"], bundle["encoders"], bundle["feature_cols"]

    row = {
        "Department": args.department, "Priority": args.priority, "Location": args.location,
        "Agent": args.agent, "Day of Week": args.day, "Hour Created": args.hour,
        "Agent Workload": args.workload, "SLA Target (hrs)": args.sla_target,
    }

    encoded = {}
    for col in ["Department", "Priority", "Location", "Agent", "Day of Week"]:
        le = encoders[col]
        try:
            encoded[col] = le.transform([row[col]])[0]
        except ValueError:
            print(f"Warning: unseen value '{row[col]}' for {col}, using most common category.")
            encoded[col] = 0
    encoded["Hour Created"] = args.hour
    encoded["Agent Workload"] = args.workload
    encoded["SLA Target (hrs)"] = args.sla_target

    X = pd.DataFrame([encoded])[feature_cols]
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0][1]  # probability of breach

    print("\n--- SLA Breach Prediction ---")
    print(f"Prediction     : {'HIGH RISK - Likely to breach SLA' if pred == 1 else 'Likely within SLA'}")
    print(f"Breach Probability: {proba:.1%}")
    if proba > 0.6:
        print("Recommendation : Consider reassigning or escalating this ticket now.")


if __name__ == "__main__":
    main()
