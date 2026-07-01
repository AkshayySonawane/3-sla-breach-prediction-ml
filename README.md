# SLA Breach Prediction (Machine Learning)

A machine learning model that predicts whether a new IT support ticket is likely to breach its SLA — based on department, priority, agent's current workload, time of creation, and day of week. Built to explore how ML can support the kind of incident/SLA management I handle daily at Infosys, moving from reactive tracking (measuring SLA % after the fact) to proactive risk flagging (predicting breach risk at ticket creation).

## Business Problem

SLA breaches are usually discovered after they've already happened, in weekly/monthly reports. This project asks: **can we predict SLA breach risk the moment a ticket is created**, so high-risk tickets can be proactively reassigned or escalated before they breach?

## Approach

1. **Feature engineering**: the key engineered feature is `Agent Workload` — how many tickets the assigned agent already had open at the time of ticket creation. Combined with priority, department, hour of day, and day of week.
2. **Model**: Random Forest Classifier (`scikit-learn`), trained on 2,259 historical tickets.
3. **Evaluation**: accuracy, precision, recall, F1-score, confusion matrix, and feature importance — not just accuracy alone, since a balanced view matters more for a business risk model.

## Results

| Metric | Score |
|---|---|
| Accuracy | 76.8% |
| Precision | 77.4% |
| Recall | 75.7% |
| F1 Score | 76.5% |

See `output/model_report.txt` for the full classification report and `output/confusion_matrix.png` / `output/feature_importance.png` for visuals.

**Key finding**: Agent workload and ticket priority are the strongest predictors of SLA breach — more predictive than department or location. This matches operational intuition (an overloaded agent breaches SLA regardless of ticket type) but confirms it quantitatively rather than anecdotally.

## Tech Stack

- Python
- pandas — data handling
- scikit-learn — Random Forest Classifier, train/test split, evaluation metrics
- matplotlib — confusion matrix and feature importance visualization
- joblib — model persistence

## Usage

```bash
pip install -r requirements.txt

# 1. Generate the dataset
python generate_data.py

# 2. Train the model (saves model + evaluation charts to output/)
python train_model.py

# 3. Predict SLA breach risk for a new ticket
python predict.py --department Networking --priority Critical --location Pune \
    --agent "A. Sonavane" --workload 9 --hour 19 --day Saturday --sla-target 4
```

Example output:
```
--- SLA Breach Prediction ---
Prediction        : HIGH RISK - Likely to breach SLA
Breach Probability: 60.1%
Recommendation    : Consider reassigning or escalating this ticket now.
```

## Project Structure

```
├── generate_data.py           # Synthetic dataset generator
├── train_model.py             # Model training + evaluation
├── predict.py                 # CLI to predict breach risk for a new ticket
├── data/
│   └── tickets_for_ml.csv     # Training dataset
├── model/
│   └── sla_breach_model.pkl   # Trained model + encoders
├── output/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── model_report.txt
└── requirements.txt
```

## Limitations & Next Steps

- Dataset is synthetic (generated with realistic but simplified business rules), not real production data — a natural next step would be validating against real anonymized ticket logs.
- Could extend with a Flask/Streamlit UI for non-technical users to check breach risk without the CLI.
- Could integrate directly into a ticketing system to flag high-risk tickets automatically at creation.

---
*Built by Akshay Sonavane — Associate System Engineer, Infosys*
