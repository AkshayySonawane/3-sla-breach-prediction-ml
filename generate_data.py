"""
Generates a synthetic IT helpdesk dataset for SLA Breach Prediction.
Includes an engineered 'Agent Workload' feature (number of tickets the
agent already had open at the time this ticket was created) — this is
the key signal used to predict whether a new ticket will breach SLA.

Approach: compute a deterministic "risk index" from realistic business
factors (workload, priority, time of day, weekend, department), add a
small amount of random noise, then threshold at the median so the
dataset is roughly balanced (~50/50) while still containing a genuine,
learnable pattern for the model to find.
"""
import random
import csv
from datetime import datetime, timedelta
import statistics

random.seed(7)

departments = ["Networking", "Hardware", "Software", "Access Management", "Cloud Support"]
priorities = ["Low", "Medium", "High", "Critical"]
priority_weights = [0.35, 0.35, 0.22, 0.08]
sla_target_by_priority = {"Low": 48, "Medium": 24, "High": 8, "Critical": 4}
locations = ["Mumbai", "Pune", "Bengaluru", "Hyderabad", "Remote - US Client"]
agents = ["A. Sonavane", "R. Kulkarni", "S. Iyer", "P. Deshmukh", "M. Nair", "K. Shah", "J. Verma"]

start_date = datetime(2025, 1, 1)
raw_rows = []
ticket_id = 8000
agent_open_load = {a: 0 for a in agents}

for day in range(270):
    date = start_date + timedelta(days=day)
    weekday = date.weekday()
    daily_tickets = random.randint(5, 16)
    if weekday >= 5:
        daily_tickets = max(2, daily_tickets // 3)

    for _ in range(daily_tickets):
        ticket_id += 1
        dept = random.choice(departments)
        priority = random.choices(priorities, weights=priority_weights)[0]
        location = random.choice(locations)
        agent = random.choice(agents)
        hour = random.randint(8, 20)
        sla_target = sla_target_by_priority[priority]
        workload = agent_open_load[agent]

        risk = 0.0
        risk += workload * 1.0
        risk += {"Critical": 4.0, "High": 2.2, "Medium": 0.8, "Low": 0.0}[priority]
        risk += 1.5 if hour >= 17 else 0
        risk += 2.0 if weekday >= 5 else 0
        risk += 0.8 if dept in ("Networking", "Cloud Support") else 0
        risk += random.gauss(0, 1.4)

        raw_rows.append(dict(
            ticket_id=ticket_id, date=date, hour=hour, weekday=weekday,
            dept=dept, priority=priority, location=location, agent=agent,
            workload=workload, sla_target=sla_target, risk=risk
        ))

        agent_open_load[agent] = min(workload + 1, 12)
        if random.random() < 0.6 and agent_open_load[agent] > 0:
            agent_open_load[agent] -= 1

median_risk = statistics.median(r["risk"] for r in raw_rows)

rows = []
for r in raw_rows:
    breached = r["risk"] > median_risk
    within_sla = "No" if breached else "Yes"
    sla_target = r["sla_target"]

    if breached:
        resolution_hours = round(random.uniform(sla_target * 1.05, sla_target * 2.8), 2)
    else:
        resolution_hours = round(random.uniform(0.5, sla_target * 0.95), 2)

    rows.append([
        f"TCK-{r['ticket_id']}", r["date"].strftime("%Y-%m-%d"), r["hour"],
        r["date"].strftime("%A"), r["dept"], r["priority"], r["location"],
        r["agent"], r["workload"], sla_target, resolution_hours, within_sla
    ])

with open("data/tickets_for_ml.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Ticket ID", "Date Created", "Hour Created", "Day of Week",
        "Department", "Priority", "Location", "Agent", "Agent Workload",
        "SLA Target (hrs)", "Resolution Hours", "Within SLA"
    ])
    writer.writerows(rows)

print(f"Generated {len(rows)} tickets -> data/tickets_for_ml.csv")
