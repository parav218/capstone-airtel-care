import json
import os
import pandas as pd

os.makedirs("outputs", exist_ok=True)

ext = pd.read_csv("outputs/extraction_results.csv")
ext = ext[ext["status"] == "accepted"].copy()

tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
scores = pd.read_csv("outputs/churn_scores.csv")
feats = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

df = ext.merge(tickets, on="ticket_id", how="left").merge(scores, on="subscriber_id", how="left")

URG_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}

df["urg_rank"] = df["urgency"].map(URG_ORDER)
df["risk_rank"] = df["risk_band"].map(RISK_ORDER)

q_urg = df.sort_values(["urg_rank", "created_at", "ticket_id"]).head(25).copy()
q_risk = df.sort_values(["urg_rank", "risk_rank", "created_at", "ticket_id"]).head(25).copy()

q_risk[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
    "outputs/priority_queue.csv", index=False
)

base_rate = float(feats["churned"].mean())
urg_subs = q_urg["subscriber_id"].drop_duplicates()
risk_subs = q_risk["subscriber_id"].drop_duplicates()

urg_rate = float(feats[feats["subscriber_id"].isin(urg_subs)]["churned"].mean())
risk_rate = float(feats[feats["subscriber_id"].isin(risk_subs)]["churned"].mean())

eval_out = {
    "base_churn_rate": round(base_rate, 4),
    "urgency_only_distinct_subscribers": int(len(urg_subs)),
    "urgency_only_churn_rate": round(urg_rate, 4),
    "risk_aware_distinct_subscribers": int(len(risk_subs)),
    "risk_aware_churn_rate": round(risk_rate, 4),
    "risk_aware_lift": round(risk_rate / base_rate, 2),
    "urgency_only_low_band_tickets": int((q_urg["risk_band"] == "Low").sum()),
}
with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
    json.dump(eval_out, f, indent=2)

print("E5 queue complete:", eval_out)