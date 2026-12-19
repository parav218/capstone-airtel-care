import json
import os
import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

os.makedirs("outputs", exist_ok=True)

CAT_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts=2):
    feedback = ""
    total_chars = 0
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        total_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            obj = parse(raw)
        except Exception as e:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {e}"
            continue
        problems = check(obj)
        if not problems:
            return {
                "ticket_id": ticket_id,
                "status": "accepted",
                "attempts": attempt,
                "failure_reason": "",
                "issue_type": obj["issue_type"],
                "urgency": obj["urgency"],
                "prompt_chars": total_chars,
            }
        last_reason = "validation"
        feedback = "Your previous response was invalid: " + "; ".join(problems)

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_chars,
    }


def main():
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).copy()
    chars_before = int(tickets["text"].astype(str).str.len().sum())
    tickets["clean_text"] = tickets["text"].astype(str).map(clean_for_prompt)
    chars_after = int(tickets["clean_text"].str.len().sum())
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)

    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "chars_before": chars_before,
                "chars_after": chars_after,
                "reduction_pct": reduction_pct,
            },
            f,
            indent=2,
        )

    tradeoff_rows = []
    results_2 = None
    for ma in [1, 2, 3]:
        res = [extract(r.ticket_id, r.clean_text, ma) for r in tickets.itertuples(index=False)]
        df_res = pd.DataFrame(res)
        accepted = int((df_res["status"] == "accepted").sum())
        rejected = int((df_res["status"] == "rejected").sum())
        mean_att = round(float(df_res["attempts"].sum()) / len(df_res), 4)
        p_chars = int(df_res["prompt_chars"].sum())
        tradeoff_rows.append((ma, accepted, rejected, mean_att, p_chars))
        if ma == 2:
            results_2 = df_res[
                ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]
            ].copy()

    pd.DataFrame(
        tradeoff_rows,
        columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
    ).to_csv("outputs/extraction_tradeoff.csv", index=False)

    results_2.to_csv("outputs/extraction_results.csv", index=False)

    merged = results_2.merge(tickets[["ticket_id", "category"]], on="ticket_id", how="left")
    acc_df = merged[merged["status"] == "accepted"].copy()
    acc_df["expected_issue"] = acc_df["category"].map(CAT_MAP)
    agreement = round(float((acc_df["issue_type"] == acc_df["expected_issue"]).mean()), 4)
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": int(len(acc_df)), "issue_type_agreement": agreement}, f, indent=2)

    print("E1 extraction complete.")


if __name__ == "__main__":
    main()