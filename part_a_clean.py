import pandas as pd
import numpy as np
import os
import hashlib
import random
import json

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all, remove_duplicates
from schema_check import validate_table

# Column order of the final tables (graded, do not reorder)
CLEAN_SUB_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
    "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
    "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]
TICKET_COLUMNS = [
    "ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
    "city", "agent_id", "resolution_hours", "text",
]


def helper_for_missing_values(ps: pd.Series,extra_na: list =None):
    is_na = ps.isnull()

    # if it contains strings/objects , check for blanks & placeholders
    if pd.api.types.is_string_dtype(ps) or pd.api.types.is_object_dtype(ps):
        placeholders = {"","na","null","none"}
        if extra_na:
            placeholders.update(x.strip().lower() for x in extra_na)
 
        cleaned=ps.dropna().astype(str).str.strip().str.lower()
        is_text_na = cleaned.isin(placeholders).reindex(ps.index,fill_value=False)
        return is_na | is_text_na
    return is_na
    





def audit_subscribers(df,plans):
    """
    It takes a dataframe and planes table.
    And it returns the 14 checks as an orderd list of (check, values) pairs.

    """
    tenure =pd.to_numeric(df["tenure_months"], errors="coerce")
    charges =pd.to_numeric(df["monthly_charges_inr"], errors="coerce")

    #check 1:length of the raw datadrame
    rows =df.shape[0]

    #check 2: duplicate rows in the raw dataframe
    exact_duplicate_rows =df.duplicated().sum()

    #check 3: drop the exact duplicate from the raw data then check for subscriber_id already appeared

    df_with_no_exact_duplicates = df.drop_duplicates()
    key_duplicate_rows_after_exact = df_with_no_exact_duplicates.duplicated(subset="subscriber_id").sum()

    #check 4: missing tenure months

    missing_tenure_months= helper_for_missing_values(df["tenure_months"]).sum()

    #check 5: missing monthly charges in inr

    missing_monthly_charges_inr = helper_for_missing_values(df["monthly_charges_inr"]).sum()

    #check 6: missing support calls 30 days

    missing_support_calls_30d = helper_for_missing_values(df["support_calls_30d"]).sum()

    #check 7: missing plan_id

    missing_plan_id = helper_for_missing_values(df["plan_id"]).sum()

    #check 8: Number of distinct raw strings

    contract_distinct_raw = df["contract"].nunique()

    #check 9: Number of distinct raw strings

    city_distinct_raw = df["city"].nunique()

    #check 10: Among numeric values only, count those outside 1 to 72

    tenure_out_of_range = ((tenure < 1) | (tenure > 72)).sum()

    #check 11: Among numeric values only, count those that are 0 or below

    monthly_charges_not_positive = (charges <= 0).sum()
    #check 12: Restrict to rows where tenure is in 1 to 72 and charges are above 0, then count rows where total_billed_inr is different from tenure x charges
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    total= pd.to_numeric(df["total_billed_inr"], errors="coerce")
    valid=tenure.between(1, 72) & (charges > 0)
    billing_total_mismatch = (valid & (total != tenure * charges)).sum()


    #check 13: count how many values pd.to_datetime turns into NaT

    unparseable_signup_date= pd.to_datetime(df["signup_date"],errors="coerce").isna().sum()

    #check 14: NON-empty plan_id values that are not in plans.csv

    valid_ids=set(plans["plan_id"])
    plan_ids=df["plan_id"]
    not_empty=~helper_for_missing_values(plan_ids)
    not_in_plans=~plan_ids.isin(valid_ids)
    unknown_plan_id = int((not_empty & not_in_plans).sum())

    return [("rows",int(rows)),("exact_duplicate_rows",int(exact_duplicate_rows)),("key_duplicate_rows_after_exact",int(key_duplicate_rows_after_exact)),("missing_tenure_months",int(missing_tenure_months)),("missing_monthly_charges_inr",int(missing_monthly_charges_inr)),("missing_support_calls_30d",int(missing_support_calls_30d)),("missing_plan_id",int(missing_plan_id)),("contract_distinct_raw",int(contract_distinct_raw)),("city_distinct_raw",int(city_distinct_raw)),("tenure_out_of_range",int(tenure_out_of_range)),("monthly_charges_not_positive",int(monthly_charges_not_positive)),("billing_total_mismatch",int(billing_total_mismatch)),("unparseable_signup_date",int(unparseable_signup_date)),("unknown_plan_id",int(unknown_plan_id))]

# 10 steps for cleaning this raw data

# step 1: Trim spaces, turn placeholders into missing
def trim_and_mark_missing(df):
    df_copy=df.copy()
    df_copy[df_copy.columns]=df_copy[df_copy.columns].apply(lambda col: col.str.strip().str.replace(r"\s+", " ", regex=True))
    target_cols=[col for col in df_copy.columns if col!="cancellation_reason"]
    missing_tokens=["", "NA", "null", "None"]
    df_copy[target_cols]=df_copy[target_cols].replace(missing_tokens,np.nan)
    return df_copy

# step 2: Standardise name, phone, contract, city
def standardise_text(df):
    df_copy=df.copy()
    df_copy["name"]=df_copy["name"].str.title()

    df_copy["phone"]= df_copy["phone"].str.replace(r"\D","",regex=True).str[-10:]

    df_copy["contract"]=df_copy["contract"].str.lower().str.replace(" ","-",regex=False).str.replace("mnth-to-month","month-to-month",regex=False)

    df_copy["city"]=df_copy["city"].str.title()

    return df_copy

#Step 3: Drop exact duplicates, then stale key duplicates 

def drop_duplicate_subscribers(df):
    n_start  = len(df)  
    df_copy=df.copy()
    df_copy=df_copy.drop_duplicates()
    n_exact  = len(df_copy)     
    last_updated=df_copy.sort_values("last_updated",kind="stable")
    df_copy=last_updated.drop_duplicates(subset="subscriber_id",keep="last")
    n_stale  = len(df_copy) 

    exact_dropped = n_start - n_exact
    stale_dropped = n_exact - n_stale


    return df_copy, exact_dropped,stale_dropped

#Step 4: reject rows whose plan_id is missing or not in plans.csv.

def reject_bad_plans(df, plans):
    
    valid_ids = set(plans["plan_id"])
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(valid_ids)
    rejected = (
        [("subscriber", sid, "missing_plan_id") for sid in sorted(df.loc[missing, "subscriber_id"])]
        + [("subscriber", sid, "unknown_plan_id") for sid in sorted(df.loc[unknown, "subscriber_id"])]
    )
    kept = df.loc[~(missing | unknown)].copy()
    return kept, rejected

#Steps 5 and 6: convert numbers, blank out invalid ones, then impute and flag
def convert_and_impute(df):
   
    out = df.copy()
    tenure = pd.to_numeric(out["tenure_months"], errors="coerce")
    charges = pd.to_numeric(out["monthly_charges_inr"], errors="coerce")
    calls = pd.to_numeric(out["support_calls_30d"], errors="coerce")
    out["total_billed_inr"] = pd.to_numeric(out["total_billed_inr"], errors="coerce")

    # a value is "imputed" if it was missing in the raw file OR step 5 made it missing
    bad_tenure = tenure.isna() | (tenure < 1) | (tenure > 72)
    bad_charges = charges.isna() | (charges <= 0)
    bad_calls = calls.isna()
    tenure = tenure.mask(bad_tenure)
    charges = charges.mask(bad_charges)

    out["tenure_months_imputed"] = bad_tenure
    out["monthly_charges_inr_imputed"] = bad_charges
    out["support_calls_30d_imputed"] = bad_calls

    out["tenure_months"] = tenure.fillna(tenure.median())
    out["support_calls_30d"] = calls.fillna(calls.median())
    plan_median = charges.groupby(out["plan_id"]).transform("median")
    out["monthly_charges_inr"] = charges.fillna(plan_median)
    return out

def parse_signup_dates(df):
    """Step 7: YYYY-MM-DD, unparseable becomes empty string and is flagged."""
    out = df.copy()
    parsed = pd.to_datetime(out["signup_date"], errors="coerce")
    out["signup_date_invalid"] = parsed.isna()
    out["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return out


def flag_billing_mismatch(df):
    """Step 8: flag (never alter) totals that disagree, only where nothing was imputed."""
    out = df.copy()
    clean_rows = ~out["tenure_months_imputed"] & ~out["monthly_charges_inr_imputed"]
    differs = out["total_billed_inr"] != out["tenure_months"] * out["monthly_charges_inr"]
    out["billing_mismatch"] = clean_rows & differs
    return out


def finalise_subscribers(df):
    """Step 9: integer columns, sort by subscriber_id, exact column order."""
    out = df.copy()
    for col in ["tenure_months", "support_calls_30d"]:
        out[col] = out[col].astype(int)
    for col in ["retention_offer_declined", "churned"]:
        out[col] = pd.to_numeric(out[col]).astype(int)
    out = out.sort_values("subscriber_id").reset_index(drop=True)
    return out[CLEAN_SUB_COLUMNS]


def clean_tickets(clean_ids):
    """Step 10a: fetch tickets (Task 2), drop orphans, parse created_at."""
    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    tickets = pd.DataFrame(remove_duplicates(rows))
    keep = tickets["subscriber_id"].isin(clean_ids)
    rejected = [("ticket", tid, "orphan_subscriber") for tid in sorted(tickets.loc[~keep, "ticket_id"])]
    tickets = tickets.loc[keep].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"], errors="coerce")
    tickets = tickets.sort_values("ticket_id").reset_index(drop=True)
    return tickets[TICKET_COLUMNS], rejected



def clean_usage(clean_ids):
    """Step 10b: drop usage rows of subscribers that are not in the clean table."""
    usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    keep = usage["subscriber_id"].isin(clean_ids)
    dropped = usage.loc[~keep]
    rejected = [("monthly_usage", f"{s}|{m}", "orphan_subscriber")
                for s, m in zip(dropped["subscriber_id"], dropped["month"])]
    return usage.loc[keep].reset_index(drop=True), rejected



def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()



def run_clean(raw, plans):
    """One complete cleaning run. Writes the clean files and returns (log, clean_subscribers)."""
    df = trim_and_mark_missing(raw)
    df = standardise_text(df)
    df, exact_dropped, stale_dropped = drop_duplicate_subscribers(df)
    df, rejected_subs = reject_bad_plans(df, plans)
    df = convert_and_impute(df)
    df = parse_signup_dates(df)
    df = flag_billing_mismatch(df)
    subs = finalise_subscribers(df)

    os.makedirs("data/clean", exist_ok=True)
    subs.to_csv("data/clean/subscribers.csv", index=False)

    clean_ids = set(subs["subscriber_id"])
    tickets, rejected_tickets = clean_tickets(clean_ids)
    tickets.to_csv("data/clean/tickets.csv", index=False)
    usage, rejected_usage = clean_usage(clean_ids)
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    rejected = rejected_subs + rejected_tickets + rejected_usage
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False)

    log = {
        "exact_duplicates_dropped": int(exact_dropped),
        "stale_key_duplicates_dropped": int(stale_dropped),
        "rejected_subscribers": len(rejected_subs),
        "imputed_tenure_months": int(subs["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(subs["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(subs["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(subs["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(subs["signup_date_invalid"].sum()),
        "subscribers_out": len(subs),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256": file_sha256("data/clean/subscribers.csv"),
    }
    return log, subs



def imputation_experiment(subs):
    """MAE in rupees of three ways to fill a hidden monthly charge."""
    pool = subs.loc[~subs["monthly_charges_inr_imputed"], ["plan_id", "monthly_charges_inr"]]
    pool = pool.reset_index(drop=True)
    rng = random.Random(7)
    hidden_idx = rng.sample(range(len(pool)), 200)
    hidden = pool.loc[hidden_idx]
    rest = pool.drop(index=hidden_idx)

    actual = hidden["monthly_charges_inr"]
    mean_pred = rest["monthly_charges_inr"].mean()
    median_pred = rest["monthly_charges_inr"].median()
    plan_medians = rest.groupby("plan_id")["monthly_charges_inr"].median()
    plan_pred = hidden["plan_id"].map(plan_medians)

    rows = [
        ("global_mean", (actual - mean_pred).abs().mean()),
        ("global_median", (actual - median_pred).abs().mean()),
        ("plan_median", (actual - plan_pred).abs().mean()),
    ]
    return pd.DataFrame([(s, round(float(v), 2)) for s, v in rows], columns=["strategy", "mae_inr"])




def main():
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    os.makedirs("outputs", exist_ok=True)

    # A3: audit
    audit = pd.DataFrame(audit_subscribers(raw, plans), columns=["check", "value"])
    audit.to_csv("outputs/audit_report.csv", index=False)

    # A5: two separate full runs, the hashes must be equal
    log1, subs = run_clean(raw, plans)
    log2, subs = run_clean(raw, plans)
    log = {k: v for k, v in log1.items() if k != "sha256"}
    log["sha256_run1"] = log1["sha256"]
    log["sha256_run2"] = log2["sha256"]
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=4)

    # A4: validate the raw records and the cleaned file (read back as strings)
    clean_as_text = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    report = validate_table(raw, "raw") + validate_table(clean_as_text, "clean")
    pd.DataFrame(report, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)

    # A6: imputation experiment
    imputation_experiment(subs).to_csv("outputs/imputation_experiment.csv", index=False)

    print("Part A cleaning done.", log["subscribers_out"], "subscribers,",
          log["tickets_out"], "tickets,", log["usage_rows_out"], "usage rows")
    print("Hashes equal:", log["sha256_run1"] == log["sha256_run2"])

if __name__== "__main__":
    main()