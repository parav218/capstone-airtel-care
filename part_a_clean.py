import pandas as pd
import numpy as np
import os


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

    #check 10: Among numeric values onlye, count only below 0 or above 72

    tenure_out_of_range = ((tenure < 0) | (tenure > 72)).sum()

    #check 11: Among numeric values onlye, count only below 0 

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

# step2: standardising text
def standardise_text(df):
    df_copy=df.copy()
    df_copy["name"]=df_copy["name"].str.title()

    df_copy["phone"]= df_copy["phone"].str.replace(r"\D","",regex=True).str[-10:]

    df_copy["contract"]=df_copy["contract"].str.lower().str.replace(" ","-").str.replace("mnth-to-month","month-to-month")

    df_copy["city"]=df_copy["city"].str.title()

    return df_copy



def main():
    
    df =pd.read_csv("data/raw_subscribers.csv",dtype=str, keep_default_na=False)

    plans= pd.read_csv("data/plans.csv",dtype=str, keep_default_na=False)

    results= audit_subscribers(df,plans)

    table=pd.DataFrame(results,columns=["check","value"])

    os.makedirs("outputs", exist_ok=True)

    table.to_csv("outputs/audit_report.csv",index=False)

    print(f"Audit report written to outputs/audit_report.csv ({len(table)} checks)")

if __name__== "__main__":
    main()
