# SQLite rounds a half away from zero while pandas rounds to the nearest even digit
# (banker's rounding), so the two engines can differ by 0.01 on an exact half
# (e.g., S1861 in q08: -15.63 vs -15.62). We therefore compare decimals with
# abs(a - b) <= 0.01 + 1e-9.

import os
import sqlite3
import time
import numpy as np
import pandas as pd
import duckdb
import re 
import shutil

def parse_queries(path="queries.sql"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}

DB_PATH = "data/care.db"    
TOL = 0.01 + 1e-9


def frames_match(df_sql, df_other):
    if list(df_sql.columns) != list(df_other.columns):
        return False
    if len(df_sql) != len(df_other):
        return False
    for col in df_sql.columns:
        s1 = df_sql[col]
        s2 = df_other[col]
        if pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
            if not np.isclose(s1.to_numpy(dtype=float), s2.to_numpy(dtype=float), atol=TOL, rtol=0, equal_nan=True).all():
                return False
        else:
            if not (s1.fillna("").astype(str).to_numpy() == s2.fillna("").astype(str).to_numpy()).all():
                return False
    return True


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists("outputs/sql_q09_features.csv"):
        shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")

    plans = pd.read_sql_query("SELECT * FROM plans", conn)
    subs = pd.read_sql_query("SELECT * FROM subscribers", conn)
    tickets = pd.read_sql_query("SELECT * FROM tickets", conn)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", conn)
    queries = parse_queries("queries.sql")

    # Save unpaged q01 row count
    q01_unpaged = pd.read_sql_query(
        """SELECT subscriber_id FROM subscribers
           WHERE city IN ('Delhi', 'Pune')
             AND monthly_charges_inr BETWEEN 600 AND 900
             AND name LIKE 'A%'""",
        conn,
    )
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{len(q01_unpaged)}\n")

    reconcile_rows = []
    timing_rows = []

    # q02 pandas
    sql_q02 = pd.read_sql_query(queries["q02_plan_summary"], conn)
    m02 = plans.merge(subs, on="plan_id", how="inner")
    pd_q02 = (
        m02.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda s: 100.0 * s.sum() / len(s)),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    pd_q02["avg_charges_inr"] = pd_q02["avg_charges_inr"].round(2)
    pd_q02["churn_rate_pct"] = pd_q02["churn_rate_pct"].round(2)
    reconcile_rows.append(("q02_plan_summary", "pandas", len(sql_q02), len(pd_q02), frames_match(sql_q02, pd_q02)))

    # q03 pandas
    sql_q03 = pd.read_sql_query(queries["q03_plan_leftjoin"], conn)
    m03 = plans.merge(subs, on="plan_id", how="left")
    pd_q03 = (
        m03.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    reconcile_rows.append(("q03_plan_leftjoin", "pandas", len(sql_q03), len(pd_q03), frames_match(sql_q03, pd_q03)))

    # q05 pandas
    sql_q05 = pd.read_sql_query(queries["q05_set_operations"], conn)
    billing_set = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"].dropna())
    router_set = set(tickets.loc[tickets["category"] == "router", "subscriber_id"].dropna())
    pd_q05 = pd.DataFrame([{
        "n_union_all": len(billing_set) + len(router_set),
        "n_union": len(billing_set | router_set),
        "n_intersect": len(billing_set & router_set),
        "n_billing_only": len(billing_set - router_set),
    }])
    reconcile_rows.append(("q05_set_operations", "pandas", len(sql_q05), len(pd_q05), frames_match(sql_q05, pd_q05)))

    # q07 SQLite timing
    t0 = time.perf_counter()
    sql_q07 = pd.read_sql_query(queries["q07_top_per_city"], conn)
    timing_rows.append(("sqlite", "q07_top_per_city", round(time.perf_counter() - t0, 6)))

    # q07 pandas
    t0 = time.perf_counter()
    s7 = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    s7["row_num"] = s7.groupby("city").cumcount() + 1
    s7["rnk"] = s7.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    s7["dense_rnk"] = s7.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    s7["city_avg_charges_inr"] = s7.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    pd_q07 = (
        s7[s7["row_num"] <= 3][
            ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]
        ]
        .sort_values(["city", "row_num"])
        .reset_index(drop=True)
    )
    timing_rows.append(("pandas", "q07_top_per_city", round(time.perf_counter() - t0, 6)))
    reconcile_rows.append(("q07_top_per_city", "pandas", len(sql_q07), len(pd_q07), frames_match(sql_q07, pd_q07)))

    # q07 DuckDB
    t0 = time.perf_counter()
    ddb_q07 = duckdb.sql(
        """
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subs
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city ASC, row_num ASC
        """
    ).df()
    timing_rows.append(("duckdb", "q07_top_per_city", round(time.perf_counter() - t0, 6)))
    reconcile_rows.append(("q07_top_per_city", "duckdb", len(sql_q07), len(ddb_q07), frames_match(sql_q07, ddb_q07)))

    # q08 SQLite timing
    t0 = time.perf_counter()
    sql_q08 = pd.read_sql_query(queries["q08_usage_trend"], conn)
    timing_rows.append(("sqlite", "q08_usage_trend", round(time.perf_counter() - t0, 6)))

    # q08 pandas
    t0 = time.perf_counter()
    u8 = usage.sort_values(["subscriber_id", "month"]).copy()
    u8["usage_sep_gb"] = u8.groupby("subscriber_id")["data_gb"].shift(1)
    u8["usage_3m_avg_gb"] = (
        u8.groupby("subscriber_id")["data_gb"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
        .round(2)
    )
    max_month = u8["month"].max()
    pd_q08 = u8[u8["month"] == max_month].copy()
    pd_q08 = pd_q08.rename(columns={"data_gb": "usage_oct_gb"})
    pd_q08["usage_change_pct"] = (
        100.0 * (pd_q08["usage_oct_gb"] - pd_q08["usage_sep_gb"]) / pd_q08["usage_sep_gb"]
    ).round(2)
    pd_q08 = (
        pd_q08[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )
    timing_rows.append(("pandas", "q08_usage_trend", round(time.perf_counter() - t0, 6)))
    reconcile_rows.append(("q08_usage_trend", "pandas", len(sql_q08), len(pd_q08), frames_match(sql_q08, pd_q08)))

    # q08 DuckDB timing
    t0 = time.perf_counter()
    _ = duckdb.sql(
        """
        WITH usage_win AS (
            SELECT
                subscriber_id,
                month,
                data_gb AS usage_oct_gb,
                LAG(data_gb, 1) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS usage_3m_avg_raw
            FROM usage
        )
        SELECT
            subscriber_id,
            usage_oct_gb,
            usage_sep_gb,
            ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
            ROUND(usage_3m_avg_raw, 2) AS usage_3m_avg_gb
        FROM usage_win
        WHERE month = (SELECT MAX(month) FROM usage)
        ORDER BY subscriber_id ASC
        """
    ).df()
    timing_rows.append(("duckdb", "q08_usage_trend", round(time.perf_counter() - t0, 6)))

    pd.DataFrame(
        reconcile_rows,
        columns=["query", "engine", "rows_sql", "rows_other", "match"],
    ).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    pd.DataFrame(
        timing_rows,
        columns=["engine", "query", "seconds"],
    ).to_csv("outputs/engine_comparison.csv", index=False)

    print("Reconciliation done:")
    print(pd.DataFrame(reconcile_rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]))
    conn.close()


if __name__ == "__main__":
    main()