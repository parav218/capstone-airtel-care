import os
import sqlite3
import pandas as pd

DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def load_tables(conn):
    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", conn, if_exists="append", index=False)

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", conn, if_exists="append", index=False)

    subs = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
    # Keep only database columns (exclude *_imputed, billing_mismatch, signup_date_invalid)
    sub_cols = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
    ]
    subs = subs[sub_cols].copy()
    subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0}).astype(int)
    subs["signup_date"] = subs["signup_date"].replace("", None)
    subs["cancellation_reason"] = subs["cancellation_reason"].replace("", None)
    subs["country"] = "India"
    subs.to_sql("subscribers", conn, if_exists="append", index=False)

    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    tickets["resolution_hours"] = tickets["resolution_hours"].replace("", None)
    tickets.to_sql("tickets", conn, if_exists="append", index=False)

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", conn, if_exists="append", index=False)


def write_counts(conn):
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    rows = []
    for t in tables:
        n = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        rows.append((t, n))
    pd.DataFrame(rows, columns=["table", "rows"]).to_csv(
        "outputs/db_counts.csv", index=False
    )


def run_constraint_tests(conn):
    existing_phone = conn.execute(
        "SELECT phone FROM subscribers LIMIT 1"
    ).fetchone()[0]

    tests = [
        (
            "fk_unknown_plan",
            """INSERT INTO subscribers
               (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, support_calls_30d, autopay, signup_date,
                cancellation_reason, retention_offer_declined, churned)
               VALUES ('S9901', 'Test User', '9999900001', 'Delhi', 'P99',
                       'month-to-month', 12, 500, 0, 1, '2026-01-01', NULL, 0, 0)""",
        ),
        (
            "pk_duplicate",
            """INSERT INTO subscribers
               (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, support_calls_30d, autopay, signup_date,
                cancellation_reason, retention_offer_declined, churned)
               VALUES ('S0001', 'Dup User', '9999900002', 'Delhi', 'P01',
                       'month-to-month', 12, 500, 0, 1, '2026-01-01', NULL, 0, 0)""",
        ),
        (
            "unique_phone",
            f"""INSERT INTO subscribers
                (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                 monthly_charges_inr, support_calls_30d, autopay, signup_date,
                 cancellation_reason, retention_offer_declined, churned)
                VALUES ('S9903', 'Phone Dup', '{existing_phone}', 'Delhi', 'P01',
                        'month-to-month', 12, 500, 0, 1, '2026-01-01', NULL, 0, 0)""",
        ),
        (
            "not_null_name",
            """INSERT INTO subscribers
               (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, support_calls_30d, autopay, signup_date,
                cancellation_reason, retention_offer_declined, churned)
               VALUES ('S9904', NULL, '9999900004', 'Delhi', 'P01',
                       'month-to-month', 12, 500, 0, 1, '2026-01-01', NULL, 0, 0)""",
        ),
        (
            "fk_unknown_subscriber",
            """INSERT INTO tickets
               (ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text)
               VALUES ('T99999', 'S9999', '2026-08-01 10:00:00', 'billing',
                       'app', 'Low', 'Delhi', 'A01', 12.0, 'test ticket')""",
        ),
    ]

    results = []
    for name, sql in tests:
        try:
            conn.execute("SAVEPOINT sp_test;")
            conn.execute(sql)
            results.append((name, "false", "did not raise"))
        except sqlite3.IntegrityError as e:
            results.append((name, "true", str(e)))
        finally:
            conn.execute("ROLLBACK TO SAVEPOINT sp_test;")
            conn.execute("RELEASE SAVEPOINT sp_test;")

    # Sixth test: defaults
    try:
        conn.execute("SAVEPOINT sp_defaults;")
        conn.execute(
            """INSERT INTO subscribers
               (subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, autopay, signup_date,
                cancellation_reason, retention_offer_declined, churned)
               VALUES ('S9906', 'Default User', '9999900006', 'Delhi', 'P01',
                       'month-to-month', 12, 500, 1, '2026-01-01', NULL, 0, 0)"""
        )
        country, calls = conn.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9906'"
        ).fetchone()
        results.append(
            ("defaults", "false", f"country={country};support_calls_30d={calls}")
        )
    finally:
        conn.execute("ROLLBACK TO SAVEPOINT sp_defaults;")
        conn.execute("RELEASE SAVEPOINT sp_defaults;")

    pd.DataFrame(results, columns=["test", "raised", "message"]).to_csv(
        "outputs/constraint_tests.csv", index=False
    )


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = connect()
    try:
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            conn.executescript(f.read())
        # executescript resets nothing, but re-assert foreign_keys just to be safe
        conn.execute("PRAGMA foreign_keys = ON;")

        load_tables(conn)
        conn.commit()

        run_constraint_tests(conn)
        write_counts(conn)
        print("Built data/care.db and wrote db_counts.csv + constraint_tests.csv")
    finally:
        conn.close()


if __name__ == "__main__":
    main()