import json
import os
import numpy as np
import pandas as pd
from scipy import stats

os.makedirs("outputs", exist_ok=True)

tickets = pd.read_csv("data/clean/tickets.csv")
agents = pd.read_csv("data/agents.csv")

closed = tickets[tickets["resolution_hours"].notna()].copy()
closed["resolution_hours"] = closed["resolution_hours"].astype(float)
vals = closed["resolution_hours"].to_numpy()
n_all = len(vals)

# 1. Descriptives
q1 = float(np.percentile(vals, 25))
q3 = float(np.percentile(vals, 75))
iqr = q3 - q1
mean_all = float(np.mean(vals))
std_s = float(np.std(vals, ddof=1))
std_p = float(np.std(vals, ddof=0))
skew_pop = float(closed["resolution_hours"].skew())

descriptives = [
    ("n", n_all),
    ("mean", round(mean_all, 2)),
    ("median", round(float(np.median(vals)), 2)),
    ("std_sample", round(std_s, 2)),
    ("std_population", round(std_p, 2)),
    ("skew", round(skew_pop, 2)),
    ("q1", round(q1, 2)),
    ("q3", round(q3, 2)),
]
pd.DataFrame(descriptives, columns=["metric", "value"]).to_csv(
    "outputs/descriptives.csv", index=False
)

# Outliers
outliers = [
    ("IQR", 1.0, int(np.sum(vals > q3 + 1.0 * iqr))),
    ("IQR", 1.5, int(np.sum(vals > q3 + 1.5 * iqr))),
    ("IQR", 3.0, int(np.sum(vals > q3 + 3.0 * iqr))),
    ("z-score", 3, int(np.sum(np.abs((vals - mean_all) / std_p) > 3))),
]
pd.DataFrame(outliers, columns=["method", "parameter", "count"]).to_csv(
    "outputs/outliers.csv", index=False
)

# 2. Sampling & CLT
pop_city_shares = closed["city"].value_counts(normalize=True)


def city_tvd(sample_df):
    s_shares = sample_df["city"].value_counts(normalize=True).reindex(
        pop_city_shares.index, fill_value=0.0
    )
    return float(0.5 * np.abs(s_shares - pop_city_shares).sum())


srs = closed.sample(400, random_state=7)
strat = closed.groupby("city", group_keys=False).sample(
    frac=400 / len(closed), random_state=7
)
conv = closed.sort_values(["city", "ticket_id"]).head(400)

sampling_rows = []
for name, sdf in [("srs", srs), ("stratified", strat), ("convenience", conv)]:
    sampling_rows.append(
        (
            name,
            len(sdf),
            round(float(abs(sdf["resolution_hours"].mean() - mean_all)), 4),
            round(city_tvd(sdf), 4),
        )
    )
pd.DataFrame(
    sampling_rows, columns=["method", "n", "mean_error", "city_tvd"]
).to_csv("outputs/sampling.csv", index=False)

rng = np.random.default_rng(42)
means_50 = np.array(
    [rng.choice(vals, size=50, replace=True).mean() for _ in range(500)]
)
emp_sd = float(np.std(means_50, ddof=1))
theo_se = float(std_p / np.sqrt(50))
clt = {
    "empirical_sd_of_means": round(emp_sd, 4),
    "theoretical_se": round(theo_se, 4),
    "ratio": round(emp_sd / theo_se, 4),
    "skew_of_means": round(float(pd.Series(means_50).skew()), 4),
    "skew_of_population": round(skew_pop, 4),
}
with open("outputs/clt.json", "w", encoding="utf-8") as f:
    json.dump(clt, f, indent=2)

# 3. Hypothesis tests (alpha = 0.05)
ALPHA = 0.05
ht_rows = []

# T1: one-sample H0: mu = 24
t1_stat = (mean_all - 24.0) / (std_s / np.sqrt(n_all))
t1_df = n_all - 1
t1_p = float(2 * stats.t.sf(abs(t1_stat), df=t1_df))
ht_rows.append((
    "T1",
    "One-sample t-test: mean resolution hours = 24",
    round(float(t1_stat), 4),
    t1_df,
    t1_p,
    "reject_H0" if t1_p < ALPHA else "fail_to_reject_H0",
))

# T2: two-sample weekday vs weekend (Welch SE, df = n1 + n2 - 2)
dt = pd.to_datetime(closed["created_at"])
wkday = closed.loc[dt.dt.dayofweek < 5, "resolution_hours"].to_numpy()
wkend = closed.loc[dt.dt.dayofweek >= 5, "resolution_hours"].to_numpy()
s1, s2 = np.std(wkday, ddof=1), np.std(wkend, ddof=1)
n1, n2 = len(wkday), len(wkend)
t2_stat = (np.mean(wkday) - np.mean(wkend)) / np.sqrt((s1**2) / n1 + (s2**2) / n2)
t2_df = n1 + n2 - 2
t2_p = float(2 * stats.t.sf(abs(t2_stat), df=t2_df))
ht_rows.append((
    "T2",
    "Two-sample t-test: weekday vs weekend resolution hours",
    round(float(t2_stat), 4),
    t2_df,
    t2_p,
    "reject_H0" if t2_p < ALPHA else "fail_to_reject_H0",
))

# T3: paired hours_before - hours_after (30 agents)
diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
t3_stat = np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(len(diff)))
t3_df = len(diff) - 1
t3_p = float(2 * stats.t.sf(abs(t3_stat), df=t3_df))
ht_rows.append((
    "T3",
    "Paired t-test: agent hours_before - hours_after = 0",
    round(float(t3_stat), 4),
    t3_df,
    t3_p,
    "reject_H0" if t3_p < ALPHA else "fail_to_reject_H0",
))

# T4: one-way ANOVA across 4 metro cities
metros = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
metro_df = closed[closed["city"].isin(metros)].copy()
groups = [
    metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy()
    for c in metros
]
f_stat, f_p = stats.f_oneway(*groups)
ht_rows.append((
    "T4",
    "One-way ANOVA: resolution hours across 4 metro cities",
    round(float(f_stat), 4),
    len(metros) - 1,
    float(f_p),
    "reject_H0" if f_p < ALPHA else "fail_to_reject_H0",
))

# T5: chi-square test of independence (4 metro cities vs channel)
ct = pd.crosstab(metro_df["city"], metro_df["channel"])
chi2, chi_p, chi_df, _ = stats.chi2_contingency(ct)
ht_rows.append((
    "T5",
    "Chi-square independence: city vs channel (4 metro cities)",
    round(float(chi2), 4),
    int(chi_df),
    float(chi_p),
    "reject_H0" if chi_p < ALPHA else "fail_to_reject_H0",
))

pd.DataFrame(
    ht_rows,
    columns=["test_id", "description", "statistic", "df", "p_value", "decision"],
).to_csv("outputs/hypothesis_tests.csv", index=False)

# 4. 95% CIs for 4 metro cities
ci_rows = []
for c in metros:
    g = metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy()
    nc = len(g)
    mc = float(np.mean(g))
    sc = float(np.std(g, ddof=1))
    tcrit = float(stats.t.ppf(0.975, df=nc - 1))
    half = tcrit * sc / np.sqrt(nc)
    ci_rows.append((c, nc, round(mc, 2), round(mc - half, 2), round(mc + half, 2)))

pd.DataFrame(
    ci_rows, columns=["city", "n", "mean", "ci_low", "ci_high"]
).to_csv("outputs/confidence_intervals.csv", index=False)

# Error rates simulation
err_rows = []
for true_mean, sz in [(24, 40), (28, 40), (24, 160), (28, 160)]:
    shifted = vals - mean_all + true_mean
    sim_rng = np.random.default_rng(11)
    tcrit = float(stats.t.ppf(0.975, df=sz - 1))
    rejects = 0
    for _ in range(2000):
        samp = sim_rng.choice(shifted, size=sz, replace=True)
        se = np.std(samp, ddof=1) / np.sqrt(sz)
        t_val = abs((np.mean(samp) - 24.0) / se)
        if t_val > tcrit:
            rejects += 1
    err_rows.append((true_mean, sz, round(rejects / 2000.0, 4)))

pd.DataFrame(
    err_rows, columns=["true_mean", "sample_size", "rejection_rate"]
).to_csv("outputs/error_rates.csv", index=False)

print("Part C stats complete.")