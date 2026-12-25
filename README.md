# capstone-airtel-care
Capstone Project :- Airtel care 

## How to run (windows, PowerShell)
powershell
# 1. Create and activate the virtual environment
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Part A — Generate data, ingest, clean & validate
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
# (Note: do not run schema_check.py after part_a_clean.py, because part_a_clean.py already calls it and running it alone overwrites validation_report.csv with raw-only rows.)

# 3. Part B — Build database, run SQL queries & reconcile
python build_db.py
python run_queries.py
python part_b_reconcile.py

# 4. Part C — Statistical tests, power analysis, outliers & charts
python part_c_stats.py
python charts.py

# 5. Part D — Churn model, leakage check & rupee threshold
python part_d_model.py

# 6. Part E — Extraction, RAG, guards, priority queue & app test
python part_e_extract.py
python rag.py
python guards.py
python part_e_queue.py
pytest -q tests/test_app.py > outputs/pytest_app.txt


## Part A: ingest, validate and clean

| File | What it holds |
| --- | --- |
| `outputs/ingest_report.json` | Tickets fetched, API calls, waits, and duplicates removed |
| `outputs/audit_report.csv` | 14 measured data quality issues in the raw subscribers |
| `outputs/validation_report.csv` | Schema violations for both `raw` (1,255 rows) and `clean` (0 rows) |
| `outputs/clean_log.json` | Cleaning counts across all steps plus two matching SHA-256 hashes |
| `outputs/rejected_rows.csv` | 98 rejected rows (12 subscriber, 14 ticket, 72 monthly usage) and reasons |
| `outputs/imputation_experiment.csv` | MAE comparison for `plan_median` vs `global_median` vs `global_mean` |
| `data/clean/*.csv` | Clean tables: `subscribers.csv` (2,388), `tickets.csv` (3,568), `monthly_usage.csv` (14,328) |

### A-1 
The three findings from outputs/audit_report.csv that would disort the churn model the most if left unfixed are :-
1) missing_tenure_months (90 rows) :- Leaving values missing or filling it with mean will distor the relationship b/w tenure and churn because it is one of the strongest churn signal. and it is filled by median because medain is more robust then mean for skewed distributions and impossible outliers.
2) exact_duplicate_rows (30 rows, plus key_duplicate_rows_after_exact = 20) :- Because keeping the duplicates , meaning counting the same subscriber more then once and it can also lead to train/test leakage. if one copy of the row lands in the train set and anoter copy land on the test set , it would give falsely high accuracy.
3) contract_distinct_raw (13 spellings for 3 real contracts):- standardisation is important , because without it the model treats messy variants of the same contract (like "Month-to-Month" and "mnth-to-month") as different categories which will split the model signal and and inflating model variance.

### A-2
I have used plan_median to fill the missing monthly_charges_inr because charges are set by the plan. 
In outputs/imputation_experiment.csv, the MAE is INR 50.25 for plan_median, INR 187.15 for global_median, and INR 194.38 for global_mean.Choosing a global method instead would cost roughly INR 136.90 to INR 144.13 more error per subscriber—almost four times the error. However, the rejected global_median would be better when a plan has very few subscribers (making its group median unstable) or when plan_id itself is missing so there is no group to use.


## Part B: database, SQL queries and reconciliation

| File | What it holds |
| --- | --- |
| `data/care.db` | SQLite database built from `schema.sql` and clean CSVs |
| `outputs/constraint_tests.csv` | Five failed constraint inserts proving schema rules hold |
| `outputs/engine_comparison.csv` | Timing comparison for SQLite, pandas, and DuckDB (`q07`, `q08`) |
| `outputs/sql_q05_set_operations.csv` | `UNION ALL` (1,501), `UNION` (1,261), `INTERSECT` (240), billing only (642) |
| `outputs/sql_q*.csv` | Query outputs for `queries.sql` |

### B-1
For the 2,388-row dataset (`outputs/engine_comparison.csv`), **SQLite** performed best – taking `0.022179s` and `0.071726s` to process queries `q07_top_per_city` and `q08_usage_trend` respectively. Both **DuckDB** (`0.681879s`) and **pandas** (`0.033461s`) were slower than SQLite on `q07`, and particularly on the more resource intensive `q08` (pandas took `1.100075s` compared to `0.161273s` for DuckDB). Nevertheless, for a nightly process operating on **100 million rows**, I would favour **DuckDB** – as it is both columnar and supports out-of-core processing (to disk) – unlike pandas which brings all data into memory. SQLite is also row-based and designed for handling smaller transactional workloads rather than large analytical scans.

Using `UNION ALL` (`outputs/sql_q05_set_operations.csv`) identified **1,501** rows and `UNION` recognised **1,261** – a difference of **240** customers (`n_intersect`) that raised both billing and router related service requests (`n_billing_only` = **642**). To avoid duplicate customers, use **`UNION`**. If you wish to identify all occurrences within a particular area (or to speed up queries) then use **`UNION ALL`** – where duplicates are not removed.

### B-2
* **`fk_unknown_plan` (Prevent invalid plan IDs):** Prevents typing or using non-existent plan identifiers for subscribers; without it, an `INNER JOIN` to `plans` would silently exclude paying subscribers from revenue and churn analyses.
* **`pk_duplicate` (Avoid duplicate subscribers):** Prevents two records being added for the same subscriber; without it, subscriber, revenue, and churn data would be duplicated.
* **`unique_phone` (Unique phone numbers):** Prevents two separate accounts from using the same phone number; without it, one-time passwords, text messages, and re-engagement calls may be sent to the incorrect person.
* **`not_null_name` (Non-null names):** Prevents storing subscribers without a name; without it, the care interface, invoices, and communications would fail or show a missing name.
* **`fk_unknown_subscriber` (Prevent orphan tickets):** Prevents creating support tickets that refer to non-existent subscriber identifiers; without it, those tickets could not be associated with a plan, revenue, or churn information.


## Part C: statistics, hypothesis tests and charts

The three charts are generated by `charts.py` (bar chart by city, resolution-time histogram, and feature correlation heatmap) rather than saved as static image files, and verified by `tests/test_charts.py`.

| File | What it holds |
| --- | --- |
| `outputs/descriptives.csv` | Summary stats for ticket resolution hours ($n = 3,492$, mean `26.07`, median `21.9`, skew `2.06`, IQR `14.9`–`32.9`) |
| `outputs/hypothesis_tests.csv` | Results for `T1`–`T5` (statistics, `df`, `p_value`, and `reject_H0` / `fail_to_reject_H0` decisions) |
| `outputs/error_rates.csv` | Type I error rates (`true_mean = 24`) and power (`true_mean = 28`) at $n = 40$ and $n = 160$ |
| `outputs/outliers.csv` | Slow-ticket outlier counts under `IQR × 1.0` (254), `IQR × 1.5` (160), `z-score 3.0` (64), and `IQR × 3.0` (34) |
| `outputs/clt.json` | Central Limit Theorem simulation output |
| `outputs/confidence_intervals.csv` | Confidence interval estimates |
| `outputs/sampling.csv` | Sampling output from `part_c_stats.py` |
| `outputs/pytest_charts.txt` | Test run confirming all 3 chart tests in `tests/test_charts.py` pass |

### C-1
* **`T1` — One-sample t-test (mean hours to resolve = 24):** $H_0$: Mean hours to resolve = 24. $H_1$: Mean hours to resolve ≠ 24. This test was selected to compare a single sample mean with a specified value (24 hours) – rather than comparing two or more samples or sets of numbers. We **reject $H_0$** ($t = 7.3042$, $df = 3491$, $p = 3.44 \times 10^{-13}$). Our tickets take longer than 24 hours to resolve and this is not due to chance.
* **`T2` — Two-sample t-test (weekdays and weekends):** $H_0$: Mean hours to resolve are the same for both weekdays and weekends. $H_1$: Means differ. Again, this test was selected to compare two separate sets of data (tickets opened on weekdays and tickets opened on weekends) – rather than comparing matched pairs. We **fail to reject $H_0$** ($t = -1.3413$, $df = 3490$, $p = 0.1799$). There is no strong evidence to suggest that hours to resolve differ between weekdays and weekends.
* **`T3` — Paired t-test (`hours_before – hours_after = 0`):** $H_0$: Mean difference is zero. $H_1$: Mean difference is not zero. As the same 30 agents were analysed both before and following the change, this test was used to eliminate any pre-existing variation between agents. We **reject $H_0$** ($t = 4.819$, $df = 29$, $p = 4.19 \times 10^{-5}$). Agents did indeed resolve tickets more quickly following the change – the benefit is not down to chance.
* **`T4` — One-way analysis of variance (4 metro cities):** $H_0$: All 4 metro cities have identical mean hours to resolve. $H_1$: At least one city differs. Rather than performing several separate two-sample t-tests to compare more than two sets of data, this test was used to simultaneously compare means for 4 different groups. We **reject $H_0$** ($F = 12.3812$, $df = 3$, $p = 4.96 \times 10^{-8}$). At least one of the 4 metro cities takes either significantly more or less time to resolve tickets than the rest.
* **`T5` — Chi-squared test of independence (city and support channel):** $H_0$: City and support channel are independent. $H_1$: City and support channel are related. As this test analyses a cross-tabulation of two categorical variables (rather than analysing a mean value), it was selected. We **reject $H_0$** ($\chi^2 = 42.3908$, $df = 6$, $p = 1.54 \times 10^{-7}$). Customers in different metro cities favour different support channels – therefore, support resources should be organised differently in each city.

### C-2
When the 'true' mean was **24 hours**, Type I error (false positives) were **`0.0685`** (**6.85%**) and **`0.0555`** (**5.55%**) for sample sizes of **40** and **160** respectively. For a 'true' mean of **28 hours**, power (i.e., $1 -$ Type II error) increased from **`0.26`** (**26.0%**) for **40** to **`0.8915`** (**89.15%**) for **160**. To go from 40 to 160 tickets per study requires an additional **120 tickets** to be analysed (**4 times** as much work) – and this is worthwhile to avoid failing to detect an actual 4-hour delay **74%** of the time.

### C-3
* **`chart_city_bar(tickets)`:** **Who:** Operations and care managers. **What:** Different cities have very different times taken to resolve tickets ($F = 12.3812$, $p = 4.96 \times 10^{-8}$) – managers should therefore analyse the city with the longest resolution times (and not assume cities behave identically). **Why:** A bar chart allows easy visual comparison of different groups.
* **`chart_resolution_hist(tickets)`:** **Who:** SLA and QA personnel. **What:** For $n = 3,492$ tickets, resolution times are highly positively skewed (**skew = `2.06`**) and hence the mean (**`26.07` hours**) lies well above the median (**`21.9` hours**) and inter-quartile range (**`14.9` to `32.9` hours**). There are also **160 tickets** which lie **above** `IQR × 1.5`. **Why:** A histogram reveals both the distribution and long 'tail' of a variable – information that would be obscured by simply reporting an overall mean.
* **`chart_corr_heatmap(features)`:** **Who:** Data analysts. **What:** Identifies which quantitative customer features are most associated with both customer churn and with each other (and allows you to identify the largest $r$-value within any given cell in order to reference specific associations). **Why:** A correlation heatmap provides a coloured summary of correlations between numerous variables – facilitating quick identification of key associations and highly correlated variables.

### C-4
**`IQR × 1.5`:** Using this method, **160 'slow' tickets** are flagged for further examination. More stringent methods, e.g., `IQR × 3.0` (**34 tickets**) and `z-score 3.0` (**64 tickets**), reduce the number of tickets requiring examination – but overlook **126** (or **96**) potentially problematic 'slow' tickets which may affect customers. Conversely, using a less strict method such as `IQR × 1.0` (**254 tickets**) identifies further problem tickets – however **94 additional** (mainly marginal) tickets also require manual examination.

