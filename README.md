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