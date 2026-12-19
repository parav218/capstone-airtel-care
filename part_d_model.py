import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

os.makedirs("outputs", exist_ok=True)

SEED = 42
NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CAT_CANDIDATES = ["line", "contract"]
CLEAN_CANDIDATES = NUMERIC_CANDIDATES + CAT_CANDIDATES

# Read in exact file order (do not sort or shuffle)
df = pd.read_csv("outputs/subscriber_features.csv")
y = df["churned"].astype(int).to_numpy()

# Fill empty counts before anything else
df_work = df.copy()
df_work["tickets_90d"] = df_work["tickets_90d"].fillna(0)
df_work["high_priority_tickets"] = df_work["high_priority_tickets"].fillna(0)

X = pd.get_dummies(df_work[CLEAN_CANDIDATES], columns=CAT_CANDIDATES, drop_first=True).astype(float)

# 1. Split and baseline
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

lazy_pred = np.zeros_like(y_test)
split_info = {
    "train_rows": int(len(y_train)),
    "test_rows": int(len(y_test)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
    "lazy_recall": int(recall_score(y_test, lazy_pred, zero_division=0)),
}

# 2. Leakage scan (11 rows)
leak_cols = NUMERIC_CANDIDATES + ["retention_offer_declined", "cancellation_reason"]
leak_rows = []
for col in leak_cols:
    if col == "cancellation_reason":
        s = df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float)
    else:
        s = df[col].astype(float)
        if s.isna().any():
            s = s.fillna(s.median())
    auc = roc_auc_score(y, s)
    score = float(max(auc, 1.0 - auc))
    leak_rows.append((col, round(score, 4), bool(score >= 0.90)))

pd.DataFrame(leak_rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
    "outputs/leakage_scan.csv", index=False
)

# Leakage model comparison
train_idx = X_train.index
test_idx = X_test.index

def fit_lr_eval(X_tr, X_te):
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    pipe.fit(X_tr, y_train)
    probs = pipe.predict_proba(X_te)[:, 1]
    auc = float(roc_auc_score(y_test, probs))
    coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
    top_idx = int(np.argmax(coefs))
    others = np.delete(coefs, top_idx)
    med_other = float(np.median(others)) if len(others) else 0.0
    return auc, float(coefs[top_idx]), med_other

clean_auc, clean_top, clean_med = fit_lr_eval(X_train, X_test)

leak_extra = pd.DataFrame(index=df.index)
leak_extra["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
leak_extra["cancellation_reason_present"] = (
    df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float)
)
X_leak = pd.concat([X, leak_extra], axis=1)
leak_auc, leak_top, leak_med = fit_lr_eval(X_leak.loc[train_idx], X_leak.loc[test_idx])

pd.DataFrame(
    [
        ("clean", round(clean_auc, 4), round(clean_top, 4), round(clean_med, 4)),
        ("with_leaks", round(leak_auc, 4), round(leak_top, 4), round(leak_med, 4)),
    ],
    columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"],
).to_csv("outputs/leakage_model_comparison.csv", index=False)

# 3. Compare 16 models with 5-fold StratifiedKFold
models = {
    "lr": LogisticRegression(max_iter=1000, random_state=SEED),
    "knn_k3": KNeighborsClassifier(n_neighbors=3, p=2),
    "knn_k5": KNeighborsClassifier(n_neighbors=5, p=2),
    "knn_k7": KNeighborsClassifier(n_neighbors=7, p=2),
    "knn_k9": KNeighborsClassifier(n_neighbors=9, p=2),
    "knn_k11": KNeighborsClassifier(n_neighbors=11, p=2),
    "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
    "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
    "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
    "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
    "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
    "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
    "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
    "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
    "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED),
    "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
comp_rows = []
for name, est in models.items():
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
    t0 = time.perf_counter()
    res = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring=["f1", "roc_auc", "accuracy"],
        return_train_score=True,
    )
    elapsed = (time.perf_counter() - t0) / 5.0
    auc_mean = float(np.mean(res["test_roc_auc"]))
    auc_std = float(np.std(res["test_roc_auc"], ddof=1))
    comp_rows.append((
        name,
        round(float(np.mean(res["test_f1"])), 4),
        round(float(np.std(res["test_f1"], ddof=1)), 4),
        round(auc_mean, 4),
        round(auc_std, 4),
        round(auc_mean - 2 * auc_std, 4),
        round(auc_mean + 2 * auc_std, 4),
        round(float(np.mean(res["test_accuracy"])), 4),
        round(float(np.mean(res["train_accuracy"])), 4),
        round(elapsed, 5),
    ))

pd.DataFrame(
    comp_rows,
    columns=[
        "model",
        "cv_f1_mean",
        "cv_f1_std",
        "cv_auc_mean",
        "cv_auc_std",
        "cv_auc_low",
        "cv_auc_high",
        "cv_accuracy_mean",
        "train_accuracy_mean",
        "fit_seconds_mean",
    ],
).to_csv("outputs/model_comparison.csv", index=False)

# 4. Imbalance comparison (at 0.5)
prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
X_tr_s = prep.fit_transform(X_train)
X_te_s = prep.transform(X_test)

imb_rows = []

# (a) none
lr_none = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_tr_s, y_train)
p_none = lr_none.predict_proba(X_te_s)[:, 1]
yhat_none = (p_none >= 0.5).astype(int)
imb_rows.append((
    "none",
    round(float(accuracy_score(y_test, yhat_none)), 4),
    round(float(precision_score(y_test, yhat_none, zero_division=0)), 4),
    round(float(recall_score(y_test, yhat_none, zero_division=0)), 4),
    round(float(f1_score(y_test, yhat_none, zero_division=0)), 4),
    round(float(roc_auc_score(y_test, p_none)), 4),
))

# (b) class_weight="balanced"
lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED).fit(X_tr_s, y_train)
p_bal = lr_bal.predict_proba(X_te_s)[:, 1]
yhat_bal = (p_bal >= 0.5).astype(int)
imb_rows.append((
    "class_weight_balanced",
    round(float(accuracy_score(y_test, yhat_bal)), 4),
    round(float(precision_score(y_test, yhat_bal, zero_division=0)), 4),
    round(float(recall_score(y_test, yhat_bal, zero_division=0)), 4),
    round(float(f1_score(y_test, yhat_bal, zero_division=0)), 4),
    round(float(roc_auc_score(y_test, p_bal)), 4),
))

# (c) SMOTE on scaled training rows only
if HAS_SMOTE:
    X_sm, y_sm = SMOTE(random_state=SEED).fit_resample(X_tr_s, y_train)
    split_info["smote_train_rows"] = int(len(y_sm))
    split_info["smote_train_churners"] = int(y_sm.sum())
    lr_sm = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_sm, y_sm)
    p_sm = lr_sm.predict_proba(X_te_s)[:, 1]
    yhat_sm = (p_sm >= 0.5).astype(int)
    imb_rows.append((
        "smote",
        round(float(accuracy_score(y_test, yhat_sm)), 4),
        round(float(precision_score(y_test, yhat_sm, zero_division=0)), 4),
        round(float(recall_score(y_test, yhat_sm, zero_division=0)), 4),
        round(float(f1_score(y_test, yhat_sm, zero_division=0)), 4),
        round(float(roc_auc_score(y_test, p_sm)), 4),
    ))

with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
    json.dump(split_info, f, indent=2)

pd.DataFrame(
    imb_rows,
    columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"],
).to_csv("outputs/imbalance_comparison.csv", index=False)

# 5. Threshold sweep (0.10 to 0.70)
thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
th_rows = []
for th in thresholds:
    pred = (p_none >= th).astype(int)
    tp = int(((pred == 1) & (y_test == 1)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    net_val = tp * 0.35 * 4800 - (tp + fp) * 500
    th_rows.append((th, tp, fp, fn, round(prec, 4), round(rec, 4), round(f1, 4), round(net_val, 2)))

th_df = pd.DataFrame(
    th_rows,
    columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"],
)
th_df.to_csv("outputs/threshold_table.csv", index=False)

best_val_row = th_df.loc[th_df["net_value_inr"].idxmax()]
max_f1 = th_df["f1"].max()
best_f1_row = th_df[th_df["f1"] == max_f1].sort_values("threshold").iloc[0]

chosen = {
    "threshold": float(best_val_row["threshold"]),
    "net_value_inr": float(best_val_row["net_value_inr"]),
    "f1_optimal_threshold": float(best_f1_row["threshold"]),
    "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
}
with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
    json.dump(chosen, f, indent=2)

# 6. Coefficients & out-of-fold scores
coef_df = pd.DataFrame(
    {
        "feature": list(X.columns),
        "coefficient": np.round(lr_none.coef_[0], 4),
    }
)
coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

lr_pipe = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=SEED),
)
oof_probs = cross_val_predict(lr_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
T = float(best_val_row["threshold"])

def risk_band(p):
    if p >= T:
        return "High"
    if p >= T / 2.0:
        return "Medium"
    return "Low"

scores_df = pd.DataFrame(
    {
        "subscriber_id": df["subscriber_id"],
        "churn_probability": np.round(oof_probs, 4),
        "risk_band": [risk_band(p) for p in oof_probs],
    }
)
scores_df.to_csv("outputs/churn_scores.csv", index=False)

summary = {
    "oof_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
    "threshold": T,
    "rows_per_band": {
        b: int((scores_df["risk_band"] == b).sum()) for b in ["High", "Medium", "Low"]
    },
    "churn_rate_per_band": {
        b: round(float(y[scores_df["risk_band"] == b].mean()), 4)
        for b in ["High", "Medium", "Low"]
    },
}
with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("Part D complete. OOF AUC:", summary["oof_roc_auc"], "Threshold:", T)