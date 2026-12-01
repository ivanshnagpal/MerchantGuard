"""
MERCHANTGUARD - REPRODUCE ADDED REPORT NUMBERS

Rebuilds, from the saved row-level prediction files only, every figure in
report sections 8 (matched-capacity comparison, rule recommendation) and
9.3 (residual risk). No raw data and no model are needed.

Run from the project root:
    python src/reproduce_report_numbers.py

Inputs  (outputs/metrics/): validation_predictions_detailed.csv,
                            test_predictions_detailed.csv
Outputs (outputs/metrics/): matched_capacity_rule_model_comparison.csv
                            residual_risk_by_operating_point.csv
                            rule_score_breakdown.csv
                            rule_incremental_review_cost.csv
                            rule_lift_bootstrap.csv
The script then checks each reported figure and stops with an error if
any value differs from the one printed in the report.
"""

from pathlib import Path
import numpy as np
import pandas as pd

METRICS = Path("outputs/metrics")
FIXED_CUTOFF = 0.8137724537740129   # chosen on validation month 6 (report 10.2)
CAPACITY = 0.05
BOOTSTRAP_REPLICATES = 2000
SEED = 42

val = pd.read_csv(METRICS / "validation_predictions_detailed.csv")
test = pd.read_csv(METRICS / "test_predictions_detailed.csv")
for df in (val, test):
    df["rule_flag_ge_2"] = df["rule_flag_ge_2"].astype(bool)
    df["model_flag_fixed_validation_cutoff"] = df["model_flag_fixed_validation_cutoff"].astype(bool)
periods = {"Validation month 6": val, "Test month 7": test}


def top_k(df, k):
    """Highest-scored k applications (stable, so ties resolve reproducibly)."""
    order = np.argsort(df["fraud_probability"].to_numpy(), kind="stable")
    return df.iloc[order[-k:]]


def queue_stats(df, selected_n, caught, label, policy):
    n, total_fraud = len(df), int(df["fraud_bool"].sum())
    return {
        "Dataset": label, "Policy": policy, "Total applications": n,
        "Applications reviewed": selected_n,
        "Review percentage": selected_n / n * 100,
        "Fraud cases in dataset": total_fraud, "Fraud caught": caught,
        "Recall": caught / total_fraud, "Precision": caught / selected_n,
        "Legitimate applications reviewed": selected_n - caught,
        "Lift versus random": (caught / selected_n) / (total_fraud / n),
    }


# 1. Matched-capacity comparison: model reviews as many as the rule does ----
rows = []
for label, df in periods.items():
    flagged = df[df["rule_flag_ge_2"]]
    k = len(flagged)
    rows.append(queue_stats(df, k, int(flagged["fraud_bool"].sum()), label,
                            "Hand-written rule: rule_score >= 2"))
    m = top_k(df, k)
    rows.append(queue_stats(df, k, int(m["fraud_bool"].sum()), label,
                            f"Logistic Regression: top {k} by risk score (matched capacity)"))
matched = pd.DataFrame(rows)
matched.to_csv(METRICS / "matched_capacity_rule_model_comparison.csv", index=False)

# 2. Residual risk in the auto-approved pool --------------------------------
rows = []
def residual(label, df, approved_mask, policy):
    approved = df[approved_mask]
    reviewed = len(df) - len(approved)
    total_fraud = int(df["fraud_bool"].sum())
    missed = int(approved["fraud_bool"].sum())
    legit = len(df) - total_fraud
    rows.append({
        "Dataset": label, "Operating point": policy,
        "Applications reviewed": reviewed,
        "Review percentage": reviewed / len(df) * 100,
        "Auto-approved applications": len(approved),
        "Fraud in approved pool": missed,
        "Fraud rate in approved pool": missed / len(approved),
        "Fraud share missed": missed / total_fraud,
        "Base fraud rate (no scoring)": total_fraud / len(df),
        "Legitimate applications reviewed": reviewed - (total_fraud - missed),
        "Share of legitimate applications reviewed": (reviewed - (total_fraud - missed)) / legit,
    })
for label, df in periods.items():
    k = int(np.ceil(len(df) * CAPACITY))
    sel = top_k(df, k).index
    residual(label, df, ~df.index.isin(sel), "Top 5% ranked by score")
residual("Test month 7", test, ~test["model_flag_fixed_validation_cutoff"],
         f"Fixed validation cutoff ({FIXED_CUTOFF:.4f})")
residual_df = pd.DataFrame(rows)
residual_df.to_csv(METRICS / "residual_risk_by_operating_point.csv", index=False)

# 3. Fraud rate by rule score (monotonicity check) --------------------------
rows = []
for label, df in periods.items():
    g = df.groupby("rule_score")["fraud_bool"].agg(["count", "sum", "mean"]).reset_index()
    for _, r in g.iterrows():
        rows.append({"Dataset": label, "Rule score": int(r["rule_score"]),
                     "Applications": int(r["count"]), "Fraud cases": int(r["sum"]),
                     "Fraud rate": r["mean"]})
score_df = pd.DataFrame(rows)
score_df.to_csv(METRICS / "rule_score_breakdown.csv", index=False)

# 4. What the rule adds on top of the model's queue -------------------------
rows = []
for label, df in periods.items():
    k = int(np.ceil(len(df) * CAPACITY))
    cutoff = top_k(df, k)["fraud_probability"].min()
    in_model = df["fraud_probability"] >= cutoff
    rows.append(("Top 5% ranked queue", label, df, in_model))
rows_fixed = [("Fixed validation cutoff queue", "Test month 7", test,
               test["model_flag_fixed_validation_cutoff"])]
out = []
for queue, label, df, in_model in rows + rows_fixed:
    rule_only = df[df["rule_flag_ge_2"] & ~in_model]
    out.append({
        "Dataset": label, "Model queue": queue,
        "Rule-flagged and also in model queue": int((df["rule_flag_ge_2"] & in_model).sum()),
        "Rule-only applications (extra reviews)": len(rule_only),
        "Fraud among rule-only": int(rule_only["fraud_bool"].sum()),
        "Precision of rule-only": rule_only["fraud_bool"].mean(),
        "Base fraud rate": df["fraud_bool"].mean(),
    })
incremental = pd.DataFrame(out)
incremental.to_csv(METRICS / "rule_incremental_review_cost.csv", index=False)

# 5. Bootstrap of the rule's test-month lift --------------------------------
y = test["fraud_bool"].to_numpy()
r = test["rule_flag_ge_2"].to_numpy()
rng = np.random.default_rng(SEED)
lifts = []
for _ in range(BOOTSTRAP_REPLICATES):
    ix = rng.integers(0, len(test), len(test))
    yy, rr = y[ix], r[ix]
    lifts.append(yy[rr].mean() / yy.mean())
lo, hi = np.percentile(lifts, [2.5, 97.5])
boot = pd.DataFrame([{
    "Metric": "Rule (score >= 2) lift versus random, test month 7",
    "Point estimate": y[r].mean() / y.mean(),
    "Bootstrap 2.5%": lo, "Bootstrap 97.5%": hi,
    "Replicates": BOOTSTRAP_REPLICATES, "Seed": SEED}])
boot.to_csv(METRICS / "rule_lift_bootstrap.csv", index=False)

# 6. Check every figure quoted in the report --------------------------------
def close(a, b, tol=1e-9):
    return abs(a - b) <= tol

def get(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    assert len(df) == 1, kw
    return df.iloc[0]

checks = []
def check(name, actual, expected, tol=1e-9):
    ok = close(actual, expected, tol)
    checks.append(ok)
    print(f"[{'OK ' if ok else 'FAIL'}] {name}: {actual:.6g} (report: {expected:.6g})")

mm = lambda lab, pol: matched[(matched.Dataset == lab) & matched.Policy.str.startswith(pol)].iloc[0]
check("Test rule fraud caught", mm("Test month 7", "Hand")["Fraud caught"], 42)
check("Test model matched fraud caught", mm("Test month 7", "Logistic")["Fraud caught"], 283)
check("Val rule fraud caught", mm("Validation month 6", "Hand")["Fraud caught"], 57)
check("Val model matched fraud caught", mm("Validation month 6", "Logistic")["Fraud caught"], 427)
check("Test model matched precision", mm("Test month 7", "Logistic")["Precision"], 0.2402, 5e-5)
check("Model/rule catch ratio, test", 283 / 42, 6.7, 0.05)
check("Model/rule catch ratio, validation", 427 / 57, 7.5, 0.05)

top5t = get(residual_df, Dataset="Test month 7", **{"Operating point": "Top 5% ranked by score"})
check("Test top-5% fraud in approved pool", top5t["Fraud in approved pool"], 758)
check("Test top-5% approved pool size", top5t["Auto-approved applications"], 92000)
check("Test top-5% residual rate", top5t["Fraud rate in approved pool"], 0.0082, 5e-5)
check("Test top-5% share missed", top5t["Fraud share missed"], 0.5308, 5e-5)
check("Test legit reviewed share", top5t["Share of legitimate applications reviewed"], 0.0437, 5e-5)
fx = residual_df[residual_df["Operating point"].str.startswith("Fixed")].iloc[0]
check("Test fixed-cutoff fraud in approved pool", fx["Fraud in approved pool"], 833)
check("Test fixed-cutoff approved pool size", fx["Auto-approved applications"], 93074)
check("Test fixed-cutoff residual rate", fx["Fraud rate in approved pool"], 0.0089, 5e-5)
check("Test fixed-cutoff share missed", fx["Fraud share missed"], 0.5833, 5e-5)
top5v = get(residual_df, Dataset="Validation month 6", **{"Operating point": "Top 5% ranked by score"})
check("Val top-5% fraud in approved pool", top5v["Fraud in approved pool"], 795)
check("Val top-5% approved pool size", top5v["Auto-approved applications"], 102759)
check("Val top-5% residual rate", top5v["Fraud rate in approved pool"], 0.0077, 5e-5)
check("Val top-5% share missed", top5v["Fraud share missed"], 0.5483, 5e-5)

s3t = get(score_df, Dataset="Test month 7", **{"Rule score": 3})
s3v = get(score_df, Dataset="Validation month 6", **{"Rule score": 3})
check("Test rule score 3 applications", s3t["Applications"], 17)
check("Test rule score 3 fraud", s3t["Fraud cases"], 0)
check("Val rule score 3 applications", s3v["Applications"], 61)
check("Val rule score 3 fraud", s3v["Fraud cases"], 0)

i5 = get(incremental, **{"Model queue": "Top 5% ranked queue", "Dataset": "Test month 7"})
check("Rule-only extra reviews vs top-5% queue", i5["Rule-only applications (extra reviews)"], 1051)
check("Rule-only fraud vs top-5% queue", i5["Fraud among rule-only"], 18)
check("Rule-only precision vs top-5% queue", i5["Precision of rule-only"], 0.017, 5e-4)
ifx = get(incremental, **{"Model queue": "Fixed validation cutoff queue"})
check("Rule-only extra reviews vs fixed cutoff", ifx["Rule-only applications (extra reviews)"], 1064)
check("Rule-only fraud vs fixed cutoff", ifx["Fraud among rule-only"], 20)
check("Rule-only precision vs fixed cutoff", ifx["Precision of rule-only"], 0.019, 5e-4)

b = boot.iloc[0]
check("Rule lift point estimate (test)", b["Point estimate"], 2.4179, 5e-4)
check("Rule lift bootstrap lower bound (~1.7)", b["Bootstrap 2.5%"], 1.7, 0.1)
check("Rule lift bootstrap upper bound (~3.1)", b["Bootstrap 97.5%"], 3.1, 0.1)

print()
if all(checks):
    print(f"All {len(checks)} checks passed. Output CSVs written to {METRICS}/")
else:
    raise SystemExit(f"{checks.count(False)} of {len(checks)} checks FAILED - report and data disagree.")
