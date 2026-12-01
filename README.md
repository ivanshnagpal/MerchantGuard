
# MerchantGuard

## Machine Learning-Based Fraud Risk Scoring for Merchant Onboarding

MerchantGuard is a machine-learning prototype that ranks applications by predicted fraud risk so a limited manual-review team can prioritise higher-risk cases. The project evaluates the approach using a public application-fraud dataset as a proxy for merchant onboarding.


## Live Project Demo

[MerchantGuard – Live Streamlit App](https://merchantguard.streamlit.app/)

Explore the live application and experience its fraud-risk scoring functionality directly in your browser.


## Project objectives

- Explore a large, highly imbalanced application-fraud dataset.
- Define a binary fraud outcome and explain the trade-offs in using it.
- Examine missingness, temporal patterns, feature availability and potential data leakage.
- Compare Logistic Regression, Random Forest and XGBoost.
- Evaluate ranking quality using metrics suited to rare-event detection.
- Translate model performance into fraud caught and legitimate applications sent to review at constrained review capacity.
- Compare model-based ranking with a transparent hand-written rule.
- Present the project through a Streamlit application.

## Dataset

The project uses `Base.csv` from the **Bank Account Fraud (BAF) Dataset Suite – NeurIPS 2022**, published by Feedzai.

- Dataset source: [Bank Account Fraud Dataset Suite – Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)
- File used: `Base.csv`
- Records: **1,000,000**
- Original columns: **32**
- Target: `fraud_bool`
- Fraudulent applications: **11,029 (1.1029%)**
- Legitimate applications: **988,971 (98.8971%)**

The dataset was selected because it provides a public, highly imbalanced fraud-classification problem. It is a proxy for the exercise rather than a direct representation of merchant onboarding or payment-gateway losses. The dataset has one principal fraud outcome; a real merchant-risk project should define a downstream outcome such as confirmed merchant fraud or unrecovered chargebacks over an agreed observation window.

The raw dataset is not included in this repository. Download it from the source above, follow its licence terms, and place it locally at:

```text
data/raw/Base.csv
```

Do not commit the raw dataset to GitHub.

## Data exploration and evaluation design

A chronological split was used so validation and test results represent later applications rather than a random mixture of past and future records.

| Partition | Period | Applications | Fraud cases | Fraud rate |
|---|---|---:|---:|---:|
| Training | Months 0–5 | 794,989 | 8,151 | 1.0253% |
| Validation | Month 6 | 108,168 | 1,450 | 1.3405% |
| Test | Month 7 | 96,843 | 1,428 | 1.4746% |

Fraud prevalence increases across the chronological partitions. This matters when interpreting precision, recall and temporal stability.

### Missing-value analysis

The standard null-value check found no ordinary NaN values. However, the dataset uses feature-specific sentinel values to represent unavailable information, so ordinary NaN counts alone do not describe missingness.

Approximate missingness rates for selected features were:

| Feature | Approximate missingness |
|---|---:|
| `prev_address_months_count` | 71.29% |
| `bank_months_count` | 25.36% |
| `current_address_months_count` | 0.43% |
| `session_length_in_minutes` | 0.20% |
| `device_distinct_emails_8w` | 0.04% |
| `intended_balcon_amount` | 74.25% |

For `intended_balcon_amount`, negative values were treated as missing according to the dataset convention used in the analysis. The value `-1` was not automatically treated as missing in every column; for example, `credit_risk_score` requires separate interpretation.

The fraud rate was 1.42% when `prev_address_months_count` was missing, compared with 0.31% when present. For `bank_months_count`, the corresponding rates were 1.63% and 0.92%. These are descriptive associations only. They do not establish whether missingness is MCAR, MAR or MNAR, or explain its cause.

### Leakage controls

Six timing-sensitive features were excluded from the primary model because their availability at the onboarding decision point was uncertain:

- `days_since_request`
- `intended_balcon_amount`
- `credit_risk_score`
- `proposed_credit_limit`
- `session_length_in_minutes`
- `keep_alive_session`

A separate sensitivity analysis including these features improved performance, but the conservative feature set was retained for the main result. Their availability at the actual decision time must be confirmed before operational use.

## Models and evaluation metrics

The project compared:

- Logistic Regression
- Random Forest
- XGBoost

Logistic Regression was selected as the primary model. XGBoost achieved the highest validation PR-AUC and ROC-AUC, while Logistic Regression caught one additional fraud case at the validation 5% review capacity. Their review-queue performance was very similar, so Logistic Regression was preferred for its greater interpretability. The one-case difference should not be interpreted as a meaningful performance advantage.

The evaluation uses:

- **PR-AUC:** informative for the precision–recall trade-off when fraud is rare.
- **ROC-AUC:** a broader measure of ranking discrimination.
- **Precision and recall at review capacity:** show the quality and coverage of the operational review queue.
- **Fraud caught and legitimate applications reviewed:** translate model performance into business workload.
- **Lift over random selection:** shows how much better the ranking concentrates fraud than random review.

Accuracy is not emphasised because a model could achieve high accuracy by predicting nearly every application as legitimate.

### Validation model comparison

The following results are from validation month 6 and were used for model comparison and selection.

| Model | PR-AUC | ROC-AUC | Fraud caught at 5% capacity | Precision at 5% | Recall at 5% |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.1317 | 0.8738 | 655 | 12.11% | 45.17% |
| XGBoost | 0.1473 | 0.8793 | 654 | 12.09% | 45.10% |
| Random Forest | 0.1252 | 0.8698 | 635 | 11.74% | 43.79% |

### Final held-out test results

The final Logistic Regression model was evaluated on the held-out test month (month 7).

| Metric | Test result |
|---|---:|
| Test PR-AUC | 0.161063 |
| Test ROC-AUC | 0.875969 |
| Applications reviewed at 5% capacity | 4,843 |
| Fraudulent applications caught | 670 |
| Legitimate applications sent to review | 4,173 |
| Recall at 5% capacity | 46.92% |
| Precision at 5% capacity | 13.83% |
| Lift over random selection | 9.38× |

The 5% result is a **capacity-based ranking cutoff**, not a fixed probability threshold. Applications were ranked by predicted risk and the highest-risk 5% were selected for review.

At this operating point, 670 of the 1,428 test fraud cases were caught. The remaining 758 fraud cases (53.08%) were outside the review queue. Also, 4,173 legitimate applications entered manual review. The unreviewed 95% should therefore not be interpreted as risk-free.

### Review-capacity trade-off

| Review capacity | Applications reviewed | Fraud caught | Recall | Precision | Legitimate applications reviewed | Lift over random |
|---|---:|---:|---:|---:|---:|---:|
| 1% | 969 | 253 | 17.72% | 26.11% | 716 | 17.71× |
| 2% | 1,937 | 384 | 26.89% | 19.82% | 1,553 | 13.44× |
| 5% | 4,843 | 670 | 46.92% | 13.83% | 4,173 | 9.38× |
| 10% | 9,685 | 908 | 63.59% | 9.38% | 8,777 | 6.36× |

Increasing review capacity catches more fraud but also sends more legitimate applications to review. At 5% capacity, most reviewed applications are legitimate, so review workload must be considered alongside fraud recall.

### Separate fixed-cutoff analysis

A separate operating-policy analysis selected a score cutoff of `0.813772` on validation month 6 and applied that unchanged cutoff to test month 7. It sent 3,769 test applications (3.89%) to review, catching 595 fraud cases (41.67% recall) with 15.79% precision.

This is distinct from the capacity-based result above, which selects exactly the highest-risk 5% of the test month. The two results answer different operational questions and should not be conflated.

### Hand-written rule baseline

A simple rule score assigned one point for each condition:

- `name_email_similarity < 0.2279`
- `velocity_6h > 8113.5341`
- `foreign_request == 1`

Applications with a rule score of at least 2 were flagged. On the test set, the rule reviewed 1,178 applications (1.22%), caught 42 fraud cases, and achieved 3.57% precision, 2.94% recall and 2.42× lift over random selection.

The rule also identified 20 fraud cases missed by a separate model using the fixed validation cutoff, suggesting potentially complementary signals. However, the rule's 1.22% review rate differs from the model's 5% capacity result, so these are not like-for-like operating points. A fair operational comparison should evaluate both at the same review budget and examine queue overlap.

### Leakage sensitivity and uncertainty

Including the six timing-sensitive fields in a separate sensitivity model increased test PR-AUC from 0.1611 to 0.1837 and recall at 5% capacity from 46.92% to 49.86%. This improvement does not prove those fields are legitimate decision-time predictors. The conservative model excluding them remains the primary result until feature availability is confirmed.

The 5% test metrics were also evaluated with 1,000 bootstrap replicates. The 95% intervals were:

- Recall: **44.39%–49.31%**
- Precision: **12.80%–14.81%**

These intervals quantify sampling uncertainty under the bootstrap procedure; they do not replace evaluation across additional future periods.

## Repository structure

```text
MerchantGuard/
├── app.py
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                 # Download Base.csv locally; do not commit
│   ├── processed/
│   └── sample/
├── models/
│   └── merchantguard_logistic_regression.pkl
├── notebooks/
│   ├── 01_data_verification.ipynb
│   ├── 02_data_quality_and_temporal_analysis.ipynb
│   └── 03_feature_engineering.ipynb
├── outputs/
│   ├── charts/
│   └── metrics/
├── reports/
│   └── final_project_report.md
└── sql/
```

File names may differ if earlier notebook versions are retained. Keep one clearly identified final notebook in the submitted repository.

## Environment setup

The following instructions use Windows PowerShell. Open the terminal in the project root.

### 1. Create and activate a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe --version
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Prepare the dataset

Download `Base.csv` from the Kaggle dataset page and place it at `data/raw/Base.csv`. Do not commit the raw dataset.

### 4. Run the notebooks

Open the `notebooks` folder in VS Code, select the `.venv` Python kernel, and run the notebooks in order:

1. `01_data_verification.ipynb`
2. `02_data_quality_and_temporal_analysis.ipynb`
3. `03_feature_engineering.ipynb`

Run the final feature-engineering notebook from top to bottom because later analysis cells depend on variables created earlier.

## Run the Streamlit application

From the project root:

```powershell
streamlit run app.py
```

The About MerchantGuard page reads its content from:

```text
reports/final_project_report.md
```

Keep that report file in the `reports` directory. The application also expects the saved model and preprocessing pipeline at the path configured in `app.py`.

## SQL and PostgreSQL

The `sql/` directory contains SQL scripts for validating the imported dataset and exploring fraud patterns. The local development setup used PostgreSQL, with the raw dataset imported into a table named `raw_applications`.

Keep database connection details and passwords local. Do not commit credentials, password-bearing connection strings or `.env` files.

## Key reports and outputs

- `reports/final_project_report.md` — detailed methodology, findings, results and limitations.
- `outputs/metrics/` — generated evaluation tables and prediction-level outputs.
- `outputs/charts/` — generated model evaluation charts.

Check generated metrics and charts against the final notebook run before citing them in the report.

## Limitations and next steps

1. **Proxy dataset:** The data represents synthetic bank-account application fraud, not actual merchant onboarding, payment-gateway fraud or unrecovered chargebacks. Performance may not transfer directly to a merchant-risk setting.
2. **Target definition:** `fraud_bool` is a binary application-level outcome. It does not measure loss severity, merchant-level fraud loss or chargebacks. A real deployment should define a downstream outcome and observation window.
3. **Temporal validation:** The held-out test covers one future month. Additional future periods are needed to assess stability.
4. **Feature availability:** The availability of every retained feature at the actual onboarding decision point must be confirmed. Timing-sensitive features should not be used until this is established.
5. **Missingness:** Sentinel values require feature-specific treatment. The observed associations do not establish the missingness mechanism; preprocessing should be checked against the final feature-engineering workflow.
6. **Probability calibration:** The Logistic Regression model uses class weighting. Its predicted scores should not automatically be interpreted as calibrated real-world fraud probabilities. Calibration should be assessed if probabilities are used for decisions.
7. **Operational validation:** The 5% review capacity is an exercise assumption. The model has not been validated in a live workflow. Reviewer outcomes, feedback loops and the cost of missed fraud should be assessed.

Before operational use, validate the approach on genuine merchant onboarding and chargeback data, confirm decision-time feature availability, test across multiple periods, assess calibration, and monitor model and review outcomes over time.

## Dataset attribution

Bank Account Fraud (BAF) Dataset Suite – NeurIPS 2022, published by Feedzai and available through the [Kaggle dataset page](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022). Retain the original attribution and comply with the dataset's licence terms when sharing project materials.

## Reproducing the added report numbers

The matched-capacity rule comparison, the residual-risk table (report Section 9.3) and the rule recommendation figures are rebuilt from the saved prediction files, with no raw data needed:

```powershell
python src/reproduce_report_numbers.py
```

The script writes `matched_capacity_rule_model_comparison.csv`, `residual_risk_by_operating_point.csv`, `rule_score_breakdown.csv`, `rule_incremental_review_cost.csv` and `rule_lift_bootstrap.csv` to `outputs/metrics/`, then checks 33 quoted figures and stops with an error if any disagree with the report.
