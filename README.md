# MerchantGuard

MerchantGuard is a machine-learning prototype for **fraud-risk scoring and manual-review prioritisation during application onboarding**. It ranks applications by predicted fraud risk so an operations team can focus limited investigation capacity on higher-risk cases.


## Project objectives

- Explore a large, imbalanced application-fraud dataset.
- Define a binary fraud target and examine its limitations.
- Build and compare Logistic Regression, Random Forest and XGBoost models.
- Evaluate ranking quality and review-queue performance under limited review capacity.
- Compare model-based prioritisation with a transparent hand-written rule.
- Examine missingness, temporal change, feature availability and potential leakage.
- Present the model through a Streamlit application.

## Dataset

The project uses `Base.csv` from the **Bank Account Fraud Dataset Suite (NeurIPS 2022)**.

- Kaggle dataset: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022

The dataset contains 1,000,000 application records and 32 original columns. The target is `fraud_bool`, with 11,029 fraud cases (1.1029%) and 988,971 non-fraud cases (98.8971%).

The data is a synthetic bank-account application-fraud benchmark. Obtain the dataset from Kaggle and follow its licence terms. The raw dataset is intentionally excluded from this repository.

### Prepare the dataset

1. Download `Base.csv` from the Kaggle link above.
2. Place it at:

   ```text
   data/raw/Base.csv
   ```

3. Do not commit the raw dataset to GitHub.

## Chronological evaluation design

The notebook uses a time-based split:

| Partition | Months | Purpose |
|---|---|---|
| Training | 0–5 | Fit preprocessing and models |
| Validation | 6 | Compare models and select operating policies |
| Test | 7 | Final held-out evaluation |

Fraud prevalence in the existing analysis was 1.0253% in training, 1.3405% in validation and 1.4746% in test. This change is important when interpreting precision-recall metrics and temporal stability.

## Models and evaluation

The project compares:

- Logistic Regression
- Random Forest
- XGBoost
- A hand-written rule based on selected application signals

Evaluation includes PR-AUC, ROC-AUC, precision, recall, fraud caught, legitimate applications sent to review, lift versus random selection, and review-capacity analysis.

The final held-out test month contains 96,843 applications, including 1,428 fraud cases (1.4746%). The baseline Logistic Regression model achieved:

| Metric | Result |
|---|---:|
| Test PR-AUC | 0.1611 |
| Test ROC-AUC | 0.8760 |
| Applications reviewed at 5% capacity | 4,843 |
| Fraud caught at 5% capacity | 670 |
| Recall at 5% capacity | 46.92% |
| Precision at 5% capacity | 13.83% |
| Legitimate applications reviewed | 4,173 |
| Lift versus random selection | 9.38× |

The 5% result is a **capacity-based ranking result**: the highest-risk 5% of test applications are selected for review. It is not a fixed probability threshold.

### Validation model comparison

The models were compared on validation month 6 before the final test evaluation:

| Model | PR-AUC | ROC-AUC | Fraud caught at 5% capacity | Precision at 5% | Recall at 5% |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.1317 | 0.8738 | 655 | 12.11% | 45.17% |
| XGBoost | 0.1473 | 0.8793 | 654 | 12.09% | 45.10% |
| Random Forest | 0.1252 | 0.8698 | 635 | 11.74% | 43.79% |

XGBoost had the highest validation PR-AUC and ROC-AUC, while Logistic Regression caught one more fraud case at the 5% review capacity. Given the near-identical review-queue result and Logistic Regression's greater ease of interpretation, Logistic Regression was selected as the primary model. The one-case difference should not be treated as evidence of a meaningful performance advantage.

### Review-capacity trade-off

| Review capacity | Applications reviewed | Fraud caught | Recall | Precision | Legitimate applications reviewed | Lift versus random |
|---|---:|---:|---:|---:|---:|---:|
| 1% | 969 | 253 | 17.72% | 26.11% | 716 | 17.71× |
| 2% | 1,937 | 384 | 26.89% | 19.82% | 1,553 | 13.44× |
| 5% | 4,843 | 670 | 46.92% | 13.83% | 4,173 | 9.38× |
| 10% | 9,685 | 908 | 63.59% | 9.38% | 8,777 | 6.36× |

Increasing review capacity catches more fraud but also sends more legitimate applications to manual review. At 5% capacity, 86.17% of reviewed applications are legitimate, so the review burden must be considered alongside recall.

### Fixed-cutoff test

A separate operating-policy analysis selected a score cutoff of **0.813772** on validation month 6 and applied that unchanged cutoff to test month 7. It sent 3,769 test applications (3.89%) to review, catching 595 fraud cases (41.67% recall) with 15.79% precision. This is distinct from selecting exactly the top 5% of the test month.

### Rule baseline and leakage sensitivity

The tie-safe rule policy `rule_score >= 2` reviewed 1,178 test applications (1.22%) and caught 42 fraud cases (2.94% recall), with 3.57% precision. The rule caught 20 fraud cases that the fixed-validation-cutoff model missed, suggesting some complementary signal, but it is not a strong standalone alternative.

A leakage-sensitivity experiment compared the baseline model, which excludes six timing-sensitive fields, with a sensitivity model that includes them. On test month 7, PR-AUC increased from 0.1611 to 0.1837 and recall at 5% capacity increased from 46.92% to 49.86%. This performance increase does not establish that the fields are legitimate decision-time predictors. Their availability at the actual onboarding decision point must be confirmed; the conservative model excluding them remains the primary result until then.

The 5% test metrics were also evaluated with 1,000 bootstrap replicates. The 95% intervals were 44.39%–49.31% for recall and 12.80%–14.81% for precision. These intervals quantify sampling uncertainty under the bootstrap procedure; they do not replace evaluation across additional time periods.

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
│   └── 03_feature_engineering_full_feedback.ipynb
├── outputs/
│   ├── charts/
│   └── metrics/
├── reports/
│   └── final_project_report.md
└── sql/
```

File names may differ if you choose to retain earlier notebook versions. Keep one clearly identified final notebook in the submitted repository.

## Environment setup

The instructions below use Windows PowerShell and assume the terminal is opened in the project root.

### 1. Create and activate a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe --version
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Open the notebooks

Open the `notebooks` folder in VS Code. Select the `.venv` Python kernel, then run the notebooks in order:

1. `01_data_verification.ipynb`
2. `02_data_quality_and_temporal_analysis.ipynb`
3. The final feature-engineering notebook

Run the feature-engineering notebook from top to bottom because later analysis cells depend on variables created earlier.

## Run the Streamlit application

From the MerchantGuard project root:

```powershell
streamlit run app.py
```

The About MerchantGuard page reads its content from:

```text
reports/final_project_report.md
```

Keep that report file in the `reports` directory. The application also expects the saved model and preprocessing pipeline at the path configured in `app.py`.

## SQL and PostgreSQL

The `sql/` directory contains SQL scripts for validating the imported dataset and exploring fraud patterns. The database used in the local development setup was PostgreSQL, with the raw dataset imported into a table named `raw_applications`.

Database connection details and passwords must be kept local. Do not commit credentials, connection strings containing passwords, or `.env` files.

## Key reports and outputs
- `reports/final_project_report.md` — detailed methodology, findings, results and limitations.
- `outputs/metrics/` — generated evaluation tables and prediction-level outputs.
- `outputs/charts/` — generated model evaluation charts.

Generated metrics and charts should be checked against the final notebook run before being cited in the report.

## Important interpretation and limitations

1. **Target limitation:** `fraud_bool` is a binary application-level label. It does not measure loss severity, merchant-level fraud loss or chargebacks.
2. **Class imbalance:** Fraud is rare, so accuracy alone is not an adequate evaluation metric.
3. **Review burden:** A useful review queue can still contain many legitimate applications. Report precision and legitimate reviews alongside recall.
4. **Feature leakage:** Feature availability at the actual decision time must be confirmed with data owners. A higher score after adding timing-sensitive fields does not prove those fields are safe.
5. **Probability calibration:** The Logistic Regression model uses class weighting. Its predicted values should not automatically be interpreted as calibrated real-world fraud probabilities.
6. **Temporal uncertainty:** The final evaluation uses one held-out month. Bootstrap intervals provide a measure of sampling uncertainty, but additional periods are needed to assess temporal stability.
7. **Operational validation:** The model has not been piloted in a live merchant-onboarding workflow.

## Dataset attribution

Bank Account Fraud Dataset Suite (NeurIPS 2022), available through the Kaggle dataset page. Retain the original attribution and comply with the dataset's licence terms when sharing project materials.
