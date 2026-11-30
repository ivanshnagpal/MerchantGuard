# 🛡️ MerchantGuard

### Risk Scoring and Manual Review Prioritisation for Merchant Onboarding

---

## 1. Project Overview

**MerchantGuard** is an end-to-end academic machine-learning prototype designed to demonstrate fraud-risk scoring and manual-review prioritisation in a merchant-onboarding scenario.

Financial platforms receive large volumes of applications, but only a limited proportion can be manually investigated. Reviewing every application is operationally expensive, while approving every application without risk assessment can expose a business to fraud.

MerchantGuard addresses this challenge by developing a model that assigns a fraud-risk probability to each application and ranks applications according to predicted risk.

The system demonstrates a review-capacity strategy in which the highest-risk 5% of applications are prioritised for manual investigation.

### Key Objectives

- Analyse a large, imbalanced fraud dataset.
- Identify data-quality issues and missing-value patterns.
- Investigate whether input features are suitable for use at decision time.
- Develop and compare multiple machine-learning models.
- Evaluate performance using fraud-focused metrics.
- Implement a 5% manual-review prioritisation strategy.
- Compare machine-learning performance against a hand-written rule.
- Store and analyse application data using PostgreSQL.
- Build an interactive risk-assessment interface using Streamlit.

> **Important:** MerchantGuard is an academic prototype. It uses a synthetic bank-account application fraud dataset and has not been validated for actual Cashfree merchant-onboarding decisions or production fraud prevention.

---

## 2. Business Problem

A risk-management team cannot manually investigate every incoming application. It therefore needs a way to identify which applications should receive attention first.

MerchantGuard treats this as a binary fraud-risk prediction and ranking problem.

### Business decision workflow

| Risk assessment outcome | Intended interpretation |
|---|---|
| High predicted risk | Prioritise for manual investigation |
| Lower predicted risk | Lower priority for manual investigation |
| Manual-review selection | Select the highest-risk 5% of applications |

The model is designed to support investigation prioritisation, not to independently approve or reject real merchants.

### Business objective

Maximise the number of fraudulent applications identified while keeping the manual-review workload within approximately 5% of total application volume.

---

## 3. System Architecture

The project follows a data-to-decision workflow.

```mermaid
flowchart TD
    A["Bank Account Fraud Dataset<br/>Base.csv"] --> B["Data Verification"]
    B --> C["Data Quality and Exploratory Analysis"]
    C --> D["Feature Audit and Decision-Time Review"]
    D --> E["Temporal Train / Validation / Test Split"]
    E --> F["Data Preprocessing and Feature Engineering"]
    F --> G["Model Training"]
    G --> H["Model Comparison"]
    H --> I["Selected Model: Logistic Regression"]
    I --> J["Fraud Probability Scoring"]
    J --> K["Risk Ranking"]
    K --> L["Top 5% Manual Review Queue"]
    L --> M["Evaluation and Reporting"]
    B --> N["PostgreSQL Database"]
    N --> O["SQL Business Analysis"]
    I --> P["Saved Model"]
    P --> Q["Streamlit Application"]
```

### Workflow explanation

| Stage | Activity | Output |
|---|---|---|
| 1. Data ingestion | Load the source CSV dataset | Raw application data |
| 2. Data verification | Check dimensions, columns and data types | Verified dataset structure |
| 3. Data quality analysis | Examine missingness, sentinel values and class imbalance | Data-quality findings |
| 4. Feature audit | Review candidate features and decision-time availability | Feature audit files |
| 5. Temporal splitting | Separate training, validation and test periods | Three chronological datasets |
| 6. Preprocessing | Prepare numerical and categorical variables | Model-ready features |
| 7. Model training | Train and evaluate candidate algorithms | Trained models |
| 8. Model selection | Compare validation performance | Selected Logistic Regression model |
| 9. Risk scoring | Generate fraud probabilities | Scored applications |
| 10. Review prioritisation | Rank applications and select the top 5% | Manual-review queue |
| 11. Deployment interface | Load the saved model in Streamlit | Interactive prototype |

---

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data loading, cleaning and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing, machine learning and evaluation |
| XGBoost | Gradient-boosting model comparison |
| Matplotlib / Seaborn | Data visualisation |
| PostgreSQL 18 | Relational database and structured data storage |
| SQLAlchemy | Database connection management |
| Psycopg | PostgreSQL connectivity and bulk data loading |
| Streamlit | Interactive web application |
| Jupyter Notebook | Exploratory analysis and model development |
| VS Code | Development environment |

---

## 5. Dataset Description

### Dataset selected

**Bank Account Fraud Dataset Suite (NeurIPS 2022)**

Source: [Kaggle – Bank Account Fraud Dataset](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)

Official repository: [Feedzai – Bank Account Fraud](https://github.com/feedzai/bank-account-fraud)

Research paper: [NeurIPS 2022 dataset paper](https://arxiv.org/abs/2211.13358)

The project uses the `Base.csv` dataset.

### Dataset statistics

| Property | Value |
|---|---:|
| Total records | 1,000,000 |
| Total columns | 32 |
| Fraudulent applications | 11,029 |
| Legitimate applications | 988,971 |
| Fraud prevalence | 1.1029% |
| Legitimate prevalence | 98.8971% |

### Target variable

The prediction target is `fraud_bool`.

| Value | Meaning |
|---|---|
| 0 | Legitimate application |
| 1 | Fraudulent application |

The dataset was selected because it provides a large-scale, highly imbalanced fraud-classification problem suitable for studying risk ranking.

**Dataset limitation:** The source represents synthetic bank-account application data. It is a proxy for the assignment scenario, not actual merchant onboarding, Cashfree transactions or Cashfree fraud labels.

### Dataset licence

The Kaggle dataset is listed under CC BY-NC-SA 4.0. Review the licence terms before redistribution. Attribute the original dataset and avoid distributing the full source dataset as part of this project submission unless permitted.

---

## 6. Data Quality and Exploratory Analysis

The data-quality analysis examines the structure and reliability of the input data before model development.

### Areas investigated

| Analysis | Purpose |
|---|---|
| Dataset dimensions | Understand the number of records and features |
| Data types | Identify numerical and categorical columns |
| Target distribution | Measure the rarity of fraud cases |
| Missing-value analysis | Identify missing and sentinel-coded values |
| Missingness patterns | Compare fraud rates for missing and available groups |
| Constant-feature analysis | Identify features without useful variation |
| Temporal analysis | Examine fraud prevalence across dataset months |
| Feature audit | Assess potential usefulness and decision-time availability |

### Special missing-value indicators

Some dataset columns use special values rather than ordinary null values.

Examples include:

- `prev_address_months_count = -1`
- `bank_months_count = -1`
- `current_address_months_count = -1`
- `session_length_in_minutes = -1`

Negative values in `intended_balcon_amount` were also investigated as a documented missing-value representation.

Missingness can carry information about an application, but differences in fraud rates between missing and available groups do not prove whether the missingness mechanism is MCAR, MAR or MNAR.

A constant feature such as `device_fraud_count`, which contained no variation in this dataset, was excluded from modelling.

---

## 7. Temporal Data Splitting

A chronological split was used to evaluate the model on later periods rather than relying on a random split.

| Dataset partition | Month values | Number of records | Fraud cases |
|---|---|---:|---:|
| Training | 0–5 | 794,989 | 8,151 |
| Validation | 6 | 108,168 | 1,450 |
| Final test | 7 | 96,843 | 1,428 |
| **Total** | **0–7** | **1,000,000** | **11,029** |

### Why chronological splitting?

A time-based split provides a more realistic evaluation of how a model trained on earlier applications performs on later applications.

The observed fraud prevalence increases across the validation and final-test periods. This highlights the importance of monitoring temporal changes in fraud patterns.

The month field was retained for temporal splitting and analysis rather than used as a model predictor.

---

## 8. Feature Engineering and Leakage Prevention

Feature preparation is an important part of fraud-risk modelling.

The project includes a feature audit to distinguish candidate predictors from variables that require additional investigation.

### Feature review principles

- Exclude the target variable from model inputs.
- Exclude the month field from predictors while retaining it for chronological splitting.
- Exclude constant features.
- Handle documented sentinel values appropriately.
- Preserve relevant missingness information where appropriate.
- Fit preprocessing transformations using training data only.
- Investigate whether each predictor is genuinely available before the onboarding decision.

### Decision-time availability

A feature's presence in a dataset does not automatically mean it is available at the time an onboarding decision is made.

Variables such as session information, proposed limits, upstream risk scores and transaction-related measurements require business-context verification.

The feature audit records candidate and investigate classifications. Final production use would require confirmation from the actual data owners and onboarding workflow.

---

## 9. Model Development and Comparison

Three machine-learning algorithms were evaluated:

| Model | Description |
|---|---|
| Logistic Regression | Interpretable linear classification baseline |
| Random Forest | Ensemble of decision trees |
| XGBoost | Gradient-boosted decision trees |

A separate hand-written rule-based scoring method was also implemented as a benchmark.

### Validation results

| Approach | PR-AUC | ROC-AUC | Fraud caught | Precision at 5% | Recall at 5% |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.1317 | 0.8738 | 655 | 12.11% | 45.17% |
| XGBoost | 0.1473 | 0.8793 | 654 | 12.09% | 45.10% |
| Random Forest | 0.1252 | 0.8698 | 635 | 11.74% | 43.79% |
| Hand-written rule | N/A | N/A | 112 | 2.07% | 7.72% |

### Model selection

XGBoost achieved the highest validation PR-AUC and ROC-AUC.

Logistic Regression achieved the highest validation recall at the 5% review capacity and caught 655 fraud cases, narrowly exceeding XGBoost.

Logistic Regression was selected for the final implementation because the operational objective prioritises identifying as many fraud cases as possible within the fixed review capacity, and the model also provides a relatively straightforward approach to explain.

---

## 10. Hand-Written Rule Benchmark

A manually defined scoring method was implemented to provide a simple comparison against machine learning.

Each of the following conditions adds one risk point:

| Feature | Rule condition | Points |
|---|---|---:|
| `name_email_similarity` | Below 0.2279 | +1 |
| `velocity_6h` | Above 8113.5341 | +1 |
| `foreign_request` | Equal to 1 | +1 |

The two numerical thresholds were calculated using the 25th percentile and 75th percentile, respectively, from training data only.

The total score ranges from 0 to 3. Applications are ranked by this score, and the highest-risk 5% are selected for manual review.

### Validation performance

| Metric | Result |
|---|---:|
| Fraud caught | 112 |
| Precision at 5% | 2.07% |
| Recall at 5% | 7.72% |

The hand-written rule performed substantially worse than Logistic Regression on the validation dataset.

It serves as an interpretable benchmark, not a production fraud policy.

---

## 11. Evaluation Metrics

Because fraud is rare, accuracy alone is not a suitable measure of model performance.

MerchantGuard focuses on the following metrics:

| Metric | Explanation | Business relevance |
|---|---|---|
| PR-AUC | Area under the Precision-Recall curve | Measures performance on the rare fraud class |
| ROC-AUC | Area under the ROC curve | Measures ranking discrimination |
| Precision at 5% | Fraud cases among selected review applications | Indicates review efficiency |
| Recall at 5% | Share of all fraud cases selected for review | Indicates fraud coverage |
| Fraud caught | Number of fraud cases selected | Direct operational measure |

The 5% review metrics are particularly important because they reflect the stated manual-review capacity constraint.

---

## 12. Final Test Results

The selected Logistic Regression model was evaluated on the held-out month 7 test dataset.

### Model performance

| Metric | Final test result |
|---|---:|
| PR-AUC | **0.161063** |
| ROC-AUC | **0.875969** |

### Manual-review performance

| Metric | Result |
|---|---:|
| Total test applications | 96,843 |
| Applications reviewed | 4,843 |
| Fraud cases caught | 670 |
| Legitimate applications reviewed | 4,173 |
| Precision at 5% | **13.83%** |
| Recall at 5% | **46.92%** |

### Business interpretation

The model selected approximately 5% of test applications for manual review.

Among the selected applications, 670 were fraudulent and 4,173 were legitimate.

The model therefore identified 46.92% of all fraud cases while directing a limited proportion of the application volume to manual investigation.

The 4,173 legitimate applications represent the additional review workload associated with the chosen review capacity.

These are retrospective test results using known labels, not guaranteed future business outcomes.

---

## 13. PostgreSQL Integration

PostgreSQL was incorporated to demonstrate structured data storage and SQL-based analysis.

### Database configuration

| Property | Configuration |
|---|---|
| Database | `merchant_risk_db` |
| Main table | `raw_applications` |
| Database engine | PostgreSQL 18 |
| Python connectivity | Psycopg and SQLAlchemy |
| Data import method | PostgreSQL COPY |

The raw dataset was imported into the `raw_applications` table.

### SQL analysis

The SQL scripts support:

- Database and table validation.
- Total application counts.
- Fraud and legitimate application distribution.
- Fraud rates across months.
- Fraud rates across payment types.
- Employment and housing segment analysis.
- Missingness-related comparisons.
- Descriptive business analysis.

SQL analysis is used to complement the Python-based modelling workflow.

---

## 14. Streamlit Application

MerchantGuard includes an interactive Streamlit application in `app.py`.

### Application capabilities

- Load the saved Logistic Regression model.
- Accept application feature inputs through an interactive interface.
- Generate a fraud-risk probability.
- Present a risk assessment to the user.
- Demonstrate how model predictions can support review prioritisation.

### Run locally

Open a terminal from the project root and execute:

```bash
# Activate the virtual environment on Windows
.venv\Scripts\activate

# Install project dependencies
pip install -r requirements.txt

# Launch the Streamlit application
streamlit run app.py
```

The application is normally available at:

```text
http://localhost:8501
```

The Streamlit application is a local demonstration. It is not a deployed production service.

---

## 15. Project Directory Structure

```text
MerchantGuard/
│
├── app.py
│
├── data/
│   ├── raw/
│   │   └── Base.csv
│   ├── processed/
│   └── sample/
│       └── merchantguard_sample.csv
│
├── models/
│   └── merchantguard_logistic_regression.pkl
│
├── notebooks/
│   ├── 01_data_verification.ipynb
│   ├── 02_data_quality_and_temporal_analysis.ipynb
│   └── 03_feature_engineering.ipynb
│
├── outputs/
│   ├── charts/
│   ├── metrics/
│   │   ├── final_test_results.csv
│   │   ├── validation_model_comparison.csv
│   │   ├── scored_test_applications.csv
│   │   └── operational_review_queue.csv
│   ├── feature_audit.csv
│   └── feature_availability_audit.csv
│
├── reports/
│   ├── final_project_report.md
│   └── one_page_summary.md
│
├── sql/
│   ├── 01_database_validation.sql
│   └── 02_business_analysis.sql
│
├── src/
│   ├── create_sample_data.py
│   ├── load_data_to_postgres.py
│   └── test_db_connection.py
│
├── requirements.txt
└── README.md
```

---

## 16. Reproducibility and Submission Files

The repository contains the main components needed to understand and reproduce the prototype:

| Component | Location |
|---|---|
| Data verification | `notebooks/01_data_verification.ipynb` |
| Data quality analysis | `notebooks/02_data_quality_and_temporal_analysis.ipynb` |
| Feature engineering and modelling | `notebooks/03_feature_engineering.ipynb` |
| Trained model | `models/` |
| Final metrics | `outputs/metrics/` |
| Feature audit | `outputs/` |
| SQL scripts | `sql/` |
| Streamlit interface | `app.py` |
| Detailed report | `reports/final_project_report.md` |
| One-page summary | `reports/one_page_summary.md` |

The original dataset should be obtained from its published source. Do not include database passwords, local environment files or other credentials in the repository.

The saved model was created using a particular preprocessing and feature configuration. Any future scoring implementation must use the same expected feature schema and preprocessing steps.

---

## 17. Limitations and Responsible Use

MerchantGuard has several important limitations:

1. **Synthetic dataset:** The dataset is a proxy for the assignment scenario, not actual Cashfree merchant data.
2. **Feature availability:** Some variables require further verification to establish that they are available at the actual decision point.
3. **Temporal drift:** Fraud prevalence varies across dataset months. Model performance may change over time.
4. **Missingness:** Observed differences between missing and available groups do not establish a specific missingness mechanism.
5. **Review workload:** The 5% strategy still sends legitimate applications for manual investigation.
6. **Production readiness:** The model has not undergone live validation, operational monitoring, fairness assessment or production security review.
7. **Model artefacts:** Saved model files should only be loaded from trusted sources.

The system should be treated as a demonstration of risk ranking and review prioritisation, not as an autonomous merchant approval or rejection system.

---

## 18. Future Improvements

Potential extensions include:

- Validate the model using genuine merchant-onboarding data.
- Verify feature availability with the business and data teams.
- Monitor model performance and fraud prevalence over time.
- Evaluate calibration and threshold stability.
- Add model explainability using feature-contribution methods.
- Introduce reviewer feedback and investigation outcomes.
- Add secure authentication and role-based access.
- Deploy the application in a controlled environment after appropriate validation.

---

## 19. Conclusion

MerchantGuard demonstrates an end-to-end approach to an imbalanced fraud-risk scoring problem.

The project combines data-quality analysis, temporal validation, feature auditing, machine-learning model comparison, SQL-based business analysis and an interactive Streamlit prototype.

Logistic Regression was selected based on its validation recall at 5% review capacity. On the held-out test period, it achieved a PR-AUC of 0.161063, ROC-AUC of 0.875969 and recall of 46.92% at the 5% review capacity.

The results demonstrate how a risk-scoring model can help prioritise a limited manual-review workload in an academic prototype.

**Project:** MerchantGuard  
**Use case:** Fraud-risk scoring and manual-review prioritisation  
**Implementation:** Python, Scikit-learn, PostgreSQL and Streamlit  
**Status:** Academic prototype

---

*Dataset attribution: Bank Account Fraud Dataset Suite (NeurIPS 2022), Feedzai. See the linked Kaggle dataset, official repository and research paper for source information and licence terms.*