# MerchantGuard

---

## 1. Executive Summary

MerchantGuard is a machine-learning prototype designed to demonstrate how risk scoring can help prioritise potentially fraudulent applications during an onboarding process.

The system analyses application-related information, estimates the probability of fraud, ranks applications by predicted risk, and identifies the highest-risk 5% for manual review.

The project uses the Bank Account Fraud Dataset Suite as a proxy dataset because it contains a large number of application records and a rare fraud outcome. It combines Python-based data analysis, machine learning, PostgreSQL database operations, and a Streamlit interface.

The selected Logistic Regression model achieved a final test PR-AUC of **0.161063** and ROC-AUC of **0.875969**. At a 5% manual-review capacity, it identified 670 fraud cases out of 1,428 fraud cases in the final test period.

MerchantGuard is an academic prototype. It has not been trained or validated on actual Cashfree merchant onboarding data and must not be treated as a production-ready fraud prevention system.

## 2. Business Problem

During merchant onboarding, payment companies need to identify potentially risky applications without unnecessarily delaying legitimate merchants.

Reviewing every application manually is expensive and time-consuming. Automatically approving every application can expose the business to fraud risk.

The business problem is therefore to:

- Identify applications that have a higher likelihood of being fraudulent.
- Prioritise suspicious applications for investigation.
- Keep manual review within a limited operational capacity.
- Reduce unnecessary manual reviews of legitimate applications.
- Support consistent, data-driven risk decisions.

MerchantGuard demonstrates a risk-based review approach in which the highest-risk 5% of applications are selected for manual investigation.

The prototype focuses on risk ranking rather than automatically making final merchant approval or rejection decisions.

## 3. Dataset Selection and Description

### 3.1 Dataset selected

**Bank Account Fraud Dataset Suite (NeurIPS 2022)**

Source: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022

The dataset was selected because it provides a large collection of application records with a relatively rare fraud outcome. This makes it useful for studying class imbalance, fraud detection, missing information, and risk-based review prioritisation.

The dataset contains synthetic data based on an anonymised real-world bank-account application context. It is not actual Cashfree merchant onboarding or payment transaction data.

### 3.2 Dataset overview

| Attribute | Description |
|---|---|
| Dataset | Bank Account Fraud Dataset Suite |
| File used | Base.csv |
| Total records | 1,000,000 |
| Total columns | 32 |
| Target variable | fraud_bool |
| Fraud records | 11,029 |
| Legitimate records | 988,971 |
| Fraud prevalence | 1.1029% |
| Legitimate prevalence | 98.8971% |

### 3.3 Target variable

The target variable is `fraud_bool`.

- `0` represents a legitimate application.
- `1` represents a fraudulent application.

The objective is to estimate the probability that an application belongs to the fraud class.

The target is used only for training and evaluation. It must never be included as an input feature when generating predictions.

### 3.4 Why class imbalance matters

Fraud represents approximately 1.10% of the dataset. This means that legitimate applications greatly outnumber fraudulent applications.

A model that predicts every application as legitimate could achieve high accuracy while detecting no fraud.

For this reason, MerchantGuard evaluates performance using Precision-Recall AUC, ROC-AUC, precision at 5% review capacity, and recall at 5% review capacity rather than relying on accuracy alone.

## 4. Data Quality and Exploratory Analysis

Initial data verification confirmed that the dataset contains one million records and 32 columns.

The analysis examined:

- Dataset dimensions and column names.
- Data types and non-null record counts.
- Fraud and legitimate application distribution.
- Ordinary null values.
- Special missing-value indicators.
- Constant features.
- Fraud rates across missing and available feature groups.
- Missingness patterns across different months.
- Fraud prevalence over time.

### 4.1 Missing values

The standard null-value check found no ordinary NaN values.

However, several variables use special values to indicate unavailable information.

Examples include:

| Feature | Approximate missing percentage |
|---|---:|
| prev_address_months_count | 71.29% |
| bank_months_count | 25.36% |
| current_address_months_count | 0.43% |
| session_length_in_minutes | 0.20% |
| device_distinct_emails_8w | 0.04% |
| intended_balcon_amount | 74.25% |

The negative values in `intended_balcon_amount` are treated as missing according to the dataset convention used in this project.

The value `-1` is not automatically treated as missing in every column. For example, `credit_risk_score` requires separate interpretation rather than automatically converting its negative values to null.

### 4.2 Missingness analysis

Fraud rates were compared between applications with available and unavailable feature values.

Some missingness groups showed different fraud rates from their available-value groups. This indicates that missingness may contain predictive information.

However, these comparisons do not establish whether the missingness mechanism is MCAR (Missing Completely At Random), MAR (Missing At Random), or MNAR (Missing Not At Random).

Further information about the data-generation process would be required to establish the underlying mechanism.

### 4.3 Constant feature

The `device_fraud_count` feature had a value of zero for all one million records.

Since it has no variation, it cannot help distinguish fraud from legitimate applications in this dataset. It was therefore excluded from model predictors.

### 4.4 Temporal analysis

Fraud prevalence was examined across the eight available months.

The observed fraud rate increased from approximately 1.13% in month 0 to approximately 1.47% in month 7.

This indicates a change in fraud prevalence over time. The analysis does not establish the cause of that change.

A chronological split was selected to evaluate the model on later periods rather than randomly mixing records from all months.

## 5. Feature Availability and Data Leakage Considerations

A fraud model should only use information that would be available at the time the decision is made.

Using information collected after onboarding or generated as a consequence of a decision can create data leakage and produce misleading evaluation results.

MerchantGuard includes a feature audit to classify variables into candidate, investigate, and exclude groups.

The following decisions were made:

- `fraud_bool` was excluded from model inputs because it is the prediction target.
- `month` was retained for chronological splitting and temporal analysis, not used as a model predictor.
- `device_fraud_count` was excluded because it is constant.
- Features such as `credit_risk_score`, `proposed_credit_limit`, `session_length_in_minutes`, `keep_alive_session`, `days_since_request`, and `intended_balcon_amount` require particular attention to their availability and timing.

The dataset feature names alone do not prove that every variable is available at the exact merchant onboarding decision point.

Consequently, feature availability must be confirmed against the actual business workflow before any real-world use. The model should be regarded as an academic experiment until that verification is complete.

## 6. Data Splitting Strategy

A chronological split was used to simulate predicting fraud in a later time period.

| Dataset split | Months | Applications | Fraud cases | Fraud rate |
|---|---|---:|---:|---:|
| Training | 0–5 | 794,989 | 8,151 | 1.0253% |
| Validation | 6 | 108,168 | 1,450 | 1.3405% |
| Final test | 7 | 96,843 | 1,428 | 1.4746% |
| Total | 0–7 | 1,000,000 | 11,029 | 1.1029% overall |

The training period was used to fit the models. The validation period was used for model comparison and selection. The final test period was held out for the final performance assessment.

This approach provides a more realistic temporal evaluation than a random split, although it cannot guarantee future performance.

## 7. Model Development

Three machine-learning approaches were evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

A simple hand-written rule was also included as a benchmark.

The models were compared using:

- PR-AUC: measures the precision-recall trade-off and is especially useful for rare fraud outcomes.
- ROC-AUC: measures the ability to rank positive cases above negative cases across thresholds.
- Fraud caught at 5% review capacity.
- Precision at 5% review capacity.
- Recall at 5% review capacity.

The 5% review policy selects the highest-risk 5% of applications based on model scores. It is a capacity-based ranking policy, not a fixed probability threshold.

## 8. Validation Model Comparison

The following results were obtained during validation:

| Approach | PR-AUC | ROC-AUC | Fraud caught | Precision at 5% | Recall at 5% |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.1317 | 0.8738 | 655 | 12.11% | 45.17% |
| XGBoost | 0.1473 | 0.8793 | 654 | 12.09% | 45.10% |
| Random Forest | 0.1252 | 0.8698 | 635 | 11.74% | 43.79% |
| Hand-written rule | Not calculated | Not calculated | 112 | 2.07% | 7.72% |

XGBoost achieved the highest validation PR-AUC and ROC-AUC.

Logistic Regression achieved the highest validation recall at the 5% review capacity, with 655 fraud cases caught.

The validation results show that Logistic Regression and XGBoost performed similarly under the review-capacity constraint. Logistic Regression was selected for the final implementation because it achieved the highest validation recall at 5% review and provides a relatively straightforward model to explain.

The hand-written rule performed substantially worse in the reported validation comparison.

### Hand-Written Rule Definition

A simple rule-based scoring method was implemented as a benchmark against the machine-learning models.

The rule evaluates three application characteristics:

1. **Name-email similarity:** Adds 1 risk point when `name_email_similarity` is below 0.2279.
2. **Six-hour velocity:** Adds 1 risk point when `velocity_6h` is above 8113.5341.
3. **Foreign request:** Adds 1 risk point when `foreign_request` equals 1.

The numerical thresholds were calculated using the 25th percentile of name-email similarity and the 75th percentile of six-hour velocity from the training dataset only. This prevents validation and test data from influencing threshold selection.

Each triggered condition contributes one point to the total risk score. Therefore, an application can receive a score between 0 and 3.

Applications are ranked by their rule-based scores, and the highest-risk 5% are selected for manual review.

On the validation dataset, the rule-based approach caught 112 fraudulent applications, achieved 2.07% precision, and achieved 7.72% recall at 5% review capacity.

Compared with Logistic Regression, which caught 655 fraudulent applications and achieved 45.17% recall at the same review capacity, the hand-written rule performed considerably worse.

This demonstrates the limitations of a simple manually defined rule compared with a trained machine-learning model.

The hand-written rule is a benchmark rather than a production fraud policy.

## 9. Final Test Performance

The selected Logistic Regression model was evaluated on the held-out month 7 test period.

| Metric | Final test result |
|---|---:|
| PR-AUC | 0.161063 |
| ROC-AUC | 0.875969 |

The model's ranking performance was further evaluated under the 5% manual-review capacity.

### 9.1 Final 5% manual-review results

| Measure | Result |
|---|---:|
| Total test applications | 96,843 |
| Applications sent for review | 4,843 |
| Fraud cases caught | 670 |
| Legitimate applications reviewed | 4,173 |
| Precision at 5% review | 13.83% |
| Recall at 5% review | 46.92% |

### 9.2 Business interpretation

The review team examines approximately 5% of incoming applications, prioritised by predicted fraud risk.

In the final test period, the selected review queue contained 670 fraudulent applications and 4,173 legitimate applications.

The model therefore identified approximately 46.92% of all fraud cases in the final test period while sending approximately 5% of applications for manual review.

The precision of 13.83% means that approximately 13.83% of reviewed applications were fraudulent.

The remaining reviewed applications were legitimate and represent the investigation workload associated with identifying suspicious applications.

These results demonstrate the trade-off between fraud detection and manual-review capacity.

## 10. Technology Stack and System Architecture

MerchantGuard combines data analysis, machine learning, database operations, and an interactive application.

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data loading and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Model training, preprocessing, and evaluation |
| XGBoost | Alternative model comparison |
| PostgreSQL | Structured storage and SQL-based analysis |
| Psycopg | Python-to-PostgreSQL connectivity |
| SQLAlchemy | Database engine and connection management |
| Streamlit | Interactive risk-assessment interface |
| Matplotlib / Seaborn | Data visualisation |

### 10.1 PostgreSQL integration

The original dataset was imported into the PostgreSQL database named `merchant_risk_db`.

The imported table is:

`raw_applications`

SQL scripts were created to validate the database, examine fraud distributions, analyse monthly fraud rates, and investigate business-related feature groups and missingness patterns.

### 10.2 Streamlit application

The Streamlit application provides an interactive interface for entering application information and generating a risk assessment using the saved Logistic Regression model.

The interface demonstrates how a risk score can support the prioritisation of applications for further investigation.

The application is a local prototype and is not connected to a live Cashfree onboarding system.

## 11. Project Deliverables

The MerchantGuard project is organised into the following components:

| Project component | Location |
|---|---|
| Original dataset | `data/raw/Base.csv` |
| Demonstration sample | `data/sample/merchantguard_sample.csv` |
| Data verification notebook | `notebooks/01_data_verification.ipynb` |
| Data quality and temporal analysis | `notebooks/02_data_quality_and_temporal_analysis.ipynb` |
| Feature engineering and model development | `notebooks/03_feature_engineering.ipynb` |
| Saved Logistic Regression model | `models/merchantguard_logistic_regression.pkl` |
| Database validation SQL | `sql/01_database_validation.sql` |
| Business analysis SQL | `sql/02_business_analysis.sql` |
| Database loading script | `src/load_data_to_postgres.py` |
| Database connection test | `src/test_db_connection.py` |
| Sample generation script | `src/create_sample_data.py` |
| Streamlit application | `app.py` |
| Model metrics and review outputs | `outputs/metrics/` |
| Feature audit | `outputs/feature_audit.csv` |
| Feature availability audit | `outputs/feature_availability_audit.csv` |
| Final report | `reports/final_project_report.md` |

The demonstration sample contains 100 records, including 90 legitimate and 10 fraudulent examples. This is an intentionally fraud-enriched sample to make both target classes visible to a reviewer; it does not represent the original dataset's natural class distribution.

## 12. Limitations and Risks

MerchantGuard has important limitations that must be considered before interpreting its results.

**1. Dataset mismatch**

The dataset represents bank-account application fraud, not actual Cashfree merchant onboarding, payment gateway fraud, or chargebacks.

**2. Synthetic benchmark**

The dataset is synthetic and may not fully represent real merchant behaviour, fraud strategies, or operational conditions.

**3. Feature availability**

The exact availability of every feature at the onboarding decision point has not been independently established. Some features require additional investigation to avoid data leakage.

**4. Temporal drift**

Fraud prevalence changes across the observed months. Model performance may change as the applicant population and fraud patterns evolve.

**5. Missingness uncertainty**

Different fraud rates between missing and available groups do not prove a specific missingness mechanism.

**6. Operational assumptions**

The 5% review capacity is an assignment assumption. Actual review costs, investigation outcomes, merchant losses, and business constraints have not been measured.

**7. No production validation**

The model has not been evaluated on live Cashfree data, integrated into a production workflow, or tested through a real operational pilot.

For these reasons, MerchantGuard should be treated as an academic prototype for risk scoring and manual-review prioritisation, not as an autonomous approval or rejection system.

## 13. Conclusion

MerchantGuard demonstrates how machine learning can be used to prioritise potentially fraudulent applications under a limited manual-review capacity.

The project includes dataset verification, missingness analysis, temporal validation, model comparison, a 5% review strategy, PostgreSQL integration, and an interactive Streamlit application.

On the final held-out test period, Logistic Regression achieved a PR-AUC of 0.161063 and ROC-AUC of 0.875969. At 5% review capacity, it caught 670 fraud cases and achieved 46.92% recall.

The results demonstrate the potential value of risk-based prioritisation while also showing the operational cost of reviewing legitimate applications.

The next steps for a real deployment would include validating the approach on actual merchant onboarding data, confirming feature availability at decision time, assessing temporal stability, and conducting a controlled operational pilot.

**Final assessment:** MerchantGuard is an academic demonstration of fraud-risk scoring and review prioritisation. Its results are encouraging within the selected benchmark dataset but should not be interpreted as evidence of production readiness.

---

**Dataset attribution:** Bank Account Fraud Dataset Suite (NeurIPS 2022), provided through the Kaggle dataset page and the Feedzai research project. Please retain the original dataset attribution and follow its applicable licence terms when sharing project materials.
