# MerchantGuard

---

## 1. Executive Summary

MerchantGuard is a machine-learning prototype designed to demonstrate how risk scoring can help prioritise potentially fraudulent applications during an onboarding process.

The system analyses application-related information, estimates the probability of fraud, ranks applications by predicted risk, and identifies the highest-risk 5% for manual review.

The project uses the Bank Account Fraud Dataset Suite as a proxy dataset because it contains a large number of application records and a rare fraud outcome. It combines Python-based data analysis, machine learning, PostgreSQL database operations, and a Streamlit interface.

The selected Logistic Regression model achieved a final test PR-AUC of **0.161063** and ROC-AUC of **0.875969**. When the test set was ranked to fill a 5% review capacity, it selected 4,843 applications and identified 670 of the 1,428 fraud cases (46.92% recall, 13.83% precision).

Two further results matter for how the numbers should be read. First, ranking a whole month after the fact is not how an onboarding system decides; a score cutoff has to be fixed in advance. A cutoff chosen on validation month 6 and applied unchanged to test month 7 reviewed 3.89% of applications and caught 595 of the 1,428 fraud cases (41.67% recall, 15.79% precision), so that is the more realistic operating result. Second, the applications that are not reviewed are not risk-free: at the 5% operating point the approved pool still contains 758 fraud cases, a fraud rate of 0.82% (about 1 in 121), compared with 1.47% before scoring (Section 9.3).

MerchantGuard is an academic prototype. It has not been trained or validated on actual merchant onboarding data and must not be treated as a production-ready fraud prevention system.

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

Source:  
https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022

The dataset was selected because it provides a large collection of application records with a relatively rare fraud outcome. This makes it useful for studying class imbalance, fraud detection, missing information, and risk-based review prioritisation.

The dataset contains synthetic data based on an anonymised real-world bank-account application context. It is not actual merchant onboarding or payment transaction data.

### 3.2 Dataset overview

| Attribute | Description |
|---|---|
| Dataset | Bank Account Fraud Dataset Suite |
| File used | `Base.csv` |
| Total records | 1,000,000 |
| Total columns | 32 |
| Target variable | `fraud_bool` |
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
| `prev_address_months_count` | 71.29% |
| `bank_months_count` | 25.36% |
| `current_address_months_count` | 0.43% |
| `session_length_in_minutes` | 0.20% |
| `device_distinct_emails_8w` | 0.04% |
| `intended_balcon_amount` | 74.25% |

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

The monthly fraud rate was approximately 1.13%, 0.94%, 0.88%, 0.92%, 1.14%, 1.18%, 1.34% and 1.47% in months 0 to 7. The movement is therefore not a steady rise: it fell to a low in month 2 and has risen in every month since, so the training period (months 0-5) is a lower-fraud regime than the validation and test months.

This indicates a change in fraud prevalence over time. The analysis does not establish the cause of that change, and it means the later months are a harder and less representative test of a model fitted on earlier data than a random split would suggest.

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

- **PR-AUC:** Measures the precision-recall trade-off and is especially useful for rare fraud outcomes.
- **ROC-AUC:** Measures the ability to rank positive cases above negative cases across thresholds.
- **Fraud caught at 5% review capacity.**
- **Precision at 5% review capacity.**
- **Recall at 5% review capacity.**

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

The hand-written rule performed substantially worse than the machine-learning models in the initial validation comparison. That initial top-5% ranking has an important tie-handling limitation: the rule produces only four possible scores (0–3), so many applications share the same score. Selecting an exact 5% by row order among tied applications is not a defensible operational policy.

### Hand-Written Rule Definition

A simple rule-based scoring method was implemented as a benchmark against the machine-learning models.

The rule evaluates three application characteristics:

1. **Name-email similarity:** Adds 1 risk point when `name_email_similarity` is below 0.2279.
2. **Six-hour velocity:** Adds 1 risk point when `velocity_6h` is above 8113.5341.
3. **Foreign request:** Adds 1 risk point when `foreign_request` equals 1.

The numerical thresholds were calculated using the 25th percentile of name-email similarity and the 75th percentile of six-hour velocity from the training dataset only. Each triggered condition contributes one point, giving a total score between 0 and 3.

To avoid arbitrary row-order selection among tied scores, the tie-safe policy evaluated separately is `rule_score >= 2`. It does not fill a fixed 5% review quota; actual review volume is reported:

| Dataset | Applications reviewed | Review rate | Fraud caught | Precision | Recall | Lift versus random |
|---|---:|---:|---:|---:|---:|---:|
| Validation month 6 | 2,614 | 2.42% | 57 | 2.18% | 3.93% | 1.63× |
| Test month 7 | 1,178 | 1.22% | 42 | 3.57% | 2.94% | 2.42× |

This tie-safe policy is substantially more conservative than the machine-learning review queue. On test data, the rule caught 42 fraud cases while reviewing 1.22% of applications. It is a benchmark rather than a production fraud policy.

### Matched-capacity comparison: rule versus Logistic Regression

The rule queue (1.22% to 2.42% of applications) is much smaller than the 5% model queue, so the two are not like-for-like. To compare them fairly, the model was also evaluated on exactly as many applications as the rule selected in each period, taking the highest-scored applications.

| Period | Policy | Applications reviewed | Fraud caught | Recall | Precision | Legitimate applications reviewed |
|---|---|---:|---:|---:|---:|---:|
| Validation month 6 | Rule (score >= 2) | 2,614 | 57 | 3.93% | 2.18% | 2,557 |
| Validation month 6 | Logistic Regression (matched capacity) | 2,614 | 427 | 29.45% | 16.34% | 2,187 |
| Test month 7 | Rule (score >= 2) | 1,178 | 42 | 2.94% | 3.57% | 1,136 |
| Test month 7 | Logistic Regression (matched capacity) | 1,178 | 283 | 19.82% | 24.02% | 895 |

Source: `outputs/metrics/matched_capacity_rule_model_comparison.csv`, regenerated by `src/reproduce_report_numbers.py`.

### Does the rule earn its place? Recommendation

The rule does not earn a place as a standalone review policy. The recommendation to the team that wrote it is:

- **It is dominated at equal cost.** For the same number of reviews the model catches 6.7 times as many fraud cases on test (283 versus 42) and 7.5 times as many on validation (427 versus 57).
- **It is better than random, but modestly.** Test precision of 3.57% is 2.42 times the 1.47% base rate, but the rule's lift fell from 1.63 times on validation to 2.42 times on test, and a bootstrap of the test month (2,000 replicates, seed 42) puts the lift anywhere from roughly 1.7 to 3.1 times. This and every other figure added in Sections 8 and 9.3 can be regenerated with `python src/reproduce_report_numbers.py`, which reads only the saved prediction files and stops if any value disagrees with the report.
- **Its combination logic is not monotonic.** A score of 3 (all three conditions) contained 0 fraud cases among 17 test applications and 0 among 61 validation applications, while a score of 2 contained 42 and 57. The sample is small, but nothing supports the assumption that more triggered conditions mean more risk.
- **Its extra catches are expensive.** Against the model's 5% test queue, the rule flags 1,051 additional applications and 18 of them are fraud (1.7% precision, close to the 1.47% base rate). Against the fixed-cutoff model it adds 1,064 reviews for 20 fraud cases (1.9%). The "20 cases the model missed" is therefore a weak signal of complementarity, not a reason to run both queues.
- **What to do instead.** Retire it as a standalone policy. Keep its three conditions as candidate inputs or monitoring signals, and note that the model already uses name-email similarity, six-hour velocity and foreign request as features. If the team wants a rule for explainability or audit, it should be re-derived on the model's residual errors rather than hand-set.

One caveat applies to the framing: the thresholds were set from training-data percentiles (25th and 75th), so this is a data-derived rule, not an independent hand-written one. A rule written by an analyst without reference to the data could perform better or worse.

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

### 9.3 Residual risk in the approved pool

Reviewing 5% of applications means approving the other 95% automatically. The question for the business is whether that approved pool is acceptably clean. On the test month it is cleaner than the unscored population, but it is not clean.

| Operating point | Auto-approved | Fraud in approved pool | Fraud rate in approved pool | Fraud share missed |
|---|---:|---:|---:|---:|
| Test, top 5% ranked | 92,000 | 758 | 0.82% | 53.08% |
| Test, fixed validation cutoff (0.8138) | 93,074 | 833 | 0.89% | 58.33% |
| Validation, top 5% ranked | 102,759 | 795 | 0.77% | 54.83% |
| Test, no scoring (base rate) | 96,843 | 1,428 | 1.47% | 100% |

Scoring roughly halves the fraud rate of what is approved without review (1.47% to about 0.8% to 0.9%), but more than half of all fraud still passes through. The cost on the other side is that 4,173 of the 95,415 legitimate test applications (4.37%) are pulled into review at the 5% operating point. Whether this trade is acceptable depends on loss per missed fraud and cost per review, neither of which is measured in this project. The 5% capacity is an assignment assumption.

The top-5% result ranks the entire test month after it has been observed. An onboarding system scores applications as they arrive and needs a cutoff fixed beforehand. The fixed-cutoff result in Section 10.2 is therefore the better guide to what a live system would deliver, and it shows both a lower review rate (3.89% instead of 5%) and lower recall (41.67% instead of 46.92%) because the score distribution shifted between months (the 5% cutoff moved from 0.8138 on validation to 0.7774 on test).

## 10. Additional Evaluation and Operational Analysis

### 10.1 Review-capacity trade-off on the test period

The model was evaluated at several review capacities by ranking test applications from highest to lowest predicted risk. These are test-period capacity-specific rankings, not fixed probability thresholds.

| Review capacity | Applications reviewed | Fraud caught | Recall | Precision | Legitimate applications reviewed | Lift versus random | Score cutoff |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1% | 969 | 253 | 17.72% | 26.11% | 716 | 17.71× | 0.916865 |
| 2% | 1,937 | 384 | 26.89% | 19.82% | 1,553 | 13.44× | 0.876234 |
| 5% | 4,843 | 670 | 46.92% | 13.83% | 4,173 | 9.38× | 0.777364 |
| 10% | 9,685 | 908 | 63.59% | 9.38% | 8,777 | 6.36× | 0.644554 |

Increasing review capacity catches more fraud but also sends more legitimate applications to manual review. The lift values compare the fraud concentration in the selected queue with random selection at the same review rate.

### 10.2 Fixed validation-selected threshold applied to test

A separate transfer check selected a probability cutoff using validation month 6 and then applied that same cutoff unchanged to test month 7. The validation-selected cutoff was **0.813772**.

| Dataset | Fixed cutoff | Applications reviewed | Review rate | Fraud caught | Recall | Precision | Legitimate applications reviewed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation month 6 | 0.813772 | 5,409 | 5.00% | 655 | 45.17% | 12.11% | 4,754 |
| Test month 7 | 0.813772 | 3,769 | 3.89% | 595 | 41.67% | 15.79% | 3,174 |

This is distinct from the test top-5% capacity analysis. Applying a fixed validation cutoff to test resulted in a 3.89% review rate, whereas ranking the test set to fill 5% selected 4,843 applications. The former evaluates threshold transfer; the latter evaluates a capacity-defined test queue. A threshold selected on validation should not be silently recalibrated using test labels.

### 10.3 Bootstrap uncertainty for test 5% metrics

A bootstrap analysis with 1,000 replicates estimated uncertainty around the test 5% review results.

| Metric | Point estimate | Bootstrap 95% interval |
|---|---:|---:|
| Fraud caught | 670 | 620–717 |
| Recall | 46.92% | 44.39%–49.31% |
| Precision | 13.83% | 12.80%–14.81% |
| Legitimate applications reviewed | 4,173 | 4,126–4,223 |

These intervals describe resampling uncertainty under the evaluated test sample and procedure. They do not account for all sources of uncertainty, such as future temporal drift, dataset mismatch, or changes in operational review policy.

### 10.4 Leakage sensitivity analysis

Six timing-sensitive fields were excluded from the conservative baseline model: `days_since_request`, `intended_balcon_amount`, `credit_risk_score`, `proposed_credit_limit`, `session_length_in_minutes`, and `keep_alive_session`. A sensitivity model included these six fields while keeping the same chronological split and evaluation approach.

| Split | Model variant | PR-AUC | ROC-AUC | Fraud caught at 5% | Precision at 5% | Recall at 5% |
|---|---|---:|---:|---:|---:|---:|
| Validation month 6 | Baseline: six fields excluded | 0.131743 | 0.873806 | 655 | 12.11% | 45.17% |
| Validation month 6 | Sensitivity: six fields included | 0.154874 | 0.882084 | 696 | 12.87% | 48.00% |
| Test month 7 | Baseline: six fields excluded | 0.161063 | 0.875969 | 670 | 13.83% | 46.92% |
| Test month 7 | Sensitivity: six fields included | 0.183719 | 0.886288 | 712 | 14.70% | 49.86% |

Including these fields improves the reported ranking metrics in both validation and test. This performance difference is a reason to investigate the fields, not proof that they are leakage. The key unresolved question is whether each field is genuinely available, and generated, before the onboarding decision. Until that is confirmed with data owners and workflow documentation, the conservative model excluding the six fields remains the primary result.

### 10.5 Missingness patterns and interpretation

The full-dataset missingness comparison shows materially different fraud rates for some missing and present groups:

| Feature | Availability | Applications | Fraud cases | Fraud rate |
|---|---|---:|---:|---:|
| `prev_address_months_count` | Missing | 712,920 | 10,134 | 1.42% |
| `prev_address_months_count` | Present | 287,080 | 895 | 0.31% |
| `bank_months_count` | Missing | 253,635 | 4,140 | 1.63% |
| `bank_months_count` | Present | 746,365 | 6,889 | 0.92% |
| `current_address_months_count` | Missing | 4,254 | 14 | 0.33% |
| `current_address_months_count` | Present | 995,746 | 11,015 | 1.11% |
| `session_length_in_minutes` | Missing | 2,015 | 18 | 0.89% |
| `session_length_in_minutes` | Present | 997,985 | 11,011 | 1.10% |

The monthly missingness output also shows that missingness rates vary over time. For example, `prev_address_months_count` missingness ranges from approximately 64.56% to 82.56% across the eight months. `intended_balcon_amount` missingness ranges from approximately 69.50% to 81.54%. This reinforces the need to monitor data collection patterns over time. These associations do not identify the cause of missingness or prove a particular MCAR/MAR/MNAR mechanism.

### 10.6 Logistic Regression coefficient interpretation

The largest positive encoded/scaled coefficients in the fitted Logistic Regression model include `categorical__housing_status_BA` (0.9938), `numerical__prev_address_months_count_was_missing` (0.7111), `categorical__employment_status_CC` (0.6690), and `categorical__device_os_windows` (0.6082). The largest negative coefficients include `categorical__device_os_linux` (-0.7960), `categorical__housing_status_BE` (-0.7373), and `categorical__employment_status_CF` (-0.6821).

These are conditional model associations on the encoded/scaled feature representation. They are not causal effects, and categorical coefficients are interpreted relative to the relevant encoding reference category. They should not be treated as standalone business rules or reasons to reject an applicant.

## 11. Technology Stack and System Architecture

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

### 11.1 PostgreSQL integration

The original dataset was imported into the PostgreSQL database named `merchant_risk_db`.

The imported table is:

`raw_applications`

SQL scripts were created to validate the database, examine fraud distributions, analyse monthly fraud rates, and investigate business-related feature groups and missingness patterns.

### 11.2 Streamlit application

The Streamlit application provides an interactive interface for entering application information and generating a risk assessment using the saved Logistic Regression model.

The interface demonstrates how a risk score can support the prioritisation of applications for further investigation.

The application is a local prototype and is not connected to a live merchant-onboarding system.

## 12. Project Deliverables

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

## 13. Limitations and Risks

MerchantGuard has important limitations that must be considered before interpreting its results.

**1. Dataset mismatch**

The dataset represents bank-account application fraud, not actual merchant onboarding, payment-gateway fraud, or chargebacks.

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

**7. Probability calibration**

The Logistic Regression model used class weighting to address class imbalance. Its output scores are useful for ranking in this experiment but should not automatically be interpreted as calibrated real-world fraud probabilities without a separate calibration assessment.

**8. Score drift and a single test month**

The score needed to fill 5% of the queue fell from 0.8138 on validation to 0.7774 on test, and fraud prevalence differs across months. All test conclusions rest on one month, and the bootstrap intervals in Section 10.3 resample that one month only; they do not capture training-set variance or further drift.

**9. Model choice is not statistically separable**

Logistic Regression and XGBoost differ by one fraud case at the validation 5% operating point (655 versus 654), while XGBoost is higher on PR-AUC and ROC-AUC. The choice of Logistic Regression is justified by interpretability, not by a measured performance advantage.

**10. No loss-based threshold**

The 5% review rate is taken as given. No fraud loss, chargeback loss or review cost has been used to choose it, so the report does not show that 5% is the economically best cutoff.

**11. No production validation**

The model has not been evaluated on live merchant data, integrated into a production workflow, or tested through a real operational pilot.

For these reasons, MerchantGuard should be treated as an academic prototype for risk scoring and manual-review prioritisation, not as an autonomous approval or rejection system.

## 14. Conclusion

MerchantGuard demonstrates how machine learning can be used to prioritise potentially fraudulent applications under a limited manual-review capacity.

The project includes dataset verification, missingness analysis, temporal validation, model comparison, a 5% review strategy, PostgreSQL integration, and an interactive Streamlit application.

On the final held-out test period, Logistic Regression achieved a PR-AUC of 0.161063 and ROC-AUC of 0.875969. At 5% review capacity, it caught 670 fraud cases and achieved 46.92% recall.

The results demonstrate the potential value of risk-based prioritisation while also showing the operational cost of reviewing legitimate applications.

The next steps for a real deployment would include validating the approach on actual merchant onboarding data, confirming feature availability at decision time, assessing temporal stability, and conducting a controlled operational pilot.

**Final assessment:** MerchantGuard is an academic demonstration of fraud-risk scoring and review prioritisation. Its results are encouraging within the selected benchmark dataset but should not be interpreted as evidence of production readiness.

---

**Dataset attribution:** Bank Account Fraud Dataset Suite (NeurIPS 2022), sourced from the [Kaggle dataset page](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022). Please retain the original dataset attribution and follow its applicable licence terms when sharing project materials.
