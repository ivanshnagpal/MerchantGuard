
-- ============================================================
-- MERCHANTGUARD
-- 02_BUSINESS_ANALYSIS.sql
-- Purpose: Business-focused fraud risk analysis
-- Database: merchant_risk_db
-- Table: raw_applications
-- ============================================================


-- QUERY 1: Fraud analysis by payment type

SELECT
    payment_type,
    COUNT(*) AS total_applications,
    SUM(fraud_bool) AS fraud_cases,
    ROUND(AVG(fraud_bool) * 100, 3) AS fraud_rate_percent
FROM raw_applications
GROUP BY payment_type
ORDER BY fraud_rate_percent DESC;


-- QUERY 2: Fraud analysis by employment status

SELECT
    employment_status,
    COUNT(*) AS total_applications,
    SUM(fraud_bool) AS fraud_cases,
    ROUND(AVG(fraud_bool) * 100, 3) AS fraud_rate_percent
FROM raw_applications
GROUP BY employment_status
ORDER BY fraud_rate_percent DESC;


-- QUERY 3: Fraud analysis by housing status

SELECT
    housing_status,
    COUNT(*) AS total_applications,
    SUM(fraud_bool) AS fraud_cases,
    ROUND(AVG(fraud_bool) * 100, 3) AS fraud_rate_percent
FROM raw_applications
GROUP BY housing_status
ORDER BY fraud_rate_percent DESC;


-- QUERY 4: Fraud analysis by application source

SELECT
    source,
    COUNT(*) AS total_applications,
    SUM(fraud_bool) AS fraud_cases,
    ROUND(AVG(fraud_bool) * 100, 3) AS fraud_rate_percent
FROM raw_applications
GROUP BY source
ORDER BY fraud_rate_percent DESC;


-- QUERY 5: Fraud analysis by previous address information

SELECT
    CASE
        WHEN prev_address_months_count = -1
        THEN 'Missing'
        ELSE 'Available'
    END AS address_information,

    COUNT(*) AS total_applications,
    SUM(fraud_bool) AS fraud_cases,

    ROUND(
        AVG(fraud_bool) * 100, 3
    ) AS fraud_rate_percent

FROM raw_applications
GROUP BY address_information
ORDER BY fraud_rate_percent DESC;


-- QUERY 6: Fraud analysis by bank history availability

SELECT
    CASE
        WHEN bank_months_count = -1
        THEN 'Missing'
        ELSE 'Available'
    END AS bank_information,

    COUNT(*) AS total_applications,
    SUM(fraud_bool) AS fraud_cases,

    ROUND(
        AVG(fraud_bool) * 100, 3
    ) AS fraud_rate_percent

FROM raw_applications
GROUP BY bank_information
ORDER BY fraud_rate_percent DESC;


-- QUERY 7: Fraud analysis by customer age

SELECT
    customer_age,
    COUNT(*) AS total_applications,
    SUM(fraud_bool) AS fraud_cases,

    ROUND(
        AVG(fraud_bool) * 100, 3
    ) AS fraud_rate_percent

FROM raw_applications
GROUP BY customer_age
ORDER BY customer_age;


-- QUERY 8: Fraud analysis by foreign request

SELECT
    foreign_request,
    COUNT(*) AS total_applications,
    SUM(fraud_bool) AS fraud_cases,

    ROUND(
        AVG(fraud_bool) * 100, 3
    ) AS fraud_rate_percent

FROM raw_applications
GROUP BY foreign_request
ORDER BY fraud_rate_percent DESC;


-- QUERY 9: Fraud analysis by free email usage

SELECT
    email_is_free,
    COUNT(*) AS total_applications,
    SUM(fraud_bool) AS fraud_cases,

    ROUND(
        AVG(fraud_bool) * 100, 3
    ) AS fraud_rate_percent

FROM raw_applications
GROUP BY email_is_free
ORDER BY fraud_rate_percent DESC;


-- QUERY 10: Overall missing previous address statistics

SELECT
    COUNT(*) AS total_applications,

    SUM(
        CASE
            WHEN prev_address_months_count = -1 THEN 1
            ELSE 0
        END
    ) AS missing_address_records,

    ROUND(
        AVG(
            CASE
                WHEN prev_address_months_count = -1 THEN 1.0
                ELSE 0.0
            END
        ) * 100, 2
    ) AS missing_address_percentage

FROM raw_applications;


-- ============================================================
-- END OF BUSINESS ANALYSIS
-- ============================================================
