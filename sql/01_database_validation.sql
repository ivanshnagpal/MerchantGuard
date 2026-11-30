
-- =====================================================
-- MERCHANTGUARD
-- 01_DATABASE_VALIDATION.sql
-- Purpose: Validate PostgreSQL database and imported data
-- =====================================================


-- QUERY 1: Check database connection
SELECT
    current_database() AS database_name,
    current_user AS database_user,
    version() AS postgresql_version;


-- QUERY 2: Count total applications
SELECT
    COUNT(*) AS total_applications
FROM raw_applications;


-- QUERY 3: Count legitimate and fraudulent applications
SELECT
    fraud_bool,
    COUNT(*) AS application_count,
    ROUND(
        COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (), 4
    ) AS percentage
FROM raw_applications
GROUP BY fraud_bool
ORDER BY fraud_bool;


-- QUERY 4: Calculate monthly fraud rates
SELECT
    month,
    COUNT(*) AS total_applications,
    SUM(fraud_bool) AS fraud_cases,
    ROUND(
        AVG(fraud_bool) * 100, 4
    ) AS fraud_rate_percent
FROM raw_applications
GROUP BY month
ORDER BY month;


-- QUERY 5: Check constant device fraud count
SELECT
    device_fraud_count,
    COUNT(*) AS application_count
FROM raw_applications
GROUP BY device_fraud_count;


-- QUERY 6: Check number of columns in the table
SELECT
    COUNT(*) AS total_columns
FROM information_schema.columns
WHERE table_schema = 'public'
AND table_name = 'raw_applications';


-- QUERY 7: Verify month distribution
SELECT
    month,
    COUNT(*) AS application_count
FROM raw_applications
GROUP BY month
ORDER BY month;


-- =====================================================
-- END OF DATABASE VALIDATION
-- =====================================================
