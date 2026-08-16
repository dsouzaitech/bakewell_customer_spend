-- =============================================================================
-- Bakewell Customer Spend Intelligence & Revenue Prediction Platform
-- Schema: MySQL 8.x
-- Engine:    InnoDB
-- Charset:   utf8mb4
-- Collation: utf8mb4_unicode_ci
--
-- Usage:
--   mysql -u <user> -p < database/schema.sql
--
-- The Python application assumes this schema already exists and performs
-- only INSERT, UPDATE, SELECT, and DELETE operations.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- Database
-- ---------------------------------------------------------------------------
CREATE DATABASE IF NOT EXISTS bakewell_spend
    CHARACTER SET  utf8mb4
    COLLATE        utf8mb4_unicode_ci;

USE bakewell_spend;

-- ---------------------------------------------------------------------------
-- Disable foreign key checks during schema setup (re-enabled at the end)
-- ---------------------------------------------------------------------------
SET FOREIGN_KEY_CHECKS = 0;


-- =============================================================================
-- 1. customers
-- =============================================================================
CREATE TABLE IF NOT EXISTS customers (
    id                   BIGINT UNSIGNED   NOT NULL AUTO_INCREMENT,
    external_id          VARCHAR(64)       NULL     COMMENT 'Optional CRM / ERP identifier for cross-system joins',
    email                VARCHAR(255)      NOT NULL,
    first_name           VARCHAR(100)      NULL,
    last_name            VARCHAR(100)      NULL,
    date_of_birth        DATE              NULL,
    acquisition_channel  VARCHAR(50)       NOT NULL DEFAULT 'other'
                             COMMENT 'Marketing channel: organic|paid_search|social|referral|email|direct|other',
    status               VARCHAR(20)       NOT NULL DEFAULT 'active'
                             COMMENT 'Lifecycle state: active|churned|suspended|prospect',
    country_code         VARCHAR(3)        NULL     COMMENT 'ISO 3166-1 alpha-2 or alpha-3',
    is_email_verified    TINYINT(1)        NOT NULL DEFAULT 0,
    notes                TEXT              NULL,
    created_at           DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    updated_at           DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
                             ON UPDATE CURRENT_TIMESTAMP(6),

    CONSTRAINT pk_customers PRIMARY KEY (id),
    CONSTRAINT uq_customers_email      UNIQUE (email),
    CONSTRAINT uq_customers_external_id UNIQUE (external_id)
)
ENGINE  = InnoDB
DEFAULT CHARSET  = utf8mb4
COLLATE          = utf8mb4_unicode_ci
COMMENT          = 'Core customer identity records';

CREATE INDEX ix_customers_status          ON customers (status);
CREATE INDEX ix_customers_status_channel  ON customers (status, acquisition_channel);
CREATE INDEX ix_customers_created_at      ON customers (created_at);


-- =============================================================================
-- 2. products
-- =============================================================================
CREATE TABLE IF NOT EXISTS products (
    id               BIGINT UNSIGNED   NOT NULL AUTO_INCREMENT,
    sku              VARCHAR(100)      NOT NULL COMMENT 'Stock Keeping Unit — unique product code',
    name             VARCHAR(255)      NOT NULL,
    category         VARCHAR(100)      NULL,
    subcategory      VARCHAR(100)      NULL,
    unit_price       DECIMAL(12, 2)    NOT NULL DEFAULT 0.00,
    currency         VARCHAR(3)        NOT NULL DEFAULT 'GBP',
    is_active        TINYINT(1)        NOT NULL DEFAULT 1,
    description      TEXT              NULL,
    created_at       DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    updated_at       DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
                         ON UPDATE CURRENT_TIMESTAMP(6),

    CONSTRAINT pk_products  PRIMARY KEY (id),
    CONSTRAINT uq_products_sku UNIQUE (sku)
)
ENGINE  = InnoDB
DEFAULT CHARSET  = utf8mb4
COLLATE          = utf8mb4_unicode_ci
COMMENT          = 'Product catalogue';

CREATE INDEX ix_products_category     ON products (category);
CREATE INDEX ix_products_is_active    ON products (is_active);
CREATE INDEX ix_products_unit_price   ON products (unit_price);


-- =============================================================================
-- 3. transactions
-- =============================================================================
CREATE TABLE IF NOT EXISTS transactions (
    id                BIGINT UNSIGNED   NOT NULL AUTO_INCREMENT,
    customer_id       BIGINT UNSIGNED   NOT NULL,
    product_id        BIGINT UNSIGNED   NULL     COMMENT 'NULL if product was deleted',
    external_ref      VARCHAR(128)      NULL     COMMENT 'Order ID or receipt from source system',
    transaction_date  DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
                          COMMENT 'Business-event timestamp (not DB-insert time)',
    amount            DECIMAL(12, 2)    NOT NULL COMMENT 'Gross transaction value',
    discount_amount   DECIMAL(12, 2)    NOT NULL DEFAULT 0.00,
    currency          VARCHAR(3)        NOT NULL DEFAULT 'GBP',
    quantity          SMALLINT UNSIGNED NOT NULL DEFAULT 1,
    status            VARCHAR(20)       NOT NULL DEFAULT 'completed'
                          COMMENT 'completed|refunded|pending|cancelled',
    channel           VARCHAR(50)       NULL     COMMENT 'online|in-store|marketplace|etc.',
    notes             TEXT              NULL,
    created_at        DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    updated_at        DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
                          ON UPDATE CURRENT_TIMESTAMP(6),

    CONSTRAINT pk_transactions          PRIMARY KEY (id),
    CONSTRAINT uq_transactions_ext_ref  UNIQUE      (external_ref),
    CONSTRAINT fk_transactions_customer FOREIGN KEY (customer_id)
        REFERENCES customers (id) ON DELETE CASCADE  ON UPDATE CASCADE,
    CONSTRAINT fk_transactions_product  FOREIGN KEY (product_id)
        REFERENCES products  (id) ON DELETE SET NULL ON UPDATE CASCADE
)
ENGINE  = InnoDB
DEFAULT CHARSET  = utf8mb4
COLLATE          = utf8mb4_unicode_ci
COMMENT          = 'Immutable purchase event ledger';

CREATE INDEX ix_transactions_customer_id       ON transactions (customer_id);
CREATE INDEX ix_transactions_product_id        ON transactions (product_id);
CREATE INDEX ix_transactions_transaction_date  ON transactions (transaction_date);
CREATE INDEX ix_transactions_status            ON transactions (status);
CREATE INDEX ix_transactions_customer_date     ON transactions (customer_id, transaction_date);
CREATE INDEX ix_transactions_date_status       ON transactions (transaction_date, status);


-- =============================================================================
-- 4. monthly_spend
--    Pre-aggregated monthly spend per customer — refreshed by scheduled job
-- =============================================================================
CREATE TABLE IF NOT EXISTS monthly_spend (
    id                   BIGINT UNSIGNED   NOT NULL AUTO_INCREMENT,
    customer_id          BIGINT UNSIGNED   NOT NULL,
    year                 SMALLINT UNSIGNED NOT NULL COMMENT 'Calendar year, e.g. 2024',
    month                TINYINT UNSIGNED  NOT NULL COMMENT 'Calendar month 1–12',
    total_transactions   INT UNSIGNED      NOT NULL DEFAULT 0,
    total_spend          DECIMAL(14, 2)    NOT NULL DEFAULT 0.00,
    total_discount       DECIMAL(14, 2)    NOT NULL DEFAULT 0.00,
    net_spend            DECIMAL(14, 2)    NOT NULL DEFAULT 0.00
                             COMMENT 'total_spend - total_discount',
    avg_order_value      DECIMAL(12, 2)    NULL,
    unique_products      INT UNSIGNED      NOT NULL DEFAULT 0,
    primary_channel      VARCHAR(50)       NULL     COMMENT 'Most-used channel in this month',
    calculated_at        DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
                             COMMENT 'Timestamp of last aggregation run',
    created_at           DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    updated_at           DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
                             ON UPDATE CURRENT_TIMESTAMP(6),

    CONSTRAINT pk_monthly_spend                PRIMARY KEY (id),
    CONSTRAINT uq_monthly_spend_customer_month UNIQUE      (customer_id, year, month),
    CONSTRAINT fk_monthly_spend_customer       FOREIGN KEY (customer_id)
        REFERENCES customers (id) ON DELETE CASCADE ON UPDATE CASCADE
)
ENGINE  = InnoDB
DEFAULT CHARSET  = utf8mb4
COLLATE          = utf8mb4_unicode_ci
COMMENT          = 'Pre-aggregated monthly spend summary per customer';

CREATE INDEX ix_monthly_spend_year_month  ON monthly_spend (year, month);
CREATE INDEX ix_monthly_spend_net_spend   ON monthly_spend (net_spend);


-- =============================================================================
-- 5. customer_features
--    Derived ML feature vectors — refreshed prior to each model training run
-- =============================================================================
CREATE TABLE IF NOT EXISTS customer_features (
    id                          BIGINT UNSIGNED   NOT NULL AUTO_INCREMENT,
    customer_id                 BIGINT UNSIGNED   NOT NULL,
    feature_date                DATE              NOT NULL
                                    COMMENT 'Observation date (as-of date for the feature vector)',
    recency_days                INT               NULL COMMENT 'Days since last completed transaction',
    frequency_30d               INT UNSIGNED      NULL COMMENT 'Transactions in last 30 days',
    frequency_90d               INT UNSIGNED      NULL COMMENT 'Transactions in last 90 days',
    frequency_365d              INT UNSIGNED      NULL COMMENT 'Transactions in last 365 days',
    total_spend_30d             DECIMAL(14, 2)    NULL,
    total_spend_90d             DECIMAL(14, 2)    NULL,
    total_spend_365d            DECIMAL(14, 2)    NULL,
    avg_order_value_90d         DECIMAL(12, 2)    NULL,
    spend_per_day_365d          DECIMAL(10, 4)    NULL,
    unique_categories_90d       INT UNSIGNED      NULL,
    discount_utilisation_rate   DECIMAL(6, 4)     NULL COMMENT 'Proportion of transactions with a discount',
    tenure_days                 INT               NULL COMMENT 'Days from first to last purchase',
    aov_vs_median_ratio         DECIMAL(8, 4)     NULL,
    spend_percentile            DECIMAL(6, 4)     NULL COMMENT '0–1 percentile rank within cohort',
    rfm_recency_score           TINYINT UNSIGNED  NULL COMMENT 'RFM Recency quartile 1–4',
    rfm_frequency_score         TINYINT UNSIGNED  NULL COMMENT 'RFM Frequency quartile 1–4',
    rfm_monetary_score          TINYINT UNSIGNED  NULL COMMENT 'RFM Monetary quartile 1–4',
    created_at                  DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    updated_at                  DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
                                    ON UPDATE CURRENT_TIMESTAMP(6),

    CONSTRAINT pk_customer_features                   PRIMARY KEY (id),
    CONSTRAINT uq_customer_features_customer_date     UNIQUE      (customer_id, feature_date),
    CONSTRAINT fk_customer_features_customer          FOREIGN KEY (customer_id)
        REFERENCES customers (id) ON DELETE CASCADE ON UPDATE CASCADE
)
ENGINE  = InnoDB
DEFAULT CHARSET  = utf8mb4
COLLATE          = utf8mb4_unicode_ci
COMMENT          = 'Derived ML feature vectors per customer per observation date';

CREATE INDEX ix_customer_features_feature_date  ON customer_features (feature_date);
CREATE INDEX ix_customer_features_recency        ON customer_features (recency_days);
CREATE INDEX ix_customer_features_spend_365d     ON customer_features (total_spend_365d);


-- =============================================================================
-- 6. training_metrics
--    Records metadata and metrics for each model training run
-- =============================================================================
CREATE TABLE IF NOT EXISTS training_metrics (
    id                  BIGINT UNSIGNED   NOT NULL AUTO_INCREMENT,
    run_id              VARCHAR(64)       NOT NULL COMMENT 'Unique run identifier (ISO-8601 timestamp)',
    model_name          VARCHAR(100)      NOT NULL,
    model_version       VARCHAR(50)       NOT NULL DEFAULT '0.1.0',
    algorithm           VARCHAR(50)       NOT NULL
                            COMMENT 'xgboost|lightgbm|catboost|sklearn_pipeline|etc.',
    task_type           VARCHAR(20)       NOT NULL
                            COMMENT 'regression|binary_classification|multiclass',
    train_start_date    DATE              NULL     COMMENT 'Earliest transaction date in training set',
    train_end_date      DATE              NULL     COMMENT 'Latest transaction date in training set',
    n_train_samples     INT UNSIGNED      NULL,
    n_val_samples       INT UNSIGNED      NULL,
    n_features          SMALLINT UNSIGNED NULL,
    -- Regression metrics
    rmse_train          DECIMAL(12, 6)    NULL,
    rmse_val            DECIMAL(12, 6)    NULL,
    mae_train           DECIMAL(12, 6)    NULL,
    mae_val             DECIMAL(12, 6)    NULL,
    r2_train            DECIMAL(8, 6)     NULL,
    r2_val              DECIMAL(8, 6)     NULL,
    -- Classification metrics
    accuracy_val        DECIMAL(8, 6)     NULL,
    f1_macro_val        DECIMAL(8, 6)     NULL,
    roc_auc_val         DECIMAL(8, 6)     NULL,
    -- Hyper-parameters stored as JSON
    hyperparameters     JSON              NULL,
    artefact_path       VARCHAR(512)      NULL     COMMENT 'Path to serialised model file',
    training_duration_s DECIMAL(10, 2)   NULL     COMMENT 'Wall-clock training time in seconds',
    notes               TEXT              NULL,
    created_at          DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6),

    CONSTRAINT pk_training_metrics      PRIMARY KEY (id),
    CONSTRAINT uq_training_metrics_run  UNIQUE      (run_id)
)
ENGINE  = InnoDB
DEFAULT CHARSET  = utf8mb4
COLLATE          = utf8mb4_unicode_ci
COMMENT          = 'Model training run metadata and evaluation metrics';

CREATE INDEX ix_training_metrics_model_name  ON training_metrics (model_name);
CREATE INDEX ix_training_metrics_created_at  ON training_metrics (created_at);
CREATE INDEX ix_training_metrics_rmse_val    ON training_metrics (rmse_val);


-- =============================================================================
-- 7. evaluation_results
--    Per-customer or per-segment model evaluation outputs
-- =============================================================================
CREATE TABLE IF NOT EXISTS evaluation_results (
    id              BIGINT UNSIGNED   NOT NULL AUTO_INCREMENT,
    run_id          VARCHAR(64)       NOT NULL COMMENT 'FK to training_metrics.run_id',
    customer_id     BIGINT UNSIGNED   NULL     COMMENT 'NULL for aggregate / cohort rows',
    segment_label   VARCHAR(100)      NULL     COMMENT 'Cohort / segment this row represents',
    evaluation_date DATE              NOT NULL,
    y_true          DECIMAL(14, 4)    NULL     COMMENT 'Actual target value',
    y_pred          DECIMAL(14, 4)    NULL     COMMENT 'Predicted target value',
    y_prob          DECIMAL(8, 6)     NULL     COMMENT 'Predicted probability (classification)',
    abs_error       DECIMAL(14, 4)    NULL     COMMENT 'ABS(y_true - y_pred)',
    pct_error       DECIMAL(8, 4)     NULL     COMMENT 'Percentage error',
    created_at      DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6),

    CONSTRAINT pk_evaluation_results        PRIMARY KEY (id),
    CONSTRAINT fk_eval_results_run          FOREIGN KEY (run_id)
        REFERENCES training_metrics (run_id) ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT fk_eval_results_customer     FOREIGN KEY (customer_id)
        REFERENCES customers (id)           ON DELETE SET NULL ON UPDATE CASCADE
)
ENGINE  = InnoDB
DEFAULT CHARSET  = utf8mb4
COLLATE          = utf8mb4_unicode_ci
COMMENT          = 'Per-customer or per-segment model evaluation outputs';

CREATE INDEX ix_eval_results_run_id          ON evaluation_results (run_id);
CREATE INDEX ix_eval_results_customer_id     ON evaluation_results (customer_id);
CREATE INDEX ix_eval_results_evaluation_date ON evaluation_results (evaluation_date);
CREATE INDEX ix_eval_results_run_date        ON evaluation_results (run_id, evaluation_date);


-- =============================================================================
-- 8. monthly_predictions
--    Forward-looking revenue / spend predictions per customer per month
-- =============================================================================
CREATE TABLE IF NOT EXISTS monthly_predictions (
    id                  BIGINT UNSIGNED   NOT NULL AUTO_INCREMENT,
    customer_id         BIGINT UNSIGNED   NOT NULL,
    run_id              VARCHAR(64)       NOT NULL COMMENT 'Training run that produced this prediction',
    prediction_year     SMALLINT UNSIGNED NOT NULL,
    prediction_month    TINYINT UNSIGNED  NOT NULL COMMENT '1–12',
    predicted_spend     DECIMAL(12, 2)    NOT NULL COMMENT 'Predicted net spend for the month',
    prediction_lower    DECIMAL(12, 2)    NULL     COMMENT 'Lower bound of prediction interval',
    prediction_upper    DECIMAL(12, 2)    NULL     COMMENT 'Upper bound of prediction interval',
    confidence          DECIMAL(6, 4)     NULL     COMMENT 'Model confidence / probability score',
    predicted_at        DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    created_at          DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    updated_at          DATETIME(6)       NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
                            ON UPDATE CURRENT_TIMESTAMP(6),

    CONSTRAINT pk_monthly_predictions             PRIMARY KEY (id),
    CONSTRAINT uq_monthly_pred_customer_run_month UNIQUE      (customer_id, run_id, prediction_year, prediction_month),
    CONSTRAINT fk_monthly_pred_customer           FOREIGN KEY (customer_id)
        REFERENCES customers        (id)     ON DELETE CASCADE ON UPDATE CASCADE,
    CONSTRAINT fk_monthly_pred_run                FOREIGN KEY (run_id)
        REFERENCES training_metrics (run_id) ON DELETE CASCADE ON UPDATE CASCADE
)
ENGINE  = InnoDB
DEFAULT CHARSET  = utf8mb4
COLLATE          = utf8mb4_unicode_ci
COMMENT          = 'Per-customer forward-looking revenue predictions';

CREATE INDEX ix_monthly_pred_customer_id     ON monthly_predictions (customer_id);
CREATE INDEX ix_monthly_pred_year_month      ON monthly_predictions (prediction_year, prediction_month);
CREATE INDEX ix_monthly_pred_run_id          ON monthly_predictions (run_id);
CREATE INDEX ix_monthly_pred_predicted_spend ON monthly_predictions (predicted_spend);


-- ---------------------------------------------------------------------------
-- Re-enable foreign key checks
-- ---------------------------------------------------------------------------
SET FOREIGN_KEY_CHECKS = 1;

-- =============================================================================
-- End of schema
-- =============================================================================

-- =============================================================================
-- Phase 6: Hyperparameter Optimisation Results
-- Added: 2026-06-27
-- One row per Optuna study (best result per model per tuning run).
-- =============================================================================

SET FOREIGN_KEY_CHECKS = 0;

CREATE TABLE IF NOT EXISTS tuning_results (
    id                   INT UNSIGNED      AUTO_INCREMENT,
    study_name           VARCHAR(255)      NOT NULL   COMMENT 'Optuna study name (unique per run)',
    model_name           VARCHAR(100)      NOT NULL   COMMENT 'e.g. RandomForest, XGBoost',
    model_version        VARCHAR(20)       NOT NULL   DEFAULT '0.1.0',
    n_trials             INT UNSIGNED      NOT NULL   COMMENT 'Total Optuna trials completed',
    best_trial_number    INT UNSIGNED      NOT NULL   COMMENT 'Optuna index of winning trial',
    cv_rmse              DECIMAL(12, 6)    NOT NULL   COMMENT 'Best cross-validated RMSE',
    cv_mae               DECIMAL(12, 6)               COMMENT 'CV MAE of best trial',
    cv_r2                DECIMAL(12, 6)               COMMENT 'CV R2 of best trial',
    hyperparameters      JSON              NOT NULL   COMMENT 'Best hyperparameter dict',
    mlflow_run_id        VARCHAR(255)                 COMMENT 'MLflow parent run ID for this study',
    mlflow_experiment_id VARCHAR(255)                 COMMENT 'MLflow experiment ID',
    dataset_version      VARCHAR(50)                  COMMENT 'DatasetMeta.version hash',
    feature_count        INT UNSIGNED                 COMMENT 'Number of input features',
    training_duration_s  DECIMAL(10, 2)               COMMENT 'Seconds for the full study',
    notes                JSON                         COMMENT 'Additional metadata',
    created_at           TIMESTAMP         NOT NULL   DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT pk_tuning_results     PRIMARY KEY  (id),
    CONSTRAINT uq_tuning_study_name  UNIQUE       (study_name)
)
ENGINE  = InnoDB
DEFAULT CHARSET  = utf8mb4
COLLATE          = utf8mb4_unicode_ci
COMMENT          = 'Best hyperparameters per Optuna tuning study (Phase 6)';

CREATE INDEX ix_tuning_model_name  ON tuning_results (model_name);
CREATE INDEX ix_tuning_created_at  ON tuning_results (created_at);

SET FOREIGN_KEY_CHECKS = 1;

-- =============================================================================
-- Phase 7: Model Evaluation Results
-- Added: 2026-06-27
-- One row per model per evaluation run (split = test | train).
-- =============================================================================

SET FOREIGN_KEY_CHECKS = 0;

CREATE TABLE IF NOT EXISTS model_evaluations (
    id                   INT UNSIGNED      AUTO_INCREMENT,
    eval_run_id          VARCHAR(255)      NOT NULL   COMMENT 'ISO-timestamp eval session id',
    training_run_id      VARCHAR(255)                 COMMENT 'FK to training_metrics.run_id',
    model_name           VARCHAR(100)      NOT NULL,
    algorithm            VARCHAR(100),
    split                VARCHAR(20)       NOT NULL   COMMENT 'test | train',
    rmse                 DECIMAL(15, 6),
    mae                  DECIMAL(15, 6),
    mape                 DECIMAL(12, 4)               COMMENT 'Mean Absolute Percentage Error (%)',
    r2                   DECIMAL(12, 6),
    n_samples            INT UNSIGNED,
    dataset_version      VARCHAR(50),
    mlflow_run_id        VARCHAR(255),
    mlflow_experiment_id VARCHAR(255),
    notes                JSON,
    created_at           TIMESTAMP         NOT NULL   DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT pk_model_evaluations         PRIMARY KEY (id),
    CONSTRAINT uq_eval_run_model_split      UNIQUE      (eval_run_id, model_name, split)
)
ENGINE  = InnoDB
DEFAULT CHARSET  = utf8mb4
COLLATE          = utf8mb4_unicode_ci
COMMENT          = 'Per-model evaluation metrics per session (Phase 7)';

CREATE INDEX ix_model_eval_model_name   ON model_evaluations (model_name);
CREATE INDEX ix_model_eval_created_at   ON model_evaluations (created_at);
CREATE INDEX ix_model_eval_rmse         ON model_evaluations (rmse);
CREATE INDEX ix_model_eval_training_run ON model_evaluations (training_run_id);

SET FOREIGN_KEY_CHECKS = 1;
