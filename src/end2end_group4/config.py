"""Shared project paths, column schema, and reproducibility settings.

모든 스크립트·노트북은 경로와 컬럼명을 직접 정의하지 않고 이 모듈만 참조합니다.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --- 데이터 ---
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "adult.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "adult_cleaned_dropna.csv"
REMOVED_ROWS_PATH = PROCESSED_DATA_DIR / "adult_removed_rows.csv"

# --- 모델 ---
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "model_catboost.joblib"
RUN_PARAM_SEARCH = False
MODEL_BEST_PARAMS_PATH = MODEL_DIR / "model_catboost_params.json"

# --- 리포트 산출물 ---
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORT_DIR / "figures"
INTERACTIVE_DIR = REPORT_DIR / "interactive"
TABLES_DIR = REPORT_DIR / "tables"
LOGS_DIR = REPORT_DIR / "logs"

INCOME_CHART_PATH = FIGURES_DIR / "income_distribution.png"
CORRELATION_CHART_PATH = FIGURES_DIR / "correlation_heatmap.png"
MODEL_EVAL_CHART_PATH = FIGURES_DIR / "model_evaluation.png"
CATEGORICAL_INCOME_CHART_PATH = FIGURES_DIR / "categorical_income_rates.png"
NUMERIC_DISTRIBUTIONS_CHART_PATH = FIGURES_DIR / "numeric_distributions_by_income.png"
INTERACTIVE_CHART_PATH = INTERACTIVE_DIR / "hours_by_income.html"
OCCUPATION_INTERACTIVE_CHART_PATH = INTERACTIVE_DIR / "occupation_income_rate.html"

MISSING_SUMMARY_PATH = TABLES_DIR / "adult_missing_summary.csv"
MISSING_PATTERNS_PATH = TABLES_DIR / "adult_missing_patterns.csv"
MISSING_REPORT_PATH = REPORT_DIR / "adult_missing_report.txt"
MISSING_LOG_PATH = LOGS_DIR / "adult_missing_value.log"

EDA_SUMMARY_JSON_PATH = TABLES_DIR / "eda_summary.json"
STATISTICS_JSON_PATH = TABLES_DIR / "statistics_summary.json"
CATEGORICAL_ASSOCIATION_JSON_PATH = TABLES_DIR / "categorical_association.json"
MODEL_METRICS_JSON_PATH = TABLES_DIR / "model_metrics.json"
LOADER_COMPARISON_JSON_PATH = TABLES_DIR / "loader_comparison.json"
DATA_PREP_SUMMARY_JSON_PATH = TABLES_DIR / "data_preparation_summary.json"

REPORT_MD_PATH = PROJECT_ROOT / "report.md"

# --- 컬럼 스키마 ---
# adult.csv 원본 헤더 표기(점 표기)를 그대로 사용해 모든 모듈에서 동일한 이름을 참조합니다.
TARGET_COLUMN = "income"
MISSING_VALUE_COLUMNS = ["workclass", "occupation", "native.country"]
NUMERIC_COLUMNS = [
    "age",
    "fnlwgt",
    "education.num",
    "capital.gain",
    "capital.loss",
    "hours.per.week",
]
CATEGORICAL_COLUMNS = [
    "workclass",
    "education",
    "marital.status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native.country",
]

RANDOM_STATE = 42
