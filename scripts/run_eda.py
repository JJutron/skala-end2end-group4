"""정제된 Adult 데이터로 EDA 요약, 통계 검정, 시각화를 수행한다.

입력 파일:
    ``data/processed/adult_cleaned_dropna.csv``
    (결측 행 삭제가 끝난 정제 데이터 — 원본을 그대로 다시 읽지 않는다).
생성 파일:
    - ``reports/tables/eda_summary.json``
    - ``reports/tables/statistics_summary.json``
    - ``reports/tables/categorical_association.json``
    - ``reports/figures/income_distribution.png`` (Seaborn 정적 차트)
    - ``reports/figures/correlation_heatmap.png`` (Seaborn 정적 차트)
    - ``reports/figures/categorical_income_rates.png`` (Seaborn 정적 차트)
    - ``reports/figures/numeric_distributions_by_income.png`` (Seaborn 정적 차트)
    - ``reports/interactive/hours_by_income.html`` (Plotly 인터랙티브 차트)
    - ``reports/interactive/occupation_income_rate.html`` (Plotly 인터랙티브 차트)
실행 방법:
    저장소 루트에서 ``python scripts/run_eda.py``
    (먼저 ``python scripts/adult_missing_value_analysis.py``로 정제 데이터를 생성해야 한다.)
"""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from end2end_group4 import config  # noqa: E402
from end2end_group4.analysis import (  # noqa: E402
    create_categorical_association_summary,
    create_eda_summary,
    run_statistics,
)
from end2end_group4.visualization import (  # noqa: E402
    create_categorical_income_charts,
    create_numeric_distribution_charts,
    create_occupation_income_chart,
    create_visualizations,
)


def load_cleaned_data() -> pd.DataFrame:
    """결측 행 삭제가 끝난 정제 데이터를 읽는다."""
    if not config.CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"정제 데이터가 없습니다: {config.CLEANED_DATA_PATH}\n"
            "먼저 python scripts/adult_missing_value_analysis.py 를 실행하세요."
        )
    return pd.read_csv(config.CLEANED_DATA_PATH)


def main() -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_cleaned_data()
    print(f"정제 데이터 로드 완료: {df.shape[0]:,}행 × {df.shape[1]:,}열")

    eda_summary = create_eda_summary(df)
    config.EDA_SUMMARY_JSON_PATH.write_text(
        json.dumps(eda_summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"EDA 요약 저장: {config.EDA_SUMMARY_JSON_PATH.name}")

    statistics_summary = run_statistics(df)
    config.STATISTICS_JSON_PATH.write_text(
        json.dumps(statistics_summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"통계 검정 결과 저장: {config.STATISTICS_JSON_PATH.name}")
    print(f"t-test p-value: {statistics_summary['p_value_display']}")
    print(statistics_summary["interpretation"])

    categorical_association = create_categorical_association_summary(df)
    config.CATEGORICAL_ASSOCIATION_JSON_PATH.write_text(
        json.dumps(categorical_association, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"카이제곱 검정 결과 저장: {config.CATEGORICAL_ASSOCIATION_JSON_PATH.name}")
    top_associated = categorical_association["ranking_by_cramers_v"][0]
    print(
        f"소득과 가장 관련 깊은 범주형 변수: {top_associated['feature']}"
        f" (Cramér's V={top_associated['cramers_v']})"
    )

    create_visualizations(df)
    create_categorical_income_charts(df)
    create_numeric_distribution_charts(df)
    create_occupation_income_chart(df)
    print(
        f"Seaborn 정적 차트 저장: {config.INCOME_CHART_PATH.name}, "
        f"{config.CORRELATION_CHART_PATH.name}, "
        f"{config.CATEGORICAL_INCOME_CHART_PATH.name}, "
        f"{config.NUMERIC_DISTRIBUTIONS_CHART_PATH.name}"
    )
    print(
        f"Plotly 인터랙티브 차트 저장: {config.INTERACTIVE_CHART_PATH.name}, "
        f"{config.OCCUPATION_INTERACTIVE_CHART_PATH.name}"
    )


if __name__ == "__main__":
    main()
