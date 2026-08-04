# src/end2end_group4/reporting.py

"""파이프라인 각 단계의 산출물을 읽어 report.md 본문을 조립한다."""

import json
from pathlib import Path

import pandas as pd

from end2end_group4 import config


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"리포트에 필요한 산출물이 없습니다: {path}\n"
            "python main.py로 전체 파이프라인을 먼저 실행하세요."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(path: Path) -> str:
    return str(path.relative_to(config.PROJECT_ROOT))


def _dataframe_to_markdown(dataframe: pd.DataFrame) -> str:
    """tabulate 등 추가 의존성 없이 DataFrame을 GitHub 마크다운 표로 변환한다."""
    header = "| " + " | ".join(str(column) for column in dataframe.columns) + " |"
    separator = "| " + " | ".join("---" for _ in dataframe.columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in dataframe.itertuples(index=False)
    ]
    return "\n".join([header, separator, *rows])


def build_report_markdown() -> str:
    """reports/, data/ 아래 산출물을 모아 report.md 본문 문자열을 만든다."""

    raw_df = pd.read_csv(config.RAW_DATA_PATH, na_values="?")
    cleaned_df = pd.read_csv(config.CLEANED_DATA_PATH)
    missing_summary = pd.read_csv(config.MISSING_SUMMARY_PATH)
    missing_summary["missing_ratio"] = missing_summary["missing_ratio"].round(2)
    missing_only = missing_summary.loc[missing_summary["missing_count"] > 0]

    loader_comparison = _read_json(config.LOADER_COMPARISON_JSON_PATH)
    data_prep_summary = _read_json(config.DATA_PREP_SUMMARY_JSON_PATH)
    eda_summary = _read_json(config.EDA_SUMMARY_JSON_PATH)
    statistics_summary = _read_json(config.STATISTICS_JSON_PATH)
    model_metrics = _read_json(config.MODEL_METRICS_JSON_PATH)

    lines: list[str] = []

    lines += [
        "# SKALA Group 4 — Adult Census Income 분석 보고서",
        "",
        "이 보고서는 `python main.py` 실행 결과를 바탕으로 자동 생성되었습니다.",
        "",
        "## 1. 데이터 준비",
        "",
        f"- 원본 데이터: `{_relative(config.RAW_DATA_PATH)}`"
        f" — {raw_df.shape[0]:,}행 × {raw_df.shape[1]}열",
        f"- 정제 데이터: `{_relative(config.CLEANED_DATA_PATH)}`"
        f" — {cleaned_df.shape[0]:,}행 × {cleaned_df.shape[1]}열",
        "",
        "### Pandas vs Polars 로딩 비교",
        "",
        f"- 행 수 일치: pandas={loader_comparison['rows']['pandas']:,},"
        f" polars={loader_comparison['rows']['polars']:,}",
        f"- 결측치 총합 일치: pandas={loader_comparison['missing_values_total']['pandas']:,},"
        f" polars={loader_comparison['missing_values_total']['polars']:,}",
        f"- 중복 행 수 일치: pandas={loader_comparison['duplicate_rows']['pandas']:,},"
        f" polars={loader_comparison['duplicate_rows']['polars']:,}",
        f"- 로딩 시간(초): pandas={loader_comparison['load_seconds']['pandas']},"
        f" polars={loader_comparison['load_seconds']['polars']}",
        f"- 두 결과 일치 여부: {loader_comparison['results_match']}",
        "",
        "### 결측치·중복 행 처리 요약",
        "",
        f"- 원본: {data_prep_summary['raw_rows']:,}행",
        f"- 결측 행 제거: {data_prep_summary['missing_rows_removed']:,}행",
        f"- 완전 중복 행 제거: {data_prep_summary['duplicate_rows_removed']:,}행",
        f"- 최종 정제 데이터: {data_prep_summary['final_rows']:,}행",
        "",
        "### 컬럼별 결측치 요약",
        "",
        _dataframe_to_markdown(missing_only),
        "",
        "## 2. 시각화",
        "",
        f"![Income Class Distribution]({_relative(config.INCOME_CHART_PATH)})",
        "",
        f"![Correlation Heatmap]({_relative(config.CORRELATION_CHART_PATH)})",
        "",
        f"- 인터랙티브 차트(Plotly): `{_relative(config.INTERACTIVE_CHART_PATH)}`"
        " 파일을 브라우저로 열어 확인합니다.",
        "",
        "## 3. 통계 분석",
        "",
        f"- 데이터 크기: {eda_summary['rows']:,}행 × {eda_summary['columns']}열",
        f"- 소득 등급 비율: {eda_summary['income_ratio']}",
        "",
        f"**{statistics_summary['test']}** (변수: `{statistics_summary['variable']}`)",
        "",
        f"- <=50K 그룹 평균: {statistics_summary['low_income_mean']}"
        f" (n={statistics_summary['low_income_count']:,})",
        f"- >50K 그룹 평균: {statistics_summary['high_income_mean']}"
        f" (n={statistics_summary['high_income_count']:,})",
        f"- t-statistic: {statistics_summary['t_statistic']},"
        f" p-value: {statistics_summary['p_value_display']}",
        f"- 해석: {statistics_summary['interpretation']}",
        "",
        "## 4. ML Pipeline 결과",
        "",
        f"- 모델: {model_metrics['model']}",
        f"- 학습/테스트 데이터: {model_metrics['train_rows']:,} / {model_metrics['test_rows']:,}행",
        f"- 정확도(Accuracy): {model_metrics['accuracy']}",
        f"- F1-score: {model_metrics['f1_score']}",
        f"- ROC-AUC: {model_metrics['roc_auc']}",
        f"- 저장된 모델(Pipeline): `{model_metrics['model_path']}`",
        "",
        f"![Model Evaluation]({_relative(config.MODEL_EVAL_CHART_PATH)})",
        "",
        "## 5. 한계 및 참고",
        "",
        "- 결측 행 삭제 방식은 약 7% 데이터를 제거하므로 특정 집단이 과대/과소 대표될 수 있습니다."
        f" 자세한 내용은 `{_relative(config.MISSING_REPORT_PATH)}`를 참고합니다.",
        "- 통계 검정에서의 유의한 차이는 인과관계를 의미하지 않습니다.",
        "- 본 보고서는 `scripts/generate_report.py`로 재생성할 수 있으며,"
        " 수치는 마지막 파이프라인 실행 시점 기준입니다.",
        "",
    ]

    return "\n".join(lines)
