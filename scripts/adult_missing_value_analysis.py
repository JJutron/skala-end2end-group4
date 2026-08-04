"""Adult Census Income 데이터의 결측치·중복 행을 분석하고 처리한다.

프로그램 목적:
    Adult 데이터의 결측 현황과 소득 분포의 관계를 살펴보고 세 가지 처리
    방법을 비교한 뒤, EDA 및 모델링에 적합한 전처리 예시를 제공한다.
입력 파일:
    ``data/raw/adult.csv`` (32,561행, 15열).
결측치 표기:
    Adult 데이터는 일반적인 NaN 대신 문자열 ``"?"``를 사용하므로 이를
    읽은 직후 ``np.nan``으로 변환한다.
처리 방법:
    1) 하나 이상의 결측치가 있는 행을 제거하고, 제거된 행을 별도 표로 저장한다.
    2) 결측 제거가 끝난 데이터에서 완전 중복 행을 추가로 제거한다
       (원본에 24건의 완전 중복 행이 존재함을 확인함).
최종 권장 방식:
    팀에서 합의한 결측 행 삭제 방식을 사용한다. 삭제 대상을 별도 CSV로 남겨
    데이터 손실 범위와 제거된 집단을 추적할 수 있게 한다. 중복 행은 정보 손실이
    없으므로 결측 처리 이후 조건 없이 제거한다.
생성 파일:
    정제 데이터는 ``data/processed/``, 표·보고서·로그는 ``reports/`` 아래에
    역할에 맞게 저장한다.
실행 방법:
    저장소 루트에서 ``python scripts/adult_missing_value_analysis.py``
변경 이력:
    2026-08-04: 최초 작성.
    2026-08-04: 결측 처리 이후 중복 행 제거 단계와 요약 JSON 저장을 추가.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from end2end_group4 import config  # noqa: E402

INPUT_PATH = config.RAW_DATA_PATH
PROCESSED_DIR = config.PROCESSED_DATA_DIR
REPORT_DIR = config.REPORT_DIR
TABLE_DIR = config.TABLES_DIR
LOG_DIR = config.LOGS_DIR

SUMMARY_PATH = config.MISSING_SUMMARY_PATH
PATTERNS_PATH = config.MISSING_PATTERNS_PATH
REMOVED_ROWS_PATH = config.REMOVED_ROWS_PATH
CLEANED_PATH = config.CLEANED_DATA_PATH
REPORT_PATH = config.MISSING_REPORT_PATH
LOG_PATH = config.MISSING_LOG_PATH

MISSING_COLUMNS = config.MISSING_VALUE_COLUMNS
FLAG_NAMES = {
    "workclass": "workclass_missing",
    "occupation": "occupation_missing",
    "native.country": "native_country_missing",
}
EXPECTED_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education.num",
    "marital.status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital.gain",
    "capital.loss",
    "hours.per.week",
    "native.country",
    "income",
]

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    """콘솔과 파일에 분석 과정이 기록되도록 로깅을 설정한다.

    Returns:
        None.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def load_adult_data(file_path: Path) -> pd.DataFrame:
    """CSV를 읽고 문자열을 정리한 뒤 ``?``를 실제 결측값으로 바꾼다.

    Args:
        file_path: 읽을 Adult CSV 파일 경로.

    Returns:
        공백 정리와 결측값 변환을 마친 DataFrame.

    Raises:
        FileNotFoundError: 입력 파일이 없을 때.
        PermissionError: 입력 파일을 읽을 권한이 없을 때.
        UnicodeDecodeError: UTF-8로 해석할 수 없을 때.
        pandas.errors.ParserError: CSV 구조를 파싱할 수 없을 때.
    """
    if not file_path.exists():
        error = FileNotFoundError(f"입력 파일이 없습니다: {file_path}")
        logger.error("%s", error)
        raise error

    try:
        df = pd.read_csv(file_path, encoding="utf-8")
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, pd.errors.ParserError) as error:
        logger.error("adult.csv 로딩 실패: %s", error)
        raise

    string_columns = df.select_dtypes(include=["object", "string"]).columns
    df[string_columns] = df[string_columns].apply(lambda column: column.str.strip())

    # 문자열 "?"는 분석 함수가 인식하지 못하므로 실제 NaN으로 통일한다.
    df.replace("?", np.nan, inplace=True)

    print(f"원본 데이터 크기: {df.shape[0]:,}행 × {df.shape[1]:,}열")
    print(f"컬럼명: {df.columns.tolist()}")
    print("자료형:")
    print(df.dtypes.to_string())
    logger.info("데이터 로딩 완료: shape=%s", df.shape)

    assert df.shape == (32561, 15), f"예상 shape와 다릅니다: {df.shape}"
    assert df.columns.tolist() == EXPECTED_COLUMNS, "예상 컬럼 구조와 다릅니다."
    assert not df.eq("?").any().any(), '문자열 "?"가 남아 있습니다.'
    return df


def create_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """컬럼별 결측치 개수, 비율, 자료형, 고유값 수를 계산한다.

    Args:
        df: 결측값 변환을 마친 원본 DataFrame.

    Returns:
        결측치가 많은 컬럼부터 정렬한 요약 DataFrame.
    """
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": [df[column].isna().sum() for column in df.columns],
            "missing_ratio": [df[column].isna().mean() * 100 for column in df.columns],
            "dtype": [str(df[column].dtype) for column in df.columns],
            "unique_count": [df[column].nunique(dropna=True) for column in df.columns],
        }
    ).sort_values(["missing_count", "column"], ascending=[False, True], ignore_index=True)

    assert df["workclass"].isna().sum() == 1836
    assert df["occupation"].isna().sum() == 1843
    assert df["native.country"].isna().sum() == 583

    print("\n[전체 컬럼 결측치 요약]")
    print(summary.to_string(index=False, formatters={"missing_ratio": "{:.4f}".format}))
    print("\n[결측치가 있는 컬럼]")
    print(
        summary.loc[summary["missing_count"] > 0].to_string(
            index=False, formatters={"missing_ratio": "{:.4f}".format}
        )
    )
    summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    logger.info("결측치 요약 저장: %s", SUMMARY_PATH.name)
    return summary


def analyze_missing_patterns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """행 단위 결측 조합과 workclass-occupation 결측 관계를 분석한다.

    Args:
        df: 결측값 변환을 마친 원본 DataFrame.

    Returns:
        결측 조합별 행 수 DataFrame과 행 단위 핵심 통계 딕셔너리.
    """
    missing_flags = df[MISSING_COLUMNS].isna()
    renamed_flags = missing_flags.rename(columns=FLAG_NAMES)
    pattern_table = (
        renamed_flags.value_counts(sort=True)
        .rename("row_count")
        .reset_index()
    )
    missing_rows = int(missing_flags.any(axis=1).sum())
    complete_rows = int((~missing_flags.any(axis=1)).sum())
    missing_ratio = missing_rows / len(df) * 100

    assert missing_rows == 2399
    assert complete_rows == 30162

    print("\n[행 단위 결측 패턴]")
    print(pattern_table.to_string(index=False))
    print(f"하나 이상의 결측 행: {missing_rows:,}건 ({missing_ratio:.2f}%)")
    print(f"결측치가 없는 완전한 행: {complete_rows:,}건")

    cross_table = pd.crosstab(
        missing_flags["workclass"],
        missing_flags["occupation"],
        rownames=["workclass_missing"],
        colnames=["occupation_missing"],
        margins=True,
    )
    print("\n[workclass와 occupation 결측 여부 교차표]")
    print(cross_table.to_string())

    workclass_missing_and_occupation_present = int(
        (missing_flags["workclass"] & ~missing_flags["occupation"]).sum()
    )
    occupation_only = int(
        (~missing_flags["workclass"] & missing_flags["occupation"]).sum()
    )
    assert workclass_missing_and_occupation_present == 0
    assert occupation_only == 7
    fact = (
        "workclass가 결측인 1,836행은 모두 occupation도 결측이며, "
        "occupation만 단독 결측인 행은 7개입니다."
    )
    print(fact)

    pattern_table.to_csv(PATTERNS_PATH, index=False, encoding="utf-8-sig")
    stats = {
        "missing_rows": missing_rows,
        "missing_ratio": missing_ratio,
        "complete_rows": complete_rows,
        "occupation_only_rows": occupation_only,
    }
    logger.info("결측 패턴 통계: %s", json.dumps(stats, ensure_ascii=False))
    return pattern_table, stats


def income_ratios(df: pd.DataFrame) -> tuple[float, float]:
    """DataFrame에서 두 income 범주의 비율을 계산한다.

    Args:
        df: income 컬럼이 있는 DataFrame.

    Returns:
        ``(<=50K 비율, >50K 비율)`` 퍼센트 튜플.
    """
    ratios = df["income"].value_counts(normalize=True)
    return float(ratios.get("<=50K", 0) * 100), float(ratios.get(">50K", 0) * 100)


def analyze_missingness_by_income(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """각 컬럼의 결측 여부에 따른 income 구성비를 탐색한다.

    Args:
        df: 결측값 변환을 마친 원본 DataFrame.

    Returns:
        결측 대상 컬럼 이름을 키로 하는 income 비율 교차표 딕셔너리.
    """
    overall = df["income"].value_counts(normalize=True).mul(100)
    print("\n[전체 income 비율]")
    print(overall.to_string(float_format=lambda value: f"{value:.2f}%"))

    results = {}
    for column in MISSING_COLUMNS:
        table = pd.crosstab(
            df[column].isna(), df["income"], normalize="index"
        ).mul(100).reindex(index=[False, True], fill_value=0)
        table.index = ["비결측 행", "결측 행"]
        results[column] = table
        print(f"\n[{column} 결측 여부별 income 비율]")
        print(table.to_string(float_format=lambda value: f"{value:.2f}%"))

    print(
        "\n이 차이는 결측이 완전히 무작위가 아닐 가능성을 살펴보는 탐색 결과이며, "
        "결측이 소득 차이의 원인임을 뜻하지 않습니다."
    )
    return results


def create_dropna_version(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """결측 행을 제거하고 제거 대상을 확인하기 쉬운 표로 만든다.

    Args:
        df: 결측값 변환을 마친 원본 DataFrame.

    Returns:
        결측 행을 제거한 DataFrame과 제거된 행 상세표의 튜플.
    """
    # 원본을 보존하고 이후 전략 간 결과가 서로 영향을 주지 않게 복사한다.
    missing_mask = df[MISSING_COLUMNS].isna().any(axis=1)
    drop_df = df.loc[~missing_mask].copy()
    removed_df = df.loc[missing_mask].copy()

    # 원본 행 번호와 결측 사유를 함께 남겨 어떤 행이 왜 제거됐는지 추적한다.
    removed_df.insert(0, "original_row_index", removed_df.index)
    removed_df.insert(
        1,
        "missing_columns",
        df.loc[missing_mask, MISSING_COLUMNS]
        .isna()
        .apply(lambda row: ", ".join(row.index[row]), axis=1),
    )
    removed_df.insert(
        2,
        "missing_count",
        df.loc[missing_mask, MISSING_COLUMNS].isna().sum(axis=1).astype("int8"),
    )
    for position, column in enumerate(MISSING_COLUMNS, start=3):
        removed_df.insert(
            position,
            FLAG_NAMES[column],
            df.loc[missing_mask, column].isna().astype("int8"),
        )
    removed_rows = len(df) - len(drop_df)
    removed_ratio = removed_rows / len(df) * 100
    before_low, before_high = income_ratios(df)
    after_low, after_high = income_ratios(drop_df)
    assert len(drop_df) == 30162
    assert len(removed_df) == 2399
    assert len(drop_df) + len(removed_df) == len(df)
    assert drop_df.isna().sum().sum() == 0
    assert removed_df["workclass_missing"].sum() == 1836
    assert removed_df["occupation_missing"].sum() == 1843
    assert removed_df["native_country_missing"].sum() == 583

    print("\n[방식 A: 결측 행 삭제]")
    print(f"처리 전/후 행 수: {len(df):,} → {len(drop_df):,}")
    print(f"삭제된 행: {removed_rows:,}건 ({removed_ratio:.2f}%)")
    print(f"처리 전 income 비율: <=50K {before_low:.2f}%, >50K {before_high:.2f}%")
    print(f"처리 후 income 비율: <=50K {after_low:.2f}%, >50K {after_high:.2f}%")
    print("장점: 구현이 단순하고 결측치가 남지 않습니다.")
    # 행 삭제만 사용하면 특정 집단이 체계적으로 제거되어 분석이 편향될 수 있다.
    print(
        "단점: 2,399행이 손실되고 특정 집단이 제거될 수 있으며, "
        "결측 여부가 가진 정보도 사라집니다."
    )
    print(f"제거 행 상세표 저장 대상: {len(removed_df):,}행")
    return drop_df, removed_df


def compare_before_after(original_df: pd.DataFrame, drop_df: pd.DataFrame) -> pd.DataFrame:
    """결측 행 제거 전후의 행 수, 결측치, income 분포를 비교한다.

    Args:
        original_df: 결측 처리 전 DataFrame.
        drop_df: 결측 행 삭제 DataFrame.
    Returns:
        제거 전후 비교 결과 DataFrame.
    """
    descriptions = {
        "original": "결측 처리 전 기준 데이터",
        "drop_rows": "결측 행 삭제: 팀 합의 방식, 삭제 목록 별도 보관",
    }
    frames = {
        "original": original_df,
        "drop_rows": drop_df,
    }
    rows = []
    for strategy, frame in frames.items():
        low_ratio, high_ratio = income_ratios(frame)
        rows.append(
            {
                "strategy": strategy,
                "remaining_rows": len(frame),
                "removed_rows": len(original_df) - len(frame),
                "missing_values_after": int(frame.isna().sum().sum()),
                "income_low_ratio": low_ratio,
                "income_high_ratio": high_ratio,
                "description": descriptions[strategy],
            }
        )
    comparison = pd.DataFrame(rows)
    print("\n[결측 행 제거 전후 비교]")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    return comparison


def remove_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """결측 행 삭제가 끝난 데이터에서 완전 중복 행을 추가로 제거한다.

    결측치와 달리 완전 중복 행은 정보 손실 없이 제거할 수 있으므로 별도
    처리 방식을 비교하지 않고 바로 제거한다.

    Args:
        df: 결측 행이 모두 제거된 DataFrame.

    Returns:
        중복 행까지 제거한 최종 DataFrame과 제거된 중복 행 수의 튜플.
    """
    duplicate_count = int(df.duplicated().sum())
    final_df = df.drop_duplicates().reset_index(drop=True)

    assert duplicate_count == 23, f"예상과 다른 중복 행 수: {duplicate_count}"
    assert len(final_df) == len(df) - duplicate_count
    assert final_df.duplicated().sum() == 0

    print("\n[방식 A 이후: 완전 중복 행 제거]")
    print(f"중복 행 수: {duplicate_count:,}건")
    print(f"중복 제거 전/후 행 수: {len(df):,} → {len(final_df):,}")
    logger.info("중복 행 제거: %s건, 최종 행 수 %s", duplicate_count, len(final_df))
    return final_df, duplicate_count


def save_data_preparation_summary(
    raw_df: pd.DataFrame,
    missing_removed_count: int,
    duplicate_removed_count: int,
    final_df: pd.DataFrame,
) -> None:
    """report.md 자동 생성에 쓰이는 데이터 준비 단계 요약을 JSON으로 저장한다.

    Args:
        raw_df: 결측값 변환만 마친 원본 DataFrame.
        missing_removed_count: 결측치로 제거된 행 수.
        duplicate_removed_count: 중복으로 제거된 행 수.
        final_df: 결측·중복 제거가 모두 끝난 최종 DataFrame.

    Returns:
        None.
    """
    summary = {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "missing_rows_removed": missing_removed_count,
        "duplicate_rows_removed": duplicate_removed_count,
        "final_rows": int(len(final_df)),
    }
    config.DATA_PREP_SUMMARY_JSON_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("데이터 준비 요약 저장: %s", config.DATA_PREP_SUMMARY_JSON_PATH.name)


def build_example_pipeline(df: pd.DataFrame) -> tuple[Pipeline, float, int, int]:
    """결측 행 제거 데이터로 전처리·로지스틱 회귀 Pipeline을 학습한다.

    Args:
        df: 결측 행이 제거된 완전한 DataFrame.

    Returns:
        학습된 Pipeline, 테스트 정확도, 학습 행 수, 테스트 행 수 튜플.
    """
    numeric_columns = [
        "age",
        "fnlwgt",
        "education.num",
        "capital.gain",
        "capital.loss",
        "hours.per.week",
    ]
    categorical_columns = [
        "workclass",
        "education",
        "marital.status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native.country",
    ]
    X = df.drop(columns=["income"])
    y = df["income"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_STATE, stratify=y
    )

    assert not df.isna().any().any(), "Pipeline 입력에 결측치가 남아 있습니다."
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ]
    )
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    model_pipeline.fit(X_train, y_train)
    predictions = model_pipeline.predict(X_test)
    assert len(predictions) == len(y_test)
    accuracy = model_pipeline.score(X_test, y_test)

    print("\n[sklearn Pipeline 예시]")
    print(f"학습 행 수: {len(X_train):,}")
    print(f"테스트 행 수: {len(X_test):,}")
    print(f"테스트 정확도: {accuracy:.4f}")
    print("정확도는 Pipeline 연결 확인용이며 처리 방식의 우수성을 단정하지 않습니다.")
    return model_pipeline, accuracy, len(X_train), len(X_test)


def create_report(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    patterns: pd.DataFrame,
    pattern_stats: dict[str, float],
    comparison: pd.DataFrame,
    duplicate_count: int,
    final_row_count: int,
    model_accuracy: float,
) -> None:
    """분석 결과, 권장안, 한계와 모델링 주의사항을 텍스트로 저장한다.

    Args:
        df: 결측 처리 전 DataFrame.
        summary: 컬럼별 결측치 요약.
        patterns: 행 단위 결측 조합 요약.
        pattern_stats: 결측 행 수와 비율 등 핵심 통계.
        comparison: 결측 행 제거 전후 비교표.
        duplicate_count: 결측 제거 이후 추가로 제거한 중복 행 수.
        final_row_count: 결측·중복 제거가 모두 끝난 최종 행 수.
        model_accuracy: 예시 Pipeline의 테스트 정확도.

    Returns:
        None.
    """
    missing_only = summary.loc[summary["missing_count"] > 0].copy()
    lines = [
        "Adult Census Income 결측치·중복 행 분석 보고서",
        "=" * 60,
        "",
        "1. 데이터 크기",
        f"- {len(df):,}행 × {df.shape[1]}열",
        "",
        "2. 결측치 표기 방식",
        '- 원본 문자열 "?"를 np.nan으로 변환한 뒤 분석했습니다.',
        "",
        "3. 컬럼별 결측치 수와 비율",
        missing_only.to_string(index=False, formatters={"missing_ratio": "{:.4f}%".format}),
        "",
        "4. 결측 행 수와 비율",
        f"- 하나 이상의 결측 행: {int(pattern_stats['missing_rows']):,}건",
        f"- 결측 행 비율: {pattern_stats['missing_ratio']:.2f}%",
        f"- 완전한 행: {int(pattern_stats['complete_rows']):,}건",
        "",
        "5. 주요 결측 패턴",
        patterns.to_string(index=False),
        "- workclass가 결측인 1,836행은 모두 occupation도 결측입니다.",
        "- occupation만 단독 결측인 행은 7개입니다.",
        "",
        "6. 결측 행 제거 전후 비교",
        comparison.to_string(index=False, float_format=lambda value: f"{value:.2f}"),
        "- 행 삭제는 약 7.37%를 제거해 편향과 정보 손실 가능성이 있습니다.",
        "- 제거된 2,399행은 원본 행 번호와 결측 사유를 포함한 별도 표로 보관합니다.",
        "",
        "7. 중복 행 처리",
        f"- 결측 행 제거 이후 완전 중복 행 {duplicate_count}건을 추가로 제거했습니다.",
        f"- 최종 정제 데이터 행 수: {final_row_count:,}행"
        f" ({len(df):,} - {int(pattern_stats['missing_rows']):,}(결측) - {duplicate_count}(중복))",
        "- 중복 행은 정보 손실이 없으므로 별도 비교 없이 제거합니다.",
        "",
        "8. 최종 권장 방식",
        "팀 합의에 따라 하나 이상의 결측치가 있는 행을 제거한 뒤, 완전 중복 행도"
        " 추가로 제거합니다. 삭제된 결측 행은 adult_removed_rows.csv에 별도"
        " 보관하여 어떤 행이 어떤 결측 사유로 제외됐는지 추적합니다.",
        "",
        "9. 결측치·중복 처리의 한계",
        "- 결측 여부와 income 비율의 차이는 인과관계를 의미하지 않습니다.",
        "- 7.37%의 행이 결측으로 제거되므로 특정 집단이 과도하게 제외되는지 확인해야 합니다.",
        "- 결측 발생 과정과 원자료 수집 방식을 추가로 확인해야 합니다.",
        "",
        "10. 모델링 시 주의사항",
        "- 모델 입력은 결측·중복이 모두 제거된 adult_cleaned_dropna.csv를 사용합니다.",
        "- 정제 데이터에 결측치·중복 행이 다시 생기지 않았는지 학습 전에 검증합니다.",
        "- 예시 Pipeline 테스트 정확도: " + f"{model_accuracy:.4f}",
        "- 이 정확도만으로 특정 결측 처리 방식이 가장 우수하다고 단정하지 않습니다.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("보고서 저장: %s", REPORT_PATH.name)


def verify_generated_files(paths: list[Path]) -> None:
    """요구된 산출물이 모두 존재하고 비어 있지 않은지 확인한다.

    Args:
        paths: 확인할 파일 경로 목록.

    Returns:
        None.

    Raises:
        AssertionError: 파일이 없거나 크기가 0일 때.
    """
    for path in paths:
        assert path.exists(), f"생성 파일이 없습니다: {path.name}"
        assert path.stat().st_size > 0, f"생성 파일이 비어 있습니다: {path.name}"
        logger.info("생성 파일 확인 완료: %s (%s bytes)", path.name, path.stat().st_size)


def print_final_summary(
    df: pd.DataFrame,
    pattern_stats: dict[str, float],
    drop_df: pd.DataFrame,
    removed_df: pd.DataFrame,
    duplicate_count: int,
    final_df: pd.DataFrame,
) -> None:
    """요구된 형식으로 최종 결측·중복 처리 결과를 출력한다.

    Args:
        df: 원본 DataFrame.
        pattern_stats: 행 단위 결측 통계.
        drop_df: 결측 행 삭제 결과(중복 제거 전).
        removed_df: 제거된 행 상세표.
        duplicate_count: 결측 제거 이후 추가로 제거한 중복 행 수.
        final_df: 결측·중복 제거가 모두 끝난 최종 DataFrame.

    Returns:
        None.
    """
    print("\n" + "=" * 60)
    print("Adult Census Income 결측치·중복 처리 결과")
    print("=" * 60)
    print("\n[데이터]")
    print(f"원본 행 수: {len(df):,}")
    print(f"원본 열 수: {df.shape[1]}")
    print('결측 표기: "?" → NaN')
    print("\n[결측치]")
    for column in MISSING_COLUMNS:
        print(f"{column}: {df[column].isna().sum():,}건")
    print(f"하나 이상의 결측 행: {int(pattern_stats['missing_rows']):,}건")
    print(f"결측 행 비율: 약 {pattern_stats['missing_ratio']:.2f}%")
    print("\n[결측 행 제거 결과]")
    print(f"행 삭제 후 행 수: {len(drop_df):,}")
    print(f"제거된 행 수: {len(removed_df):,}")
    print(f"처리 후 남은 결측치: {drop_df.isna().sum().sum():,}건")
    print("\n[중복 행 제거 결과]")
    print(f"중복 행 수: {duplicate_count:,}건")
    print(f"최종 행 수: {len(final_df):,}")
    print("\n[권장안]")
    print("팀 합의 방식: 결측 행 제거 → 완전 중복 행 제거")
    print("삭제 행 추적: 원본 행 번호 + 결측 사유를 별도 CSV로 보관")
    print("\n[생성 파일]")
    for path in [
        SUMMARY_PATH,
        PATTERNS_PATH,
        REMOVED_ROWS_PATH,
        CLEANED_PATH,
        REPORT_PATH,
        LOG_PATH,
        config.DATA_PREP_SUMMARY_JSON_PATH,
    ]:
        print(path.name)
    print("\n" + "=" * 60)


def main() -> None:
    """결측치를 분석·제거하고 삭제 목록, Pipeline, 보고서를 생성한다.

    Returns:
        None.
    """
    setup_logging()
    try:
        df = load_adult_data(INPUT_PATH)
        summary = create_missing_summary(df)
        patterns, pattern_stats = analyze_missing_patterns(df)
        analyze_missingness_by_income(df)
        drop_df, removed_df = create_dropna_version(df)
        comparison = compare_before_after(df, drop_df)
        final_df, duplicate_count = remove_duplicate_rows(drop_df)

        removed_df.to_csv(REMOVED_ROWS_PATH, index=False, encoding="utf-8-sig")
        final_df.to_csv(CLEANED_PATH, index=False, encoding="utf-8-sig")
        logger.info("제거 행 상세표 저장: %s", REMOVED_ROWS_PATH.name)
        logger.info("결측·중복 제거 데이터 저장: %s", CLEANED_PATH.name)

        save_data_preparation_summary(df, len(removed_df), duplicate_count, final_df)

        _, model_accuracy, _, _ = build_example_pipeline(final_df)
        create_report(
            df,
            summary,
            patterns,
            pattern_stats,
            comparison,
            duplicate_count,
            len(final_df),
            model_accuracy,
        )
        verify_generated_files(
            [
                SUMMARY_PATH,
                PATTERNS_PATH,
                REMOVED_ROWS_PATH,
                CLEANED_PATH,
                REPORT_PATH,
                LOG_PATH,
                config.DATA_PREP_SUMMARY_JSON_PATH,
            ]
        )
        print_final_summary(df, pattern_stats, drop_df, removed_df, duplicate_count, final_df)
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, pd.errors.ParserError):
        logger.exception("입력 파일 처리 중 복구할 수 없는 오류가 발생했습니다.")
        raise
    except Exception:
        logger.exception("결측치 분석 실행 중 오류가 발생했습니다.")
        raise


if __name__ == "__main__":
    main()
