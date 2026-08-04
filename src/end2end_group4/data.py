# src/end2end_group4/data.py

"""Pandas와 Polars로 동일한 원본 CSV를 각각 로딩하고 결과를 비교한다.

요구사항의 "Pandas와 Polars 양쪽으로 로딩하여 결과를 비교"를 노트북이 아니라
실행 파이프라인(scripts/compare_loaders.py, main.py)에서도 재현할 수 있도록
이 모듈에 공통 로딩·비교 로직을 둔다.
"""

from pathlib import Path
from time import perf_counter

import pandas as pd
import polars as pl


def load_with_pandas(path: Path) -> pd.DataFrame:
    """Pandas로 CSV를 읽고 '?'를 결측값으로 바꾼 뒤 문자열 공백을 정리한다."""
    dataframe = pd.read_csv(path, na_values="?", skipinitialspace=True)

    # 문자열 컬럼만 골라 앞뒤 공백을 제거한다(원본 CSV에 공백이 섞여 있을 수 있음).
    string_columns = dataframe.select_dtypes(include=["object", "string"]).columns
    dataframe[string_columns] = dataframe[string_columns].apply(lambda column: column.str.strip())
    return dataframe


def load_with_polars(path: Path) -> pl.DataFrame:
    """Polars로 CSV를 읽고 '?'를 결측값으로 바꾼 뒤 문자열 공백을 정리한다."""
    dataframe = pl.read_csv(path, null_values="?")

    # Polars의 문자열 dtype은 Utf8이다. 해당 컬럼만 공백을 제거한다.
    string_columns = [name for name, dtype in dataframe.schema.items() if dtype == pl.Utf8]
    dataframe = dataframe.with_columns(
        [pl.col(column).str.strip_chars() for column in string_columns]
    )
    return dataframe


def compare_pandas_polars(path: Path) -> dict[str, object]:
    """두 라이브러리의 로딩 결과(행/열 수, 결측치, 중복행, 로딩 시간)를 비교한다.

    두 프레임의 행/열 수와 결측치·중복행 수가 서로 같아야 "같은 데이터를
    읽었다"고 확인할 수 있으므로, 비교 결과에 일치 여부(``results_match``)를
    함께 담아 반환한다.
    """
    pandas_start = perf_counter()
    pandas_df = load_with_pandas(path)
    pandas_seconds = perf_counter() - pandas_start

    polars_start = perf_counter()
    polars_df = load_with_polars(path)
    polars_seconds = perf_counter() - polars_start

    pandas_missing = int(pandas_df.isna().sum().sum())
    polars_missing = int(polars_df.null_count().to_numpy().sum())

    # duplicated().sum()은 "첫 등장을 제외한 나머지 중복 행 수"를 센다.
    # Polars에는 동일한 메서드가 없으므로 전체 행 수에서 고유 행 수를 빼서 맞춘다.
    pandas_duplicates = int(pandas_df.duplicated().sum())
    polars_duplicates = int(polars_df.height - polars_df.unique().height)

    results_match = (
        pandas_df.shape == polars_df.shape
        and pandas_missing == polars_missing
        and pandas_duplicates == polars_duplicates
    )

    return {
        "rows": {"pandas": pandas_df.shape[0], "polars": polars_df.shape[0]},
        "columns": {"pandas": pandas_df.shape[1], "polars": polars_df.shape[1]},
        "missing_values_total": {"pandas": pandas_missing, "polars": polars_missing},
        "duplicate_rows": {"pandas": pandas_duplicates, "polars": polars_duplicates},
        "load_seconds": {
            "pandas": round(pandas_seconds, 4),
            "polars": round(polars_seconds, 4),
        },
        "results_match": results_match,
    }
