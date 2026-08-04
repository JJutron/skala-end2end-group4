"""Pandas와 Polars로 원본 데이터를 각각 로딩해 결과를 비교한다.

입력 파일:
    ``data/raw/adult.csv``
생성 파일:
    ``reports/tables/loader_comparison.json``
실행 방법:
    저장소 루트에서 ``python scripts/compare_loaders.py``
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from end2end_group4 import config  # noqa: E402
from end2end_group4.data import compare_pandas_polars  # noqa: E402


def main() -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    comparison = compare_pandas_polars(config.RAW_DATA_PATH)

    print("[Pandas vs Polars 로딩 비교]")
    print(
        f"행 수: pandas={comparison['rows']['pandas']:,} / "
        f"polars={comparison['rows']['polars']:,}"
    )
    print(
        f"열 수: pandas={comparison['columns']['pandas']} / "
        f"polars={comparison['columns']['polars']}"
    )
    print(
        "결측치 총합: "
        f"pandas={comparison['missing_values_total']['pandas']:,} / "
        f"polars={comparison['missing_values_total']['polars']:,}"
    )
    print(
        "중복 행 수: "
        f"pandas={comparison['duplicate_rows']['pandas']:,} / "
        f"polars={comparison['duplicate_rows']['polars']:,}"
    )
    print(
        "로딩 시간(초): "
        f"pandas={comparison['load_seconds']['pandas']} / "
        f"polars={comparison['load_seconds']['polars']}"
    )
    print(f"두 결과 일치 여부: {comparison['results_match']}")
    assert comparison["results_match"], "Pandas와 Polars의 로딩 결과가 서로 다릅니다."

    config.LOADER_COMPARISON_JSON_PATH.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"비교 결과 저장: {config.LOADER_COMPARISON_JSON_PATH.name}")


if __name__ == "__main__":
    main()
