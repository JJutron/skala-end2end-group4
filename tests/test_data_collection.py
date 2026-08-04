"""데이터 수집·로딩 단계를 검증한다.

- 원본 파일이 팀이 합의한 체크섬과 일치하는지(scripts/verify_data.py) 확인한다.
- 원본 CSV의 행/열 수와 컬럼 구성이 예상과 같은지 확인한다.
- Pandas와 Polars로 각각 로딩한 결과가 서로 일치하는지 확인한다
  (실습 요구사항: "Pandas와 Polars 양쪽으로 로딩하여 결과를 비교").
"""

import pandas as pd
import verify_data
from adult_missing_value_analysis import EXPECTED_COLUMNS

from end2end_group4 import config
from end2end_group4.data import compare_pandas_polars


def test_raw_data_checksum_matches():
    """원본 데이터가 손상되지 않고 팀이 합의한 체크섬과 일치해야 한다."""
    actual = verify_data.sha256(config.RAW_DATA_PATH)
    assert actual == verify_data.EXPECTED_SHA256


def test_verify_data_main_returns_success():
    """scripts/verify_data.py를 그대로 실행했을 때 성공(0)을 반환해야 한다."""
    assert verify_data.main() == 0


def test_raw_data_schema():
    """원본 CSV는 32,561행 × 15열이고, 컬럼 순서가 예상과 같아야 한다."""
    df = pd.read_csv(config.RAW_DATA_PATH)
    assert df.shape == (32561, 15)
    assert df.columns.tolist() == EXPECTED_COLUMNS


def test_pandas_polars_loading_matches():
    """Pandas와 Polars로 각각 읽은 결과(행/열/결측치/중복행)가 서로 같아야 한다."""
    comparison = compare_pandas_polars(config.RAW_DATA_PATH)

    assert comparison["results_match"] is True
    assert comparison["rows"]["pandas"] == comparison["rows"]["polars"] == 32561
    assert comparison["columns"]["pandas"] == comparison["columns"]["polars"] == 15
    assert (
        comparison["missing_values_total"]["pandas"]
        == comparison["missing_values_total"]["polars"]
    )
    assert (
        comparison["duplicate_rows"]["pandas"] == comparison["duplicate_rows"]["polars"] == 24
    )
