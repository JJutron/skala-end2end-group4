"""결측치 처리와 중복 행 제거 로직을 실제 함수를 호출해 검증한다.

scripts/adult_missing_value_analysis.py의 함수를 직접 호출해, 스크립트를
다시 실행하지 않고도 핵심 계산이 알려진 값과 일치하는지 확인한다.
"""

import pandas as pd
import pytest
from adult_missing_value_analysis import (
    create_dropna_version,
    load_adult_data,
    remove_duplicate_rows,
)

from end2end_group4 import config


def test_missing_value_counts():
    """workclass/occupation/native.country 결측치 수가 알려진 값과 같아야 한다."""
    df = load_adult_data(config.RAW_DATA_PATH)
    assert df["workclass"].isna().sum() == 1836
    assert df["occupation"].isna().sum() == 1843
    assert df["native.country"].isna().sum() == 583


def test_dropna_removes_expected_rows():
    """결측 행 삭제 후 정확히 30,162행이 남고 결측치가 없어야 한다."""
    df = load_adult_data(config.RAW_DATA_PATH)
    drop_df, removed_df = create_dropna_version(df)

    assert len(drop_df) == 30162
    assert len(removed_df) == 2399
    assert drop_df.isna().sum().sum() == 0


def test_duplicate_removal():
    """결측 제거 이후 완전 중복 23건이 제거되고 최종 30,139행이 남아야 한다."""
    df = load_adult_data(config.RAW_DATA_PATH)
    drop_df, _ = create_dropna_version(df)
    final_df, duplicate_count = remove_duplicate_rows(drop_df)

    assert duplicate_count == 23
    assert len(final_df) == 30139
    assert final_df.duplicated().sum() == 0
    assert final_df.isna().sum().sum() == 0


@pytest.mark.skipif(
    not config.CLEANED_DATA_PATH.exists(),
    reason="정제 데이터가 아직 생성되지 않았습니다. 먼저 python main.py를 실행하세요.",
)
def test_cleaned_data_artifact_matches_pipeline_output():
    """저장된 정제 데이터가 파이프라인 재계산 결과와 같은 모양이어야 한다."""
    saved_df = pd.read_csv(config.CLEANED_DATA_PATH)

    df = load_adult_data(config.RAW_DATA_PATH)
    drop_df, _ = create_dropna_version(df)
    final_df, _ = remove_duplicate_rows(drop_df)

    assert len(saved_df) == len(final_df)
    assert saved_df.isna().sum().sum() == 0
    assert saved_df.duplicated().sum() == 0
