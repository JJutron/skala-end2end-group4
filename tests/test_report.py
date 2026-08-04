"""report.md 자동 생성 결과를 검증한다.

채점 기준의 "분석 결과를 report.md로 자동 생성"이 실제로 필요한 절과
수치를 담고 있는지 확인한다.
"""

import pytest

from end2end_group4 import config

pytestmark = pytest.mark.skipif(
    not config.REPORT_MD_PATH.exists(),
    reason="report.md가 아직 생성되지 않았습니다. 먼저 python main.py를 실행하세요.",
)


def test_report_contains_required_sections():
    """필수 5개 절 제목이 모두 report.md에 있어야 한다."""
    text = config.REPORT_MD_PATH.read_text(encoding="utf-8")

    required_sections = [
        "## 1. 데이터 준비",
        "## 2. 시각화",
        "## 3. 통계 분석",
        "## 4. ML Pipeline 결과",
        "## 5. 한계 및 참고",
    ]
    for section in required_sections:
        assert section in text, f"report.md에 '{section}' 절이 없습니다."


def test_report_mentions_pandas_and_polars():
    """Pandas/Polars 비교 결과가 report.md에 반영돼 있어야 한다."""
    text = config.REPORT_MD_PATH.read_text(encoding="utf-8")
    assert "Pandas" in text
    assert "Polars" in text


def test_report_mentions_model_metrics():
    """정확도·F1 등 평가 지표가 report.md에 출력돼 있어야 한다."""
    text = config.REPORT_MD_PATH.read_text(encoding="utf-8")
    assert "정확도(Accuracy)" in text
    assert "F1-score" in text
