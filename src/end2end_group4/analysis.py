# src/end2end_group4/analysis.py

# 표 형태의 데이터 분석을 위해 사용합니다.
import pandas as pd

# 두 독립 집단의 평균 차이를 검정하기 위해 사용합니다.
from scipy.stats import ttest_ind

from end2end_group4.config import NUMERIC_COLUMNS, TARGET_COLUMN


def create_eda_summary(dataframe: pd.DataFrame) -> dict[str, object]:
    """데이터의 기본 구조와 기술통계 결과를 사전 형태로 반환합니다."""

    # 숫자형 컬럼만 선택한 뒤 평균, 표준편차, 최솟값,
    # 사분위수, 최댓값 등의 기술통계를 계산합니다.
    numeric_summary = (
        dataframe.select_dtypes(include="number")
        .describe()
        # 결과를 소수점 둘째 자리까지 정리합니다.
        .round(2)
        # JSON 파일로 저장하기 쉽도록 DataFrame을 사전으로 변환합니다.
        .to_dict()
    )

    # income 컬럼에서 각 소득 등급이 몇 개인지 계산합니다.
    # 예: <=50K가 몇 행인지, >50K가 몇 행인지 확인합니다.
    income_counts = dataframe[TARGET_COLUMN].value_counts().to_dict()
    # 소득 클래스 비율(%)
    income_ratio = (
        dataframe[TARGET_COLUMN]
        .value_counts(normalize=True)
        .round(3)
        .to_dict()
    )

    # 소득 그룹별 주당 근무시간 기술통계를 계산합니다.
    group_statistics = (
        dataframe
        .groupby(TARGET_COLUMN)["hours.per.week"]
        .describe()
        .round(2)
        .to_dict()
    )

    # EDA 결과를 하나의 사전으로 묶어 반환합니다.
    return {
        "rows": len(dataframe),
        "columns": dataframe.shape[1],
        "income_counts": {
            str(key): int(value)
            for key, value in income_counts.items()
        },
        # 소득 비율
        "income_ratio": income_ratio,
        # 그룹별 기술통계
        "group_statistics": group_statistics,
        "numeric_summary": numeric_summary,
    }


def run_statistics(dataframe: pd.DataFrame) -> dict[str, object]:
    """소득 집단별 주당 근무시간 평균 차이를 통계적으로 검정합니다."""

    # 소득이 50K 이하인 집단의 주당 근무시간만 선택합니다.
    # dropna()는 결측치를 제거합니다.
    low_income = dataframe.loc[
        dataframe[TARGET_COLUMN] == "<=50K",
        "hours.per.week",
    ].dropna()

    # 소득이 50K를 초과하는 집단의 주당 근무시간만 선택합니다.
    high_income = dataframe.loc[
        dataframe[TARGET_COLUMN] == ">50K",
        "hours.per.week",
    ].dropna()

    # 두 독립 집단의 평균 차이를 확인하기 위해 Welch t-test를 수행합니다.
    result = ttest_ind(
        low_income,
        high_income,
        # 두 집단의 분산이 같다고 가정하지 않습니다.
        # 이것이 일반적인 독립표본 t-test와 Welch t-test의 주요 차이입니다.
        equal_var=False,
        # 계산 과정에서 결측치가 있으면 제외합니다.
        nan_policy="omit",
    )

    # SciPy의 결과값을 일반 Python 실수형으로 변환합니다.
    p_value = float(result.pvalue)

    # p-value가 지나치게 작으면 컴퓨터에서는 0.0으로 표시될 수 있습니다.
    # 이 경우 실제로 0이라는 뜻이 아니라 1e-300보다 매우 작다는 의미입니다.
    p_value_display = (
        "< 1e-300"
        if p_value == 0.0
        else f"{p_value:.6e}"
    )

    # 유의수준 0.05를 기준으로 통계적 유의성을 해석합니다.
    if p_value < 0.05:
        interpretation = (
            "p-value가 0.05보다 작으므로 두 소득 집단의 주당 근무시간 "
            "평균은 통계적으로 유의한 차이가 있다고 해석합니다."
        )
    else:
        interpretation = (
            "p-value가 0.05 이상이므로 두 소득 집단의 주당 근무시간 "
            "평균 차이가 통계적으로 유의하다고 보기 어렵습니다."
        )

    # 수치형 컬럼 사이의 상관계수를 계산합니다.
    correlation = (
        dataframe[NUMERIC_COLUMNS]
        .corr()
        .round(4)
        .to_dict()
    )

    # 통계 검정 결과와 상관계수를 하나의 사전으로 반환합니다.
    return {
        # 사용한 통계 검정의 이름입니다.
        "test": "Welch independent two-sample t-test",
        # 두 집단에서 비교한 변수입니다.
        "variable": "hours.per.week",
        # 비교 대상 집단의 이름입니다.
        "group_low_income": "<=50K",
        "group_high_income": ">50K",
        # 각 집단에서 통계 검정에 사용한 데이터 개수입니다.
        "low_income_count": int(low_income.size),
        "high_income_count": int(high_income.size),
        # 각 집단의 평균 주당 근무시간입니다.
        "low_income_mean": round(float(low_income.mean()), 4),
        "high_income_mean": round(float(high_income.mean()), 4),
        # t통계량은 두 집단 평균 차이의 상대적 크기를 나타냅니다.
        "t_statistic": round(float(result.statistic), 6),
        # 계산에 사용하거나 후속 분석에 활용할 실제 p-value입니다.
        "p_value": p_value,
        # 사람이 읽기 쉬운 문자열 형태의 p-value입니다.
        "p_value_display": p_value_display,
        # 통계적 유의성 판단 기준입니다.
        "alpha": 0.05,
        # p-value에 따른 해석 문장입니다.
        "interpretation": interpretation,
        # 수치형 변수 간 상관계수 결과입니다.
        "numeric_correlation": correlation,
    }
