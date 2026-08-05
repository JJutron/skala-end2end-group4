# src/end2end_group4/analysis.py

# 표 형태의 데이터 분석을 위해 사용합니다.
import pandas as pd

# 두 독립 집단의 평균 차이를 검정하거나 범주형 변수 간 독립성을 검정하기 위해 사용합니다.
from scipy.stats import chi2_contingency, ttest_ind

from end2end_group4.config import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, TARGET_COLUMN


# p-value가 너무 작으면 0.0으로 표시될 수 있으므로
# 사람이 읽기 쉬운 문자열 형태로 변환하는 보조 함수입니다.
def _format_p_value(p_value: float) -> str:
    """p-value가 0.0으로 표시될 만큼 작을 때를 대비해 사람이 읽기 쉬운 문자열로 바꿉니다."""
    return "< 1e-300" if p_value == 0.0 else f"{p_value:.6e}"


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
    p_value_display = _format_p_value(p_value)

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

    # 모든 수치형 변수에 대해 반복하면서
    # 소득 그룹 간 평균 차이를 검정합니다.
    additional_tests: dict[str, dict[str, object]] = {}
    for column in NUMERIC_COLUMNS:
        if column == "hours.per.week":
            continue

        low_group = dataframe.loc[dataframe[TARGET_COLUMN] == "<=50K", column].dropna()
        high_group = dataframe.loc[dataframe[TARGET_COLUMN] == ">50K", column].dropna()

        # 현재 컬럼에 대해 Welch t-test를 수행합니다.
        column_result = ttest_ind(low_group, high_group, equal_var=False, nan_policy="omit")
        column_p_value = float(column_result.pvalue)

        # 컬럼별 통계 검정 결과를 딕셔너리에 저장합니다.
        additional_tests[column] = {
            "low_income_mean": round(float(low_group.mean()), 4),
            "high_income_mean": round(float(high_group.mean()), 4),
            "t_statistic": round(float(column_result.statistic), 6),
            "p_value": column_p_value,
            "p_value_display": _format_p_value(column_p_value),
            "significant_at_0.05": bool(column_p_value < 0.05),
        }

    # 왜도(skewness): 0에 가까울수록 좌우 대칭이고, 절댓값이 클수록
    # 한쪽으로 치우친 분포입니다. capital.gain/capital.loss처럼 대부분 0이고
    # 일부만 큰 값을 갖는 변수는 왜도가 매우 큰 값으로 나타납니다.
    skewness = dataframe[NUMERIC_COLUMNS].skew().round(4).to_dict()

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
        # hours.per.week 외 나머지 수치형 변수들의 소득 그룹 간 t-test 결과입니다.
        "additional_numeric_tests": additional_tests,
        # 수치형 변수별 왜도입니다.
        "numeric_skewness": skewness,
    }


def create_categorical_association_summary(
    dataframe: pd.DataFrame,
    top_n: int = 10,
) -> dict[str, object]:
    """범주형 변수와 소득(income)의 연관성을 카이제곱 독립성 검정으로 확인합니다.

    각 범주형 변수(workclass, education, marital.status 등)에 대해
    소득 등급과 통계적으로 독립인지(=관련이 없는지)를 검정하고,
    범주별 고소득(>50K) 비율을 함께 계산합니다.
    """

    tests: dict[str, dict[str, object]] = {}

    for column in CATEGORICAL_COLUMNS:
        # 교차표: 행=범주값, 열=소득 등급, 값=빈도.
        contingency_table = pd.crosstab(dataframe[column], dataframe[TARGET_COLUMN])

        chi2_statistic, p_value, degrees_of_freedom, _ = chi2_contingency(contingency_table)

        # Cramér's V: 카이제곱 통계량을 표본 크기·자유도로 정규화한 연관성 강도(0~1).
        # 0에 가까우면 연관성이 거의 없고, 1에 가까우면 연관성이 강합니다.
        sample_size = int(contingency_table.to_numpy().sum())
        smaller_dimension = min(contingency_table.shape) - 1
        cramers_v = (
            float((chi2_statistic / (sample_size * smaller_dimension)) ** 0.5)
            if smaller_dimension > 0
            else 0.0
        )

        # 범주별 고소득 비율(예: sex=Male 중 >50K 비율)을 계산합니다.
        income_rate_by_category = (
            dataframe.groupby(column)[TARGET_COLUMN]
            .apply(lambda group: float((group == ">50K").mean()))
        )
        category_counts = dataframe[column].value_counts()

        # 범주 수가 많은 변수(occupation, native.country 등)는 빈도 상위 top_n개만 남깁니다.
        top_categories = category_counts.head(top_n).index

        tests[column] = {
            "chi2_statistic": round(float(chi2_statistic), 4),
            "degrees_of_freedom": int(degrees_of_freedom),
            "p_value": float(p_value),
            "p_value_display": _format_p_value(float(p_value)),
            "cramers_v": round(cramers_v, 4),
            "significant_at_0.05": bool(p_value < 0.05),
            "category_count": int(category_counts.shape[0]),
            "income_rate_by_category": {
                str(category): round(income_rate_by_category.loc[category], 4)
                for category in top_categories
            },
            "count_by_category": {
                str(category): int(category_counts.loc[category]) for category in top_categories
            },
        }

        # Cramér's V 값을 기준으로
        # 소득과 연관성이 높은 범주형 변수를 순위화합니다.
    ranking = [
        {
            "feature": column,
            "cramers_v": result["cramers_v"],
            "p_value_display": result["p_value_display"],
            "significant_at_0.05": result["significant_at_0.05"],
        }
        for column, result in sorted(
            tests.items(), key=lambda item: item[1]["cramers_v"], reverse=True
        )
    ]

    return {"tests": tests, "ranking_by_cramers_v": ranking}
