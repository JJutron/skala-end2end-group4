# src/end2end_group4/visualization.py

# 화면이 없는 실행 환경에서도 Matplotlib 차트를 저장할 수 있도록 설정합니다.
import matplotlib

# Agg 백엔드는 GUI 창을 띄우지 않고 PNG 파일을 생성할 때 사용합니다.
# 반드시 pyplot을 import하기 전에 설정해야 합니다.
matplotlib.use("Agg")

# 정적 차트의 크기, 제목, 저장 등을 제어합니다.
import matplotlib.pyplot as plt  # noqa: E402

# 표 형태의 데이터 분석을 위해 사용합니다.
import pandas as pd  # noqa: E402

# 브라우저에서 확대, 축소, 마우스 확인이 가능한 인터랙티브 차트를 만듭니다.
import plotly.express as px  # noqa: E402

# Matplotlib을 기반으로 통계 시각화를 간단하게 작성할 수 있습니다.
import seaborn as sns  # noqa: E402

# 분석 결과 차트를 저장할 경로를 config.py에서 가져옵니다.
from end2end_group4.config import (  # noqa: E402
    CATEGORICAL_INCOME_CHART_PATH,
    CORRELATION_CHART_PATH,
    INCOME_CHART_PATH,
    INTERACTIVE_CHART_PATH,
    NUMERIC_COLUMNS,
    NUMERIC_DISTRIBUTIONS_CHART_PATH,
    OCCUPATION_INTERACTIVE_CHART_PATH,
    TARGET_COLUMN,
)


def create_visualizations(dataframe: pd.DataFrame) -> None:
    """소득 분포, 상관관계, 근무시간 분포 차트를 생성합니다."""

    # 차트 저장 폴더가 없으면 자동으로 생성합니다.
    INCOME_CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    INTERACTIVE_CHART_PATH.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. 소득 등급별 데이터 개수 차트 (Seaborn 정적 차트)
    # ---------------------------------------------------------

    # 가로 7인치, 세로 5인치 크기의 새 그래프를 생성합니다.
    plt.figure(figsize=(7, 5))

    # income 컬럼의 등급별 데이터 개수를 막대그래프로 표현합니다.
    sns.countplot(
        data=dataframe,
        x=TARGET_COLUMN,
        color="steelblue",
    )

    # 차트의 제목과 축 이름을 지정합니다.
    plt.title("Income Class Distribution")
    plt.xlabel("Income Class")
    plt.ylabel("Count")

    # 제목과 축 이름이 잘리지 않도록 여백을 자동 조정합니다.
    plt.tight_layout()

    # 차트를 PNG 파일로 저장합니다.
    # dpi=150은 이미지 해상도를 의미합니다.
    plt.savefig(
        INCOME_CHART_PATH,
        dpi=150,
        bbox_inches="tight",
    )

    # 현재 그래프를 닫아 메모리를 정리합니다.
    # 여러 차트를 연속으로 생성할 때 반드시 필요합니다.
    plt.close()

    # ---------------------------------------------------------
    # 2. 수치형 변수 간 상관관계 히트맵 (Seaborn 정적 차트)
    # ---------------------------------------------------------

    # 상관관계를 확인할 주요 수치형 컬럼만 선택합니다.
    correlation_df = dataframe[NUMERIC_COLUMNS].copy()

    # income은 문자열 범주형 데이터이므로 상관계수를 계산할 수 없습니다.
    # <=50K는 0, >50K는 1로 변환한 새 컬럼을 추가합니다.
    correlation_df["income-binary"] = dataframe[TARGET_COLUMN].map(
        {
            "<=50K": 0,
            ">50K": 1,
        }
    )

    # 가로 9인치, 세로 7인치 크기의 새 그래프를 생성합니다.
    plt.figure(figsize=(9, 7))

    # 각 수치형 변수 사이의 상관계수를 히트맵으로 표현합니다.
    sns.heatmap(
        # corr()은 컬럼 간 피어슨 상관계수를 계산합니다.
        correlation_df.corr(),
        # 각 칸에 실제 상관계수 값을 표시합니다.
        annot=True,
        # 상관계수를 소수점 둘째 자리까지 표시합니다.
        fmt=".2f",
        # 음의 상관관계와 양의 상관관계를 색으로 구분합니다.
        cmap="coolwarm",
        # 상관계수 0을 색상 기준의 중앙값으로 설정합니다.
        center=0,
    )

    plt.title("Correlation Heatmap")
    plt.tight_layout()

    # 상관관계 히트맵을 PNG 파일로 저장합니다.
    plt.savefig(
        CORRELATION_CHART_PATH,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    # ---------------------------------------------------------
    # 3. 소득 집단별 주당 근무시간 박스 플롯 (Plotly 인터랙티브 차트)
    # ---------------------------------------------------------

    # Plotly를 이용해 인터랙티브 박스 플롯을 생성합니다.
    figure = px.box(
        dataframe,
        # x축에는 소득 등급을 배치합니다.
        x=TARGET_COLUMN,
        # y축에는 주당 근무시간을 배치합니다.
        y="hours.per.week",
        # 개별 데이터 점은 표시하지 않고 박스 플롯만 표시합니다.
        points=False,
        # 차트 제목을 지정합니다.
        title="Hours per Week by Income Class",
        # 원본 컬럼명을 읽기 쉬운 축 이름으로 변경합니다.
        labels={
            TARGET_COLUMN: "Income Class",
            "hours.per.week": "Hours per Week",
        },
    )

    # Plotly 차트를 독립적으로 실행할 수 있는 HTML 파일로 저장합니다.
    figure.write_html(
        INTERACTIVE_CHART_PATH,
        # Plotly JavaScript 파일을 HTML 안에 포함합니다.
        # 인터넷 연결이 없어도 차트를 열 수 있습니다.
        include_plotlyjs=True,
        # 완전한 HTML 문서 형태로 저장합니다.
        full_html=True,
    )


# 그리드에 그릴 범주형 변수 목록입니다. 범주 수가 적당해(2~16개) 막대그래프로
# 한눈에 비교하기 좋은 변수만 골랐습니다(occupation·native.country는 범주가
# 너무 많아 별도의 인터랙티브 차트로 분리합니다).
_CATEGORICAL_CHART_COLUMNS = [
    "sex",
    "race",
    "marital.status",
    "workclass",
    "relationship",
    "education",
]


def create_categorical_income_charts(dataframe: pd.DataFrame) -> None:
    """성별·인종·학력 등 주요 범주형 변수별 고소득(>50K) 비율을 막대그래프 그리드로 그립니다."""

    CATEGORICAL_INCOME_CHART_PATH.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(2, 3, figsize=(20, 11))
    axes = axes.flatten()

    for ax, column in zip(axes, _CATEGORICAL_CHART_COLUMNS, strict=True):
        # 범주별 고소득 비율(%)을 계산하고, 비율이 높은 순서로 정렬합니다.
        income_rate = (
            dataframe.groupby(column)[TARGET_COLUMN]
            .apply(lambda group: (group == ">50K").mean() * 100)
            .sort_values(ascending=False)
        )

        sns.barplot(x=income_rate.to_numpy(), y=income_rate.index, color="steelblue", ax=ax)
        ax.set_title(f"{column} vs Income (>50K %)")
        ax.set_xlabel(">50K Ratio (%)")
        ax.set_ylabel("")

    plt.suptitle("Income Rate (>50K) by Category", fontsize=18, fontweight="bold")
    plt.tight_layout()

    plt.savefig(CATEGORICAL_INCOME_CHART_PATH, dpi=150, bbox_inches="tight")
    plt.close()


def create_numeric_distribution_charts(dataframe: pd.DataFrame) -> None:
    """연령·교육연수·capital.gain·근무시간의 분포를 소득 등급별로 비교합니다."""

    NUMERIC_DISTRIBUTIONS_CHART_PATH.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 두 소득 등급의 색상 순서를 모든 서브플롯에서 동일하게 맞춥니다
    # (hue_order를 지정하지 않으면 데이터에 먼저 등장하는 값 순서로 색이 정해져
    # 그래프마다 <=50K/>50K 색이 뒤바뀔 수 있습니다).
    income_hue_order = ["<=50K", ">50K"]

    # 1. 연령대별 소득 분포 (KDE) — 두 밀도 곡선을 겹쳐서 나이 분포 차이를 비교합니다.
    sns.kdeplot(
        data=dataframe,
        x="age",
        hue=TARGET_COLUMN,
        hue_order=income_hue_order,
        fill=True,
        common_norm=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Age Distribution by Income")

    # 2. 소득 등급별 교육연수(education.num) — 학력이 높을수록 고소득 비율이
    #    높아지는지 boxplot으로 확인합니다.
    sns.boxplot(data=dataframe, x=TARGET_COLUMN, y="education.num", ax=axes[0, 1])
    axes[0, 1].set_title("Education Years by Income")
    axes[0, 1].set_xlabel("Income Class")

    # 3. capital.gain — 대부분 0이므로 양수 값만 골라 로그 스케일로 분포를 봅니다.
    positive_capital_gain = dataframe.loc[dataframe["capital.gain"] > 0]
    sns.histplot(
        data=positive_capital_gain,
        x="capital.gain",
        hue=TARGET_COLUMN,
        hue_order=income_hue_order,
        log_scale=True,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Capital Gain (> 0, log scale) by Income")

    # 4. 소득 등급별 주당 근무시간 — Violin plot으로 분포의 모양까지 함께 봅니다.
    sns.violinplot(data=dataframe, x=TARGET_COLUMN, y="hours.per.week", ax=axes[1, 1])
    axes[1, 1].set_title("Hours per Week by Income (Violin)")
    axes[1, 1].set_xlabel("Income Class")

    plt.suptitle("Numeric Feature Distributions by Income", fontsize=18, fontweight="bold")
    plt.tight_layout()

    plt.savefig(NUMERIC_DISTRIBUTIONS_CHART_PATH, dpi=150, bbox_inches="tight")
    plt.close()


def create_occupation_income_chart(dataframe: pd.DataFrame) -> None:
    """직업(occupation)별 고소득(>50K) 비율을 인터랙티브 막대그래프로 그립니다.

    occupation은 범주가 14개로 많아 정적 그리드보다는 마우스로 값을 확인할 수
    있는 Plotly 차트가 더 적합합니다.
    """

    OCCUPATION_INTERACTIVE_CHART_PATH.parent.mkdir(parents=True, exist_ok=True)

    occupation_summary = (
        dataframe.groupby("occupation")[TARGET_COLUMN]
        .apply(lambda group: (group == ">50K").mean() * 100)
        .round(2)
        .sort_values(ascending=True)
        .reset_index(name="income_rate")
    )

    figure = px.bar(
        occupation_summary,
        x="income_rate",
        y="occupation",
        orientation="h",
        title="Income Rate (>50K) by Occupation",
        labels={"income_rate": ">50K Ratio (%)", "occupation": "Occupation"},
    )

    figure.write_html(
        OCCUPATION_INTERACTIVE_CHART_PATH,
        include_plotlyjs=True,
        full_html=True,
    )
