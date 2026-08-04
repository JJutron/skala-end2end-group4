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
    CORRELATION_CHART_PATH,
    INCOME_CHART_PATH,
    INTERACTIVE_CHART_PATH,
    NUMERIC_COLUMNS,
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
