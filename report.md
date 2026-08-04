# SKALA Group 4 — Adult Census Income 분석 보고서

이 보고서는 `python main.py` 실행 결과를 바탕으로 자동 생성되었습니다.

## 1. 데이터 준비

- 원본 데이터: `data/raw/adult.csv` — 32,561행 × 15열
- 정제 데이터: `data/processed/adult_cleaned_dropna.csv` — 30,139행 × 15열

### Pandas vs Polars 로딩 비교

- 행 수 일치: pandas=32,561, polars=32,561
- 결측치 총합 일치: pandas=4,262, polars=4,262
- 중복 행 수 일치: pandas=24, polars=24
- 로딩 시간(초): pandas=0.0258, polars=0.0056
- 두 결과 일치 여부: True

### 결측치·중복 행 처리 요약

- 원본: 32,561행
- 결측 행 제거: 2,399행
- 완전 중복 행 제거: 23행
- 최종 정제 데이터: 30,139행

### 컬럼별 결측치 요약

| column | missing_count | missing_ratio | dtype | unique_count |
| --- | --- | --- | --- | --- |
| occupation | 1843 | 5.66 | str | 14 |
| workclass | 1836 | 5.64 | str | 8 |
| native.country | 583 | 1.79 | str | 41 |

## 2. 시각화

![Income Class Distribution](reports/figures/income_distribution.png)

![Correlation Heatmap](reports/figures/correlation_heatmap.png)

![Income Rate by Category](reports/figures/categorical_income_rates.png)

성별·인종·혼인상태·근로형태·가족관계·학력별 고소득(>50K) 비율입니다. 아래 카이제곱 검정 결과와 함께 보면 어떤 변수가 소득과 실제로 관련이 깊은지 확인할 수 있습니다.

![Numeric Distributions by Income](reports/figures/numeric_distributions_by_income.png)

연령·교육연수·capital.gain(로그 스케일)·주당 근무시간의 분포를 소득 등급별로 비교합니다.

- 인터랙티브 차트(Plotly): `reports/interactive/hours_by_income.html` 파일을 브라우저로 열어 소득 등급별 근무시간 분포를 확인합니다.
- 인터랙티브 차트(Plotly): `reports/interactive/occupation_income_rate.html` 파일을 브라우저로 열어 직업별 고소득 비율을 확인합니다.

## 3. 통계 분석

- 데이터 크기: 30,139행 × 15열
- 소득 등급 비율: {'<=50K': 0.751, '>50K': 0.249}

### 소득 등급별 근무시간 t-test

**Welch independent two-sample t-test** (변수: `hours.per.week`)

- <=50K 그룹 평균: 39.352 (n=22,633)
- >50K 그룹 평균: 45.707 (n=7,506)
- t-statistic: -43.169744, p-value: < 1e-300
- 해석: p-value가 0.05보다 작으므로 두 소득 집단의 주당 근무시간 평균은 통계적으로 유의한 차이가 있다고 해석합니다.

### 기타 수치형 변수 t-test (소득 그룹 간 평균 비교)

hours.per.week와 같은 방식(Welch t-test)으로 나머지 수치형 변수도 소득 그룹 간 평균 차이를 검정한 결과입니다.

| variable | low_income_mean | high_income_mean | t_statistic | p_value_display | significant_at_0.05 |
| --- | --- | --- | --- | --- | --- |
| age | 36.6116 | 43.9602 | -49.477223 | < 1e-300 | True |
| fnlwgt | 190342.1468 | 188145.281 | 1.589295 | 1.120176e-01 | False |
| education.num | 9.6302 | 11.607 | -62.374008 | < 1e-300 | True |
| capital.gain | 149.032 | 3938.729 | -22.803856 | 2.332462e-111 | True |
| capital.loss | 53.4976 | 193.8023 | -19.629296 | 5.098131e-84 | True |

### 수치형 변수 왜도(Skewness)

0에 가까울수록 좌우 대칭이고, 절댓값이 클수록 한쪽으로 치우친 분포입니다. capital.gain·capital.loss는 대부분 0이고 일부만 큰 값을 가져 왜도가 매우 크게 나타납니다.

| variable | skewness |
| --- | --- |
| age | 0.529 |
| fnlwgt | 1.4601 |
| education.num | -0.3028 |
| capital.gain | 11.8981 |
| capital.loss | 4.5244 |
| hours.per.week | 0.3324 |

### 범주형 변수 카이제곱 독립성 검정

소득(income)과 각 범주형 변수가 통계적으로 독립인지(=관련이 없는지)를 카이제곱 검정으로 확인합니다. Cramér's V는 연관성의 강도를 0~1로 나타낸 지표로, 값이 클수록 소득과 관련이 깊은 변수입니다.

| feature | cramers_v | p_value_display | significant_at_0.05 |
| --- | --- | --- | --- |
| relationship | 0.4545 | < 1e-300 | True |
| marital.status | 0.4482 | < 1e-300 | True |
| education | 0.3674 | < 1e-300 | True |
| occupation | 0.3497 | < 1e-300 | True |
| sex | 0.2166 | 2.104167e-309 | True |
| workclass | 0.1632 | 3.492345e-170 | True |
| native.country | 0.1024 | 1.420813e-44 | True |
| race | 0.1005 | 1.150661e-64 | True |

## 4. ML Pipeline 결과

- 모델: CatBoostClassifier (sklearn Pipeline)
- 학습/테스트 데이터: 24,111 / 6,028행
- 정확도(Accuracy): 0.8703
- F1-score: 0.7179
- ROC-AUC: 0.9268
- 저장된 모델(Pipeline): `models/model_catboost.joblib`

![Model Evaluation](reports/figures/model_evaluation.png)

## 5. 한계 및 참고

- 결측 행 삭제 방식은 약 7% 데이터를 제거하므로 특정 집단이 과대/과소 대표될 수 있습니다. 자세한 내용은 `reports/adult_missing_report.txt`를 참고합니다.
- 통계 검정에서의 유의한 차이는 인과관계를 의미하지 않습니다.
- 본 보고서는 `scripts/generate_report.py`로 재생성할 수 있으며, 수치는 마지막 파이프라인 실행 시점 기준입니다.
