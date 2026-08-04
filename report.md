# SKALA Group 4 — Adult Census Income 분석 보고서

이 보고서는 `python main.py` 실행 결과를 바탕으로 자동 생성되었습니다.

## 1. 데이터 준비

- 원본 데이터: `data/raw/adult.csv` — 32,561행 × 15열
- 정제 데이터: `data/processed/adult_cleaned_dropna.csv` — 30,139행 × 15열

### Pandas vs Polars 로딩 비교

- 행 수 일치: pandas=32,561, polars=32,561
- 결측치 총합 일치: pandas=4,262, polars=4,262
- 중복 행 수 일치: pandas=24, polars=24
- 로딩 시간(초): pandas=0.0386, polars=0.0263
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

- 인터랙티브 차트(Plotly): `reports/interactive/hours_by_income.html` 파일을 브라우저로 열어 확인합니다.

## 3. 통계 분석

- 데이터 크기: 30,139행 × 15열
- 소득 등급 비율: {'<=50K': 0.751, '>50K': 0.249}

**Welch independent two-sample t-test** (변수: `hours.per.week`)

- <=50K 그룹 평균: 39.352 (n=22,633)
- >50K 그룹 평균: 45.707 (n=7,506)
- t-statistic: -43.169744, p-value: < 1e-300
- 해석: p-value가 0.05보다 작으므로 두 소득 집단의 주당 근무시간 평균은 통계적으로 유의한 차이가 있다고 해석합니다.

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
