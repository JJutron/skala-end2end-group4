# SKALA End-to-End Data Analysis — Group 4

Adult Census Income 데이터로 EDA·시각화·통계 검정·머신러닝 Pipeline·자동 보고서 생성을 수행하는 팀 프로젝트입니다.

## 빠른 시작

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

`main.py` 하나로 아래 단계가 순서대로 전부 실행됩니다. 개별 단계만 실행하려면 같은 순서로 `scripts/` 안의 스크립트를 하나씩 실행하면 됩니다.

| 순서 | 스크립트 | 역할 |
|---|---|---|
| 1 | `verify_data.py` | 원본 체크섬 검증 |
| 2 | `compare_loaders.py` | Pandas·Polars 로딩 비교 |
| 3 | `adult_missing_value_analysis.py` | 결측치·중복 처리 |
| 4 | `run_eda.py` | EDA·시각화·통계 |
| 5 | `train_catboost.py` | Pipeline 학습·평가 |
| 6 | `generate_report.py` | `report.md` 생성 |

## 프로젝트 구조

```text
.
├── main.py                    # 전체 파이프라인 실행 진입점
├── data/
│   ├── raw/                   # 원본 CSV (수정 금지)
│   └── processed/             # 정제 데이터 (자동 생성)
├── notebooks/                 # 탐색·실험용 노트북
├── src/end2end_group4/
│   ├── config.py           # 경로·컬럼 스키마 단일 소스
│   ├── data.py             # Pandas·Polars 로딩/비교
│   ├── analysis.py         # EDA 요약, 상관계수, t-test
│   ├── visualization.py    # Seaborn·Plotly 차트
│   └── reporting.py        # report.md 조립
├── scripts/                    # 파이프라인 단계별 실행 스크립트
├── tests/                      # pytest 검증 스위트
├── models/                     # 저장된 sklearn Pipeline(.joblib)
├── reports/
│   ├── figures/             # Seaborn 정적 차트
│   ├── interactive/         # Plotly HTML 차트
│   ├── logs/                # 실행 로그
│   └── tables/              # 통계·결측치·모델 지표(JSON/CSV)
└── report.md                   # 자동 생성 분석 보고서
```

자세한 규칙: [data/README.md](data/README.md) · [notebooks/README.md](notebooks/README.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

## 팀 작업 원칙

1. 원본 데이터는 `data/raw/`에서 수정하지 않습니다.
2. 각 작업은 `feature/<주제>` 브랜치에서 진행합니다.
3. 노트북에만 로직을 두지 않고 재사용 코드는 `src/end2end_group4/`로 옮깁니다.
4. 결과 이미지·모델·`report.md`는 제출 전 저장소에 포함합니다.
5. PR에는 실행 방법과 결과를 적고 한 명 이상 리뷰 후 병합합니다.
6. 여러 팀원의 브랜치를 한 번에 합칠 때는 `main`에서 `integration/<주제>` 통합 브랜치를 새로 파서 각 `feature/<주제>` 브랜치를 그 안에서 병합합니다. 테스트(`pytest`, `python main.py`)까지 통과해 문제가 없는 것을 확인한 뒤에만 `main`으로 병합·push합니다.

## 과제 체크리스트

- [x] Pandas·Polars 로딩 비교 및 결측치·중복 처리
- [x] 기본 EDA와 기술통계 출력
- [x] 제목·축 레이블이 있는 Seaborn 정적 차트
- [x] Plotly 인터랙티브 차트
- [x] 상관계수와 독립표본 t-test, p-value 해석
- [x] `sklearn.pipeline.Pipeline` 기반 전처리·모델 학습
- [x] 정확도·F1 등 평가 지표 출력 및 `joblib` 모델 저장
- [x] 분석 결과를 `report.md`로 자동 생성
- [ ] 최종 실행 화면 캡처 및 PDF 정리

## 데이터 출처

- UCI Adult 데이터셋: https://archive.ics.uci.edu/dataset/2/adult
