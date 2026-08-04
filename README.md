# SKALA End-to-End Data Analysis — Group 4

NYC TLC의 2026년 5월 Yellow Taxi 운행 데이터를 Pandas와 Polars로 준비하고,
EDA·시각화·통계 검정·머신러닝 Pipeline·자동 보고서 생성을 수행하는 팀 프로젝트입니다.

## 빠른 시작

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_data.py
```

Windows PowerShell에서는 가상환경 활성화 명령으로
`.venv\Scripts\Activate.ps1`을 사용합니다.

## 프로젝트 구조

```text
.
├── data/
│   ├── raw/                 # 수정하지 않는 원본 Parquet
│   └── processed/           # 전처리 후 생성되는 데이터
├── notebooks/               # 탐색 및 실험용 노트북
├── src/end2end_group4/      # 재사용 가능한 분석 코드
├── tests/                   # 데이터·전처리·모델 테스트
├── models/                  # joblib 모델 파일
├── reports/
│   ├── figures/             # Seaborn 정적 차트
│   └── interactive/         # Plotly HTML 차트
├── scripts/                 # 실행·검증 스크립트
└── report.md                # 최종 분석 보고서(구현 단계에서 자동 생성)
```

폴더별 자세한 규칙은 [data/README.md](data/README.md),
[notebooks/README.md](notebooks/README.md), [CONTRIBUTING.md](CONTRIBUTING.md)를 참고하세요.

## 팀 작업 원칙

1. 원본 데이터는 `data/raw/`에서 수정하지 않습니다.
2. 각 작업은 `feature/<주제>` 브랜치에서 진행합니다.
3. 노트북에만 로직을 두지 않고 재사용 코드는 `src/end2end_group4/`로 옮깁니다.
4. 결과 이미지·모델·`report.md`는 제출 전 저장소에 포함합니다.
5. Pull Request에는 실행 방법과 확인한 결과를 적고 한 명 이상 리뷰 후 병합합니다.

## 과제 체크리스트

- [ ] Pandas와 Polars 로딩 결과 비교 및 결측치·중복 처리
- [ ] 기본 EDA와 기술통계 출력
- [ ] 제목·축 레이블이 있는 Seaborn 정적 차트
- [ ] Plotly 인터랙티브 차트
- [ ] 상관계수와 독립표본 t-test, p-value 해석
- [ ] `sklearn.pipeline.Pipeline` 기반 전처리·모델 학습
- [ ] 정확도·F1 등 평가 지표 출력 및 `joblib` 모델 저장
- [ ] 분석 결과를 `report.md`로 자동 생성
- [ ] 최종 실행 화면 캡처 및 PDF 정리

## 데이터 출처

- NYC TLC Trip Record Data: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- Yellow Taxi Data Dictionary: https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf
