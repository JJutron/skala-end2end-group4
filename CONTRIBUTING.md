# 팀 협업 가이드

## 처음 한 번

```bash
git clone git@github.com:JJutron/skala-end2end-group4.git
cd skala-end2end-group4
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_data.py
```

SSH 키를 등록하지 않았다면 HTTPS 주소로 clone할 수 있습니다.

## 작업 시작

```bash
git switch main
git pull --ff-only
git switch -c feature/eda
```

브랜치 예시는 `feature/data-cleaning`, `feature/visualization`,
`feature/statistics`, `feature/ml-pipeline`, `feature/report`입니다.

## 커밋과 Pull Request

- 한 커밋에는 하나의 목적만 담습니다.
- 다른 팀원의 원본 노트북을 덮어쓰지 않습니다.
- 생성 파일을 올리기 전에 개인정보나 로컬 절대경로가 포함되지 않았는지 확인합니다.
- PR 본문에 변경 내용, 실행 명령, 실행 결과, 남은 작업을 적습니다.
- `main`에는 직접 push하지 않고 Pull Request로 병합합니다.

```bash
git add <변경한 파일>
git commit -m "feat: add exploratory data analysis"
git push -u origin feature/eda
```

## 충돌을 줄이는 역할 분담

| 작업 | 기본 위치 |
|---|---|
| Pandas·Polars 전처리 | `src/end2end_group4/data.py` |
| EDA·통계 검정 | `src/end2end_group4/analysis.py` |
| Seaborn·Plotly | `src/end2end_group4/visualization.py` |
| ML Pipeline·평가 | `src/end2end_group4/modeling.py` |
| 보고서 자동화 | `src/end2end_group4/reporting.py` |
| 실험 기록 | `notebooks/<담당자>-<주제>.ipynb` |
