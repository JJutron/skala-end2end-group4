"""SKALA Group 4 — Adult Census Income 분석 프로젝트의 단일 실행 진입점.

팀원별로 나뉘어 있던 스크립트(결측치 처리, EDA, 모델 학습, 리포트 생성 등)를
아래 순서로 그대로 이어 붙여 실행한다. 각 단계는 이전 단계가 만든 파일
(정제 데이터, 통계 결과, 모델 지표 등)을 그대로 입력으로 사용하므로, 이 파일
하나만 실행하면 "결측치·중복 처리 → EDA/통계/시각화 → Pipeline 학습 → report.md
자동 생성"까지 경로가 끊기지 않고 이어진다.

단계:
    1. scripts/verify_data.py                  — 원본 데이터 체크섬 검증
    2. scripts/compare_loaders.py               — Pandas vs Polars 로딩 결과 비교
    3. scripts/adult_missing_value_analysis.py  — 결측치·중복 행 처리, 정제 데이터 생성
    4. scripts/run_eda.py                       — 정제 데이터 기반 EDA·통계·시각화
    5. scripts/train_catboost.py                — sklearn Pipeline 학습, 모델/지표 저장
    6. scripts/generate_report.py               — report.md 자동 생성

실행 방법:
    저장소 루트에서 ``python main.py``
    (사전에 ``pip install -r requirements.txt``로 의존성을 설치해야 한다.)
"""

import importlib.util
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# 실행 순서 = 데이터 의존 관계 순서. 뒤 단계는 항상 앞 단계의 산출물을 입력으로 쓴다.
STEPS = [
    "verify_data",
    "compare_loaders",
    "adult_missing_value_analysis",
    "run_eda",
    "train_catboost",
    "generate_report",
]


def _run_step(name: str) -> None:
    """scripts/<name>.py를 모듈로 읽어와 main()을 호출한다.

    각 스크립트는 ``python scripts/<name>.py``로 독립 실행도 가능해야 하므로,
    서브프로세스 대신 모듈로 로드해 함수만 호출한다(``if __name__ == "__main__"``
    블록은 모듈 이름이 ``__main__``이 아니므로 실행되지 않는다).

    Args:
        name: ``scripts/`` 아래 확장자를 뺀 스크립트 파일명.

    Raises:
        SystemExit: 해당 단계가 실패했을 때(0이 아닌 값을 반환했을 때).
    """
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    module: types.ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    result = module.main()
    # verify_data.main()은 성공 시 0, 실패 시 1을 반환한다. 나머지 단계는 None을 반환한다.
    if result:
        raise SystemExit(f"[{name}] 실패로 파이프라인을 중단합니다 (exit code {result}).")


def main() -> None:
    """전체 파이프라인을 STEPS 순서대로 실행한다."""
    for step_name in STEPS:
        print(f"\n{'=' * 60}\n[STEP] {step_name}\n{'=' * 60}")
        _run_step(step_name)

    print(f"\n{'=' * 60}\n전체 파이프라인 실행 완료. report.md를 확인하세요.\n{'=' * 60}")


if __name__ == "__main__":
    sys.exit(main())
