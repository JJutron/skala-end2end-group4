"""파이프라인 산출물을 모아 프로젝트 루트에 report.md를 자동 생성한다.

실행 방법:
    저장소 루트에서 ``python scripts/generate_report.py``
    (결측치 처리 → EDA → 모델 학습 단계가 먼저 실행되어 있어야 한다.
    한 번에 실행하려면 저장소 루트에서 ``python main.py``를 사용한다.)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from end2end_group4 import config  # noqa: E402
from end2end_group4.reporting import build_report_markdown  # noqa: E402


def main() -> None:
    markdown = build_report_markdown()
    config.REPORT_MD_PATH.write_text(markdown, encoding="utf-8")
    print(f"보고서 생성 완료: {config.REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
