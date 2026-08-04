"""pytest 공통 설정.

pyproject.toml의 ``pythonpath = ["src"]``는 ``end2end_group4`` 패키지를
바로 import할 수 있게 해 주지만, 팀 규칙(``CONTRIBUTING.md``)상 실행
스크립트는 ``scripts/``에 둔다. 이 스크립트들의 함수를 재실행 없이 직접
단위 테스트하기 위해 ``scripts/``도 경로에 추가한다.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
