"""Verify that the shared source dataset exists and matches the agreed checksum."""

from __future__ import annotations

import hashlib
from pathlib import Path


EXPECTED_SHA256 = "9aa5a1609e2bf07d9051b7d530de05b1019e12a560ecb2c59c137c8b3a8b6750"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "yellow_tripdata_2026-05.parquet"


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file checksum without loading the entire dataset into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if not DATA_PATH.is_file():
        print(f"데이터 파일이 없습니다: {DATA_PATH}")
        return 1

    actual = sha256(DATA_PATH)
    if actual != EXPECTED_SHA256:
        print(f"체크섬 불일치\n예상: {EXPECTED_SHA256}\n실제: {actual}")
        return 1

    print(f"데이터 확인 완료: {DATA_PATH.name} ({DATA_PATH.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
