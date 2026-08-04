# 데이터 안내

## 원본 데이터

- 파일: `raw/yellow_tripdata_2026-05.parquet`
- 크기: 69,699,174 bytes(약 66.5 MiB)
- 형태: 4,090,836행 × 20열
- SHA-256: `9aa5a1609e2bf07d9051b7d530de05b1019e12a560ecb2c59c137c8b3a8b6750`
- 출처: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- 직접 다운로드: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2026-05.parquet

`raw/` 파일은 수정하지 않습니다. 정제·샘플링한 데이터는 `processed/`에 생성하고,
재현 가능한 코드로 다시 만들 수 있게 합니다.

## 분석 전 확인할 품질 문제

- 승차 시각 범위 밖의 레코드가 포함되어 있으므로 2026년 5월 기준 필터가 필요합니다.
- 음수 요금·팁·통행료와 매우 큰 거리·금액이 있으므로 이상치 기준을 명시해야 합니다.
- `passenger_count`, `RatecodeID`, `store_and_fwd_flag`, `congestion_surcharge`,
  `Airport_fee`에는 결측치가 있습니다.
- 결제 완료 후 확정되는 컬럼을 예측 입력에 사용하면 데이터 누수가 발생할 수 있습니다.

원본이 손상되지 않았는지는 저장소 루트에서 다음 명령으로 확인합니다.

```bash
python scripts/verify_data.py
```
