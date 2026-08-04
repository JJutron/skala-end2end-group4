# 데이터 안내

## 원본 데이터

- 파일: `raw/adult.csv`
- 형태: 32,561행 × 15열
- SHA-256: `250e154ed75714ae57a564926d66c6319cd6aac1bcd32774cc76841a88d74e53`
- 출처: https://archive.ics.uci.edu/dataset/2/adult

`raw/` 파일은 수정하지 않습니다. 정제·샘플링한 데이터는 `processed/`에 생성하고,
재현 가능한 코드로 다시 만들 수 있게 합니다.

## 분석 전 확인할 품질 문제

- `workclass`, `occupation`, `native.country`의 `?`를 결측값으로 처리해야 합니다.
- 결측 행 삭제 전후의 데이터 손실과 income 분포 변화를 확인해야 합니다.
- 완전 중복 행이 24건 있습니다(`df.duplicated().sum()`). 결측 행 제거 이후
  남는 23건을 추가로 제거합니다(`scripts/adult_missing_value_analysis.py`).
- 정제 데이터와 제거된 행은 `processed/`에 분리하여 재현 가능하게 관리합니다.

원본이 손상되지 않았는지는 저장소 루트에서 다음 명령으로 확인합니다.

```bash
python scripts/verify_data.py
```
