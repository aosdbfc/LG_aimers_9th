# 학습과 예제 추론 데이터

대회 배포 ZIP의 `data/`를 사용합니다. 공식 파일 설명의 열 구조를 유지한 상태에서 아래 위치에 둡니다.

| 파일 | 역할 |
| --- | --- |
| `train.csv` | 1,475,092행 × 49열. 투구 직전 정보와 `control_success` 정답 |
| `trackman_history.csv` | 2019–2024 Trackman 과거 투구. 카운트별 집계와 거리 피처 |
| `test.csv` | 온라인 예선 입출력 규격 확인용 5건 |
| `sample_submission.csv` | `row_id`, `control_success`와 행 순서 |

대회 데이터 이용 조건에 따라 공개 저장소에는 코드와 집계 실험 기록을 게시합니다. 로컬 노트북에서 생성되는 5행의 CSV는 추론 경로와 양식 검사에 사용합니다. 실제 평가 입력은 운영진 평가 서버에서 처리합니다. [공식 데이터 설명](https://dacon.io/competitions/official/236743/data)
