![블루아워 야구장의 투구 장면을 표현한 표지](assets/pitch-command.jpg)

# LG AIMERS 9기 | 투구 제구 성공 확률 예측

투구 직전의 경기 상황과 과거 이력으로 한 공의 제구 성공 확률을 예측합니다. 공식 Random Forest 베이스라인부터 시즌 내 이력 분해, Command Index, 과거 Trackman 거리 피처와 TabM 계열까지 정리했습니다. [대회 개요](https://www.dacon.io/competitions/official/236743/overview/description)

[기존 실험 기록](docs/experiment_history.md) · [야구 도메인과 거리 피처](docs/pitch_geometry.md) · [모델 비교](docs/model_notes.md) · [결과 CSV](reports/backtest.csv)

## EDA에서 모델로

전체 학습 데이터 **1,475,092행**의 제구 성공률은 **52.38%**였습니다. 2019년 **56.47%**에서 2024년 **48.61%**까지 시즌별 수준이 달랐고, 투수 792행과 타자 830행은 이전 관측 수가 0이었습니다. 시즌 순서 검증과 이력 표본 수에 따른 수축을 설계한 근거입니다. [EDA](notebooks/00_eda.ipynb)

![2019–2024 시즌별 관측 제구 성공률](assets/season_drift.png)

| 관측 또는 야구 맥락 | 피처와 검증 실험 |
| --- | --- |
| 카운트와 득점권에 따라 볼·스트라이크의 비용이 달라짐 | 볼·스트라이크 조합, 2·3루 점유, 후반 접전과 LI |
| 커리어 평균은 최근 폼과 여러 시즌의 성과가 섞인 값 | 누적 사건 수에서 이전 시즌 기록을 빼고, 표본 수에 맞춰 시즌 내 비율 수축 |
| 같은 총 무브먼트라도 공이 움직인 방향이 다름 | 과거 수평·수직 성분의 피타고라스 거리와 원형 방향, 릴리스 위치 분산, 구속 차 |
| 제구력은 구종의 선택과 상대에 따라 달리 드러남 | 구종 사용 비율의 엔트로피, 투타 손잡이 조합 및 기존 구종별 기대 제구력 |

![과거 투구 무브먼트의 수평·수직 성분과 합성 크기](assets/break_geometry.png)

## 기존 실험에서 발전한 설계

당시 **126개 피처** 실험에서 시즌 내 제구를 나타낸 `p_cmd`의 Gain 비중은 **24.48%**였습니다. 시즌 내 기록 분리, 구종 선택 비중을 곱한 기대 제구력, LightGBM 다중 seed 앙상블로 이어졌습니다. 2024년 fold에서 Trackman 선수 매핑 기반 물리 피처를 넣은 당시 실험은 **814.3 → 791.2**를 기록했습니다. 기존 코드와 설계 결정을 아카이브에 남겼습니다. [실험 이력](docs/experiment_history.md) · [v7 추론 코드](archive/v7_inference.py)

## 동일한 2024년 검증

과거 순서대로 학습한 뒤 2023년의 마지막 두 경기 월을 보정에 사용하고, 2024년 홀드아웃을 평가했습니다. 학습 180,000행, 보정 최대 36,000행, 검증 90,000행을 고정 seed로 추출했습니다. Brier는 낮을수록, BSS는 높을수록 좋습니다. BSS의 기준은 홀드아웃 자체의 관측 성공률입니다. [공식 평가 기준](https://dacon.io/competitions/official/236743/overview/evaluation)

| 모델 | Brier ↓ | BSS ↑ |
| --- | ---: | ---: |
| 학습기 평균 성공률 | 0.25218 | -0.00952 |
| Random Forest | 0.24920 | 0.00240 |
| LightGBM · 원본 | 0.25329 | -0.01399 |
| LightGBM · 경기 문맥 | 0.25345 | -0.01464 |
| LightGBM · 문맥 + 과거 거리 | 0.25338 | -0.01433 |
| LightGBM · 과거 거리 + 제곱오차 | 0.25285 | -0.01220 |
| CatBoost · 경기 문맥 | 0.24835 | 0.00577 |
| 단일 MLP | 0.25065 | -0.00341 |
| TabM 계열 | 0.24970 | 0.00039 |
| YTD + Command Prior | 0.24814 | 0.00665 |

이번 코호트에서 **YTD + Command Prior의 BSS는 0.00665**였습니다. 거리 피처는 2024년 검증 행 **100%**에 결합됐고, LightGBM의 문맥 피처에 추가했을 때 BSS가 **−0.01464 → −0.01433**으로 변했습니다. 단일 MLP와 TabM 계열, Platt 보정 전후, 제곱오차 실험을 포함한 나머지 지표는 전체 결과 CSV에서 확인할 수 있습니다. [전체 결과](reports/backtest.csv) · [피처 중요도](reports/lightgbm_feature_importance.csv)

## 노트북

| 노트북 | 내용 |
| --- | --- |
| [00 · EDA](notebooks/00_eda.ipynb) | 시즌 변화, 카운트·결측·cold-start, Trackman 집계 |
| [01 · Random Forest](notebooks/01_random_forest.ipynb) | 공식 베이스라인 입력으로 로컬 재학습, 평균 성공률 비교 |
| [02 · LightGBM](notebooks/02_lightgbm.ipynb) | 원본·문맥·거리 피처 비교, Logloss·MSE, Gain |
| [03 · CatBoost](notebooks/03_catboost.ipynb) | 범주형 입력과 Platt 보정, reliability plot |
| [04 · TabM](notebooks/04_tabm.ipynb) | 단일 MLP와 가중치를 공유하는 4개 구성원 비교 |
| [05 · Command Priors](notebooks/05_command_priors.ipynb) | 시즌 내 누적 기록 분해와 실패 모드 기반 확률 모델 |

Python 3.10+에서 `python -m pip install -r requirements.txt`를 실행하고, 공식 CSV를 `data/`에 둡니다. 각 노트북을 위에서부터 실행하면 지표와 5행의 예제 제출 CSV가 `runs/`에 만들어집니다. [데이터 배치](data/README.md)

<sub>표지 이미지는 프로젝트를 위해 생성한 야구장 삽화입니다.</sub>
