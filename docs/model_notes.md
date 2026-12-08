# 확률 예측 모델의 비교 기준

이 과제의 결과는 한 투구의 제구 성공 **확률**입니다. 순위와 함께 확률이 실제 성공 빈도에 얼마나 가까운지도 평가합니다. Brier는 확률과 정답의 제곱오차 평균이며, BSS는 평가 코호트의 관측 성공률만 예측하는 기준모델 대비 개선도를 나타냅니다. [공식 평가 산식](https://dacon.io/competitions/official/236743/overview/evaluation)

| 계열 | 이번 저장소의 실험 |
| --- | --- |
| Random Forest | 공식 패키지와 같은 투구 직전 입력으로 로컬 재학습 |
| LightGBM | 원본 → 경기 문맥 → 과거 거리 블록을 순서대로 비교. 거리 피처의 로그손실 및 제곱오차 학습 |
| CatBoost | 선수·팀·카운트의 범주형 입력과 이전 기간 Platt 보정 |
| TabM | MLP의 선형 가중치를 공유하는 4개 구성원. 각 구성원 확률을 평균하며 단일 MLP와 비교. [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html) |
| 구조적 확률 피처 | 시즌 내 이력과 실패 모드 피처로 학습한 로지스틱 모델. [기존 v7 구조](experiment_history.md) |

모델 학습, Platt 계수 학습, 최종 평가에 시간 순서가 다른 코호트를 사용합니다. 전체 표의 BSS는 2024년 90,000개 검증 행에서 계산합니다. 확률 보정 설정에 따라 결과가 달라져 원시 확률과 보정 후 확률을 함께 기록했습니다. [전체 결과](../reports/backtest.csv)

![CatBoost 확률 구간별 관측 성공률](../assets/calibration.png)

## 관련 표형 데이터 파운데이션 모델

TabICLv2와 TabPFN은 학습 예시를 컨텍스트에 넣어 새 행을 예측하는 사전학습 계열입니다. 위 실측은 대회 데이터로 직접 훈련한 모델의 비교이며, 두 파운데이션 모델의 논문을 참고 자료로 제공합니다. [TabICLv2 · ICML 2026](https://proceedings.mlr.press/v306/qu26a.html) · [TabPFN · Nature](https://www.nature.com/articles/s41586-024-08328-6)
