# SPEC.md — Self-Evolving Virtual Laboratory (Phase 1 MVP)

## 1. Project Goal
자율 실험실(SDL)의 RSI(재귀적 자기개선) 루프에서 발생하는 **실제 실험 병목**을 해결하기 위한 **자가 진화형 가상 실험실(Self-Evolving Virtual Lab)**의 Phase 1 최소 기능 프로토타입(MVP)을 구축한다.

- **핵심 목표:** 불완전한 초기 가상 실험실(월드모델)을 활용해 저비용 가상 리허설을 수행하되, 극소수의 실제 실험 결과로 오차를 즉각 보정(Fast Loop)하고, 현실의 지저분한 노이즈(이상치·드리프트)에 속지 않으면서 진짜 물리적 결함이 확인될 때만 모델 구조를 진화(Slow/Structural Loop)시키는 폐루프를 검증한다.
- **참고 개념:** *Learning to Outgrow a Theory* (ICLR 2027)의 상시 유효 순차 증거($E_{j,n}$) 기반 모델 클래스 기각 및 반증 실험 설계.

---

## 2. System Architecture (Phase 1 Scope)

실제 Wet-lab 대신 **현실 노이즈와 숨은 물리 법칙이 주입된 고정밀 오라클 시뮬레이터**를 '실제 실험실' 대역으로 사용하여 알고리즘의 유효성을 검증한다.

### 2.1. Simulated Real Wet-Lab (`env/wetlab_oracle.py`)
- **Ground Truth Physics:** 초기 가상 실험실이 모르는 **숨은 메커니즘(Missing Mechanism)**을 포함한다.
  - 예: 기본 선형/다항 반응 + 고농도/고온 구간에서의 **비선형 포화(Hill-style saturation)** 또는 **교호작용(Interaction) 항**.
- **Realistic Noise Model (현실 오차 모사):**
  1. **Heavy-tailed Outliers:** 일정 확률(예: 5~10%)로 시료 오염·피펫 오류를 모사하는 극단적 이상치 발생.
  2. **Session Drift (Hidden Confounder):** 라운드(세션)가 진행됨에 따라 습도·시약 노화 등으로 인해 전체 측정값이 서서히 이동하는 바이어스 추가.
  3. **Standard Reference Assay:** 매 세션 시작 시 기준 시료($x_{\text{ref}}$)를 측정할 수 있는 인터페이스 제공(드리프트 추정용).

### 2.2. Virtual Laboratory / World Model (`models/world_model.py`)
- **Base Model (초기 이론):** 숨은 메커니즘이 누락된 불완전한 물리 모델(또는 사전학습 대리모델).
- **Session Context Filter:** 매 세션의 기준 시료($x_{\text{ref}}$) 관측값을 이용해 세션 드리프트($\hat{b}_{\text{session}}$)를 추정하고 측정값에서 차감.
- **Fast Loop (Tier 1 — 즉각 오차 보정):**
  - Base Model의 가중치는 고정한 채, 드리프트가 제거된 실제 실험값과 기본 예측값의 **잔차($r = y_{\text{real\_corr}} - \hat{y}_{\text{base}}$)**만 학습.
  - **구현:** 이상치에 강건한 **Student-t 우도 기반 Residual GP (GPyTorch/BoTorch)** 또는 **Residual TabPFN** (비교 실험 가능하도록 모듈화).
  - 출력: 보정된 예측 평균($\mu_{\text{total}}$) 및 인식적 불확실성($\sigma_{\text{total}}$).

### 2.3. Dual-Purpose Experiment Selector (`agent/selector.py`)
가상 실험실 내에서 대량의 후보(예: 1,000개)를 리허설한 뒤, 실제 실험 예산(예: 라운드당 2~4개)을 다음 두 슬롯으로 나누어 배정한다.
1. **Optimization Slot (최적화):** 목표 물성 달성 확률이 높은 후보 선택 (Batch BO: qNEI 또는 UCB).
2. **Falsification Slot (반증):** 현재 모델 클래스의 단일 공유 파라미터로 설명하기 어렵거나, 후보 구조 수정안($m$)과 현재 모델의 예측이 가장 크게 충돌하는 영역(사각지대)을 타격하는 실험 선택.

### 2.4. Evolution & Defense Engine (`evolution/revision_gate.py`)
1. **Anytime-Valid Sequential Evidence ($E_{j,n}$):**
   - 관측치가 쌓일 때마다 현재 모델 클래스에 대한 순차 증거 $E_{j,n}$를 계산(강건한 Student-t 우도 적용).
   - 오기각률 상한 $\alpha = 0.05$ 기준, $E_{j,n} \ge 1/\alpha_j$ 도달 시 "구조적 결함 의심" 알람 발생.
2. **Replication Gate (재현성 검증 방어막):**
   - 알람이 울려도 즉시 모델을 수정하지 않음.
   - 오차가 가장 컸던 프로토콜에 대해 **반복 실험(Replicate, 1~2회)**을 강제 예약.
   - 반복 실험에서도 동일한 방향의 오차가 재현되면 **진짜 물리적 결함**으로 확정, 재현되지 않으면 **일회성 이상치(Outlier)**로 폐기.
3. **Structural Revision (Tier 3 — 구조 진화):**
   - 재현성 게이트를 통과하면, 후보 편집 문법(예: 포화 항 추가, 교호작용 항 추가, 누락 변수 편입) 중 누적 데이터를 가장 잘 설명하는 구조로 Base Model 클래스를 개정하고 Fast Loop 잔차 모델을 초기화(Reset).

---

## 3. Proposed Directory Structure

```text
labworld-mvp/
├── SPEC.md
├── pyproject.toml / requirements.txt
├── configs/
│   └── default.yaml          # 예산, 노이즈 비율, 드리프트, alpha 등 하이퍼파라미터
├── env/
│   ├── __init__.py
│   └── wetlab_oracle.py      # 숨은 메커니즘 + 이상치 + 세션 드리프트 포함 오라클
├── models/
│   ├── __init__.py
│   ├── base_physics.py       # 수정 가능한 구조 문법(Edit Grammar) 및 Base Model
│   ├── residual_gp.py        # Fast Loop: Student-t Residual GP
│   └── drift_filter.py       # 기준 시료 기반 세션 드리프트 보정기
├── agent/
│   ├── __init__.py
│   └── selector.py           # Optimization + Falsification 이중 목적 실험 선택기
├── evolution/
│   ├── __init__.py
│   ├── evidence.py           # Anytime-valid 순차 증거(E_jn) 계산
│   └── revision_gate.py      # Replication Gate + 구조 개정 로직
├── scripts/
│   ├── run_loop.py           # 메인 RSI 폐루프 실행 스크립트
│   └── evaluate_baselines.py # 베이스라인 비교 실험 및 시각화
└── results/                  # 실험 로그, 플롯 저장
```
