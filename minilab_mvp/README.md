# minilab_mvp

자율실험실(SDL)에서 실제 Wet-Lab 실험이 너무 비싸고 느린 문제를 풀어보려고 만든 **Phase 1 자가 진화형 가상실험실(Self-Evolving Virtual Lab) 프로토타입**입니다.

초기 물리 모델(Base Physics)이 불완전한 상태에서 가상 리허설을 먼저 돌리고, 소수의 실제 오라클 실험으로 잔차를 바로 보정합니다(Fast Loop). 현실 실험실에는 피펫 오류 같은 **이상치(Outlier)** 와 습도·시약 노화로 생기는 **세션 드리프트(Session Drift)** 가 항상 섞여 들어오는데, 여기에 속아서 모델 구조를 망가뜨리지 않고 **상시 유효 순차 증거($E_{j,n}$)와 반복 실험 검증(Replication Gate)** 을 통과한 진짜 물리적 결함일 때만 모델 구조 자체를 개정하도록 만들었습니다.

![minilab_mvp 전체 아키텍처](docs/images/architecture_minilab_mvp.png)

---

## 핵심 아이디어와 동작 방식

1. **현실 노이즈 오라클 & 드리프트 보정 (`env/wetlab_oracle.py`, `models/drift_filter.py`)**
   - 초기 가상실험실이 모르는 숨은 메커니즘(Hill 포화, 변수 교호작용 등)을 오라클 안에 심어 두었습니다.
   - 여기에 5~10% 확률로 터지는 Heavy-tailed 이상치와 라운드마다 조금씩 밀리는 세션 드리프트를 섞고, 매 라운드 기준 시료($x_{\text{ref}}$)를 측정해 바이어스를 먼저 덜어냅니다.
2. **Fast Loop — 이상치에 덜 흔들리는 즉각 보정 (`models/base_physics.py`, `models/residual_gp.py`)**
   - 기본 물리 모델은 고정해 두고, 드리프트가 제거된 실측값과의 잔차만 **Student-t 우도 기반 Residual GP**로 학습해 예측 평균과 불확실성을 빠르게 보정합니다.
3. **이중 목적 실험 선택기 (`agent/selector.py`)**
   - 가상실험실 안에서 후보 1,000개 이상을 먼저 리허설한 뒤, 제한된 실제 실험 슬롯을 둘로 나눠 씁니다.
   - **Optimization Slot**: 목표 물성이 높게 나올 만한 후보를 고릅니다.
   - **Falsification Slot**: 현재 모델 클래스의 사각지대나 구조 수정안과 예측이 가장 크게 부딪히는 지점을 의도적으로 찌릅니다.
4. **Slow Loop — 순차 증거 & Replication Gate (`evolution/evidence.py`, `evolution/revision_gate.py`)**
   - 누적 오차로 상시 유효 순차 증거($E_{j,n}$)를 계산하다가 임계값($1/\alpha$)을 넘으면 경보를 띄웁니다.
   - 경보가 떠도 바로 구조를 뜯어고치지 않고 오차가 가장 컸던 조건을 **강제로 반복 실험(Replicate)** 합니다. 같은 방향 오차가 다시 나오면 진짜 누락 법칙으로 확정해 `Base Physics`에 포화·교호작용 항을 추가하고 잔차 GP를 리셋하며, 재현되지 않으면 일회성 이상치로 버립니다.

세부 수식과 설계 배경은 [`SPEC.md`](SPEC.md)와 [`LabWorld_Technical_Overview.pdf`](LabWorld_Technical_Overview.pdf)에 정리되어 있습니다.

---

## 실험 결과 미리보기

`results/` 폴더 안에 베이스라인 비교와 단일 실행 진단 그래프가 들어 있습니다.

| 베이스라인 비교 | 단일 실행 진단 트레이스 |
|---|---|
| ![Baseline Comparison](results/baseline_comparison.png) | ![Single Run Diagnostics](results/single_run_diagnostics.png) |

---

## 실행 방법

```bash
pip install -r requirements.txt

# 메인 RSI 폐루프 실행
python scripts/run_loop.py

# 베이스라인 비교 실험
python scripts/evaluate_baselines.py

# 인터랙티브 가상실험실 웹 UI 실행 (http://127.0.0.1:8000)
python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

---

## 폴더 구조

```text
minilab_mvp/
├── README.md
├── SPEC.md
├── LabWorld_Technical_Overview.pdf
├── pyproject.toml
├── requirements.txt
├── docs/images/  # 전체 아키텍처 도식화 이미지
├── agent/        # Optimization/Falsification 선택기, LLM 과학자 에이전트
├── configs/      # 예산·노이즈·드리프트·alpha 설정
├── data/         # 공개 실데이터 (direct_arylation_nature2021.csv 등)
├── env/          # 숨은 물리 법칙·이상치·드리프트 오라클
├── evolution/    # 순차 증거(E_jn) 및 Replication Gate
├── models/       # Base Physics(Edit Grammar), Student-t Residual GP, Drift Filter
├── results/      # 실험 로그 및 비교 플롯
├── scripts/      # 폐루프 실행 및 베이스라인 평가 스크립트
├── tests/        # 단위 테스트
└── web/          # FastAPI 서버 및 웹 프론트엔드
```
