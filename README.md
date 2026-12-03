# minilab_studio

자율실험실(Self-Driving Lab) 프로젝트를 프로토타입에서 전체 파이프라인까지 한곳에 모아둔 저장소입니다.  
목적과 단계가 다른 두 개의 서브 프로젝트가 들어 있습니다.

| 폴더 | 한 줄 요약 | 핵심 구성 | 상세 문서 |
|---|---|---|---|
| **[`minilab_pipeline/`](minilab_pipeline/)** | 자연어 대화부터 가상 리허설, 사람 승인, PyLabRobot 실행, 온라인 보정까지 이어지는 **범용 자율실험실 풀 파이프라인** | `Qwen/Qwen3.5-4B` Multi-LoRA(SFT + Multi-Turn DAPO RL), `PFN-v3` + 5-세계관 World Model, 온라인 Conformal CI90, 임베드 PyLabRobot 96-well 뷰어 | [`minilab_pipeline/README.md`](minilab_pipeline/README.md) |
| **[`minilab_mvp/`](minilab_mvp/)** | 불완전한 초기 물리 모델이 소수의 실제 실험만으로 스스로 결함을 검증하고 구조를 고치는 **자가 진화형 가상실험실 Phase 1 프로토타입** | Base Physics(Edit Grammar), Student-t Residual GP, Drift Filter, 상시 유효 순차 증거($E_{j,n}$), Replication Gate | [`minilab_mvp/README.md`](minilab_mvp/README.md) |

---

## 1. `minilab_pipeline` — 범용 자율실험실 풀 파이프라인

실험 도메인이 바뀔 때마다 코드를 새로 짜지 않도록 변수(연속·정수·범주·SMILES), 목적함수, 제약조건을 `DomainSpecV2` JSON 하나로 분리했습니다. 두뇌(`Qwen/Qwen3.5-4B` Dual-LoRA)가 자연어 요청을 도구 호출로 바꾸고, 가상실험실(5-세계관 World Model + `PFN-v3`)에서 먼저 리허설과 신뢰구간을 계산한 뒤, 연구자가 승인 버튼을 눌러야만 실제 로봇이나 벤치 실험으로 넘어갑니다.

![minilab_pipeline 전체 아키텍처](minilab_pipeline/docs/images/architecture_minilab_pipeline.png)

### 실제 웹 UI 화면

1. **자연어 코파일럿 · 가상 리허설 · 사람 승인 게이트**: 채팅으로 실행을 요청하면 바로 돌리지 않고 예측값·90% 신뢰구간·제약 위험도를 먼저 계산해 승인 카드를 띄웁니다.
![리허설 및 승인 화면](minilab_pipeline/docs/images/01_rehearsal_approval.jpg)

2. **내장 PyLabRobot 96-Well 라이브 덱 & 프로토콜 코드**: 승인이 떨어지면 페이지 안에 임베드된 PyLabRobot 뷰어에서 팁 픽업·분주 과정을 확인하고, 생성된 Python 로봇 코드를 그대로 볼 수 있습니다.
![PyLabRobot 덱 및 코드](minilab_pipeline/docs/images/02_robot_pylabrobot.jpg)

3. **데이터 이력 · Conformal 보정 · 감사 로그**: 목적함수별 `Conformal z` / `CI90 Coverage`, SQLite 실험 이력(`robot` / `human` / `sim`), 승인·실행 감사 로그를 한 화면에서 관리합니다.
![데이터 이력 및 감사 로그](minilab_pipeline/docs/images/03_data_honesty_audit.jpg)

### 주요 벤치마크 요약

- **World Model (`PFN-v3` 10k steps GPU 사전학습, 공개 실데이터 10종, `N=20`)**: 10종 평균 Conformal CI90 커버리지 **87.0%** (목표 85~95%), `olympus_hplc`·`olympus_p3ht` 최저 RMSE, 6/10 데이터셋에서 Random 대비 낮은 Regret 기록 ([전체 리포트](minilab_pipeline/labworld/benchmarks/report.md)).
- **`Qwen/Qwen3.5-4B` Multi-Turn DAPO RL 실데이터 순차 평가 (`n_init=5, budget=10, seeds=2`)**:

| 실제 데이터셋 | `Random` | `LabWorld_v4_Planner` | **`Brain_Policy` (Qwen3.5-4B RL)** | **`Hybrid_Brain_WM`** |
|---|---:|---:|---:|---:|
| `direct_arylation_nature2021` | 0.2985 | 0.1324 | **0.1045 (1위, 8.0 steps)** | 0.1324 |
| `olympus_benzylation` | 0.0370 | **0.0000** | 0.0370 | **0.0000 (1위)** |
| `olympus_fullerenes` | 0.0232 | **0.0146 (1위)** | 0.0258 | 0.0276 |

### 학습된 모델 체크포인트 (Hugging Face Public)

- Proposer RL v2 (`Qwen/Qwen3.5-4B`): https://huggingface.co/suwonkim12345/minilab_full_pipeline-qwen3.5-4b-proposer-rl
- Chat Tools SFT (`Qwen/Qwen3.5-4B`): https://huggingface.co/suwonkim12345/minilab_full_pipeline-qwen3.5-4b-chat-tools
- World Model (`InContextLabPFNv3`): https://huggingface.co/suwonkim12345/minilab_full_pipeline-pfn-v3

---

## 2. `minilab_mvp` — 자가 진화형 가상실험실 (Phase 1)

`minilab_pipeline`의 바탕이 된 초기 프로토타입입니다. 현실 실험실에 끼어드는 Heavy-tailed 이상치(5~10%)와 세션 드리프트 때문에 물리 모델이 망가지지 않도록 **Fast Loop**(기준 시료 드리프트 차감 + Student-t Residual GP)과 **Slow Loop**(상시 유효 순차 증거 $E_{j,n}$ + 강제 반복 실험 Replication Gate)를 분리해 검증했습니다.

![minilab_mvp 전체 아키텍처](minilab_mvp/docs/images/architecture_minilab_mvp.png)

| 베이스라인 비교 | 단일 실행 진단 트레이스 |
|---|---|
| ![Baseline Comparison](minilab_mvp/results/baseline_comparison.png) | ![Single Run Diagnostics](minilab_mvp/results/single_run_diagnostics.png) |

세부 수식과 기술 배경은 [`minilab_mvp/SPEC.md`](minilab_mvp/SPEC.md)와 [`minilab_mvp/LabWorld_Technical_Overview.pdf`](minilab_mvp/LabWorld_Technical_Overview.pdf)에서 확인할 수 있습니다.

---

## 빠른 실행

원하는 서브 프로젝트 폴더로 들어가서 바로 실행하면 됩니다.

### `minilab_pipeline` 실행
```bash
cd minilab_pipeline
pip install -r requirements.txt

# GPU 서버 없이도 로컬 규칙 파서 + World Model v4로 바로 실행 가능
python -W ignore -m uvicorn labworld.web.server:app --host 127.0.0.1 --port 8000
```

### `minilab_mvp` 실행
```bash
cd minilab_mvp
pip install -r requirements.txt

# 메인 폐루프 / 베이스라인 비교 / 웹 UI
python scripts/run_loop.py
python scripts/evaluate_baselines.py
python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

---

## 저장소 구조

```text
minilab_studio/
├── README.md
├── .gitignore
├── minilab_pipeline/       # 범용 자율실험실 풀 파이프라인 (v4)
│   ├── README.md
│   ├── requirements.txt
│   ├── docs/images/        # 아키텍처 도식화 + 웹 UI 스크린샷 3장
│   ├── labworld/           # domain, world_model, brain, execution, rl, benchmarks, web, weights, tests
│   └── notebooks/          # Colab GPU 학습/서빙 노트북 (01~04)
└── minilab_mvp/            # 자가 진화형 가상실험실 프로토타입 (Phase 1)
    ├── README.md
    ├── SPEC.md
    ├── LabWorld_Technical_Overview.pdf
    ├── docs/images/        # Phase 1 아키텍처 도식화
    ├── agent/ configs/ data/ env/ evolution/ models/ results/ scripts/ tests/ web/
```
