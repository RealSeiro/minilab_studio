# minilab_pipeline

자연어로 실험 조건을 물어보고 가상 리허설을 돌린 뒤, 연구자가 직접 승인하면 로봇이나 벤치 실험으로 넘기고 실측값으로 모델까지 다시 보정하는 **범용 자율실험실 파이프라인**입니다.

실험 도메인이 바뀔 때마다 코드를 갈아엎지 않으려고 변수(연속형·정수형·범주형·SMILES), 목적함수, 제약조건을 하나의 JSON 스키마(`DomainSpecV2`)로 빼두었습니다. 두뇌는 `Qwen/Qwen3.5-4B` Multi-LoRA가 맡고, 가상실험실(World Model)은 5개 모델 앙상블 + GPU 사전학습 `PFN-v3` + 온라인 Conformal 보정으로 동작합니다.

![minilab_pipeline 전체 아키텍처](docs/images/architecture_minilab_pipeline.png)

---

## 실제 동작 화면

로컬에서 FastAPI 서버를 띄우면 왼쪽에는 자연어 코파일럿 채팅창, 오른쪽에는 리허설·로봇·데이터 검증 탭이 붙은 웹 UI가 열립니다.

### 1. 자연어 코파일럿 · 가상 리허설 · 사람 승인 게이트
왼쪽 채팅창에서 자연어로 실험 실행을 요청하면 바로 로봇을 돌리지 않고, World Model로 예측값과 90% 신뢰구간, 제약 위반 위험도를 먼저 계산한 뒤 노란색 **승인 카드(`Approve & Execute` / `Reject`)** 를 띄웁니다. 오른쪽 탭에서는 슬라이더나 입력값으로 조건을 바꿔가며 `Rehearse`를 바로 찍어볼 수 있습니다.

![리허설 및 사람 승인 화면](docs/images/01_rehearsal_approval.jpg)

### 2. 내장 PyLabRobot 96-Well 덱 시각화 & 프로토콜 코드 생성
승인이 떨어지면 실행 라우터가 선택한 백엔드(`PyLabRobot`, `Human Bench SOP`, `SiLA 2`)로 작업을 넘깁니다. 별도 팝업 없이 페이지 안에 공식 **PyLabRobot 96-well 덱 뷰어**가 임베드되어 팁 픽업과 분주 상태를 그대로 보여주고, 아래쪽에 실제 실행된 Python 프로토콜 코드(`await lh.pick_up_tips(...)`, `aspirate`, `dispense`)가 함께 기록됩니다.

![PyLabRobot 라이브 덱 및 프로토콜 코드](docs/images/02_robot_pylabrobot.jpg)

### 3. 데이터 이력 · 정직성 보정 · 감사 로그
세 번째 탭에서는 목적함수별 Conformal 보정 계수(`Conformal z`, `CI90 Coverage`), SQLite에 쌓인 모든 실험 이력(`robot` / `human` / `sim` 출처 및 `pending` / `completed` 상태), 그리고 누가 언제 어떤 승인과 실행을 했는지 남기는 `Audit Log`를 한 번에 확인할 수 있습니다. `pending` 상태인 실험 옆의 `Record` 버튼을 눌러 실제 측정값을 넣으면 World Model이 즉시 업데이트됩니다.

![데이터 이력 및 감사 로그 화면](docs/images/03_data_honesty_audit.jpg)

---

## 내부 구성과 설계 이유

### 범용 도메인 코어 (`labworld/domain/`)
- **`DomainSpecV2`**: 연속형·정수형·범주형·SMILES 변수를 섞어 정의하고, 다목적 가중치(`maximize` / `minimize` / `target`)와 선형 부등식·금지 조합 제약조건을 검증합니다.
- **오라클 비의존**: 기본 실측 입력은 사람이 직접 넣는 `ManualHumanSource`입니다. 공개 데이터셋 룩업이나 시뮬레이터는 필요할 때만 플러그인으로 꽂는 구조입니다.

### 5-세계관 가상실험실 (`labworld/world_model/`)
데이터가 5~20개밖에 없을 때 도메인이 바뀌면 단일 대리모델은 쉽게 무너집니다. 그래서 성격이 다른 5개 모델을 한데 묶어 관측당 평균 로그우도로 가중 결합했습니다.
- **`InContextLabPFNv3`**: 연속/정수(최대 16D) + SMILES 디스크립터 + 범주형 순열 불변 임베딩을 처리합니다. 컨텍스트 안에서 타깃을 Z-score로 표준화하기 때문에 목적값 단위가 아예 다른 도메인에도 별도 재학습 없이 바로 예측합니다.
- **앙상블 구성**: `Prior` + `PFN-v3` + `ARD Matérn GP` + `ExtraTrees` + `Crystallized Mechanistic`
- **온라인 Conformal CI90**: 예측 불확실성이 과신하지 않도록 목적함수별로 실시간 Conformal 보정을 걸어 실제 커버리지가 85~95% 안에 머물게 잡았습니다.

### `Qwen/Qwen3.5-4B` Dual-LoRA 두뇌 & Multi-Turn DAPO RL (`labworld/brain/`, `labworld/rl/`)
베이스 모델 하나(`Qwen/Qwen3.5-4B`)에 역할이 다른 어댑터 2개를 나눠 학습했습니다.
- **`LoRA[chat_tools]`**: 한국어/영어 대화를 10개 도구 호출(`<tool_call>`)로 바꿉니다. 응답 속도를 위해 thinking은 끄고(`enable_thinking=False`), 응답 토큰에만 loss를 거는 response-only 마스킹으로 학습했습니다. GPU 서버가 없을 때는 로컬 규칙 기반 파서로 자동 폴백됩니다.
- **`LoRA[proposer_rl]`**: 1단계로 `<think>` 안에서 최고/최악 조건, Spearman 상관, 미탐색 범주, `PFN-v3` 예측(`pred±std`)을 정리한 뒤 `<proposal>[...]</proposal>` JSON 3개를 내도록 SFT를 돌렸고, 2단계로 50:50 절차적 도메인 커리큘럼(상식 정합 50% + 반직관/희소 50%) 위에서 **Multi-Turn $\gamma$-Return DAPO RL**($\gamma=0.85$, `K=2`, Clip-Higher $\epsilon_{\text{high}}=0.28$)을 돌렸습니다.
- **T4 VRAM 대응**: `Qwen3.5-4B`는 어휘가 248K라 기본 Cross-Entropy를 쓰면 T4 15GB에서 바로 OOM이 납니다. 유효 응답 토큰만 32~64개씩 청크로 계산하는 `ChunkedLossTrainer`와 `selective_token_logps`를 넣어 해결했습니다.

---

## 벤치마크 결과 (있는 그대로)

### 1. World Model (`PFN-v3` 10,000 steps GPU 사전학습) — 공개 실데이터 10종 (`N=20`, 3 seeds)
전체 로그와 베이스라인 대비 진 케이스 분석은 [`labworld/benchmarks/report.md`](labworld/benchmarks/report.md)에 있습니다.

| 데이터셋 | GP RMSE | RF RMSE | v3 RMSE | **v4 RMSE** | **v4 CI90 Cov** | Random Regret | **v4 Regret** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `direct_arylation_nature2021` | 25.8264 | 21.4873 | 25.5023 | 25.3397 | 88.7% | 19.9567 | **10.78** |
| `olympus_benzylation` | 0.8481 | 1.2224 | 0.9565 | 0.9584 | 83.6% | 0.2000 | **0.0000** |
| `olympus_fullerenes` | 0.0643 | 0.0897 | 0.0647 | 0.0696 | 89.7% | 0.0038 | 0.0044 |
| `olympus_alkox` | 17.5505 | 17.1634 | 17.6397 | 17.2600 | 77.0% | 55.3268 | 59.3747 |
| `olympus_hplc` | 480.3315 | 431.4371 | 440.4613 | **411.3243** | 94.0% | 580.7587 | 797.9505 |
| `olympus_snar` | 0.1944 | 0.3145 | 0.2419 | 0.2282 | 87.7% | 0.0367 | **0.0000** |
| `olympus_crossed_barrel` | 10.5159 | 9.4540 | 10.2345 | 10.5248 | 79.0% | 10.8011 | **8.3937** |
| `olympus_perovskites` | 0.5679 | 0.5813 | 1.3355 | 0.6602 | 91.7% | 0.6630 | **0.3880** |
| `olympus_photo_pce10` | 0.0899 | 0.1163 | 0.0984 | 0.0948 | 84.7% | 0.3490 | **0.2856** |
| `olympus_p3ht` | 165.5345 | 146.9538 | 143.5405 | **128.4934** | 93.7% | 33.2157 | 73.8540 |

- 10종 평균 Conformal CI90 커버리지 **87.0%** (목표 85~95%).
- `olympus_hplc`, `olympus_p3ht`에서 최저 RMSE를 냈고, 6/10 데이터셋에서 Random 대비 낮은 Regret을 기록했습니다. 반대로 저차원 매끄러운 함수에서는 순수 GP가 RMSE 자체는 조금 더 낮게 나오는 편입니다.

### 2. `Qwen/Qwen3.5-4B` Multi-Turn DAPO RL 실데이터 순차 평가 (`n_init=5, budget=10, seeds=2`)
Colab T4(2 seg) → Kaggle T4 x2(6 seg)로 이어서 RL을 돌렸습니다([`rl_training_history_kaggle.json`](labworld/benchmarks/rl_training_history_kaggle.json), [`heldout_eval_results.json`](labworld/benchmarks/heldout_eval_results.json)). Kaggle `Seg 0~4` 동안 유효 파싱률 100%, `Seg 2`에서 최고 평균 보상 `+0.4885` / 개선폭 `+0.2786`을 찍었고, 마지막 `Seg 5`에서는 난이도 높은 배치에서 파싱률이 33.3%로 한 번 떨어졌습니다.

| 실제 데이터셋 | `Random` | `LabWorld_v4_Planner` | **`Brain_Policy` (Qwen3.5-4B RL)** | **`Hybrid_Brain_WM`** |
|---|---:|---:|---:|---:|
| `direct_arylation_nature2021` | 0.2985 (10.0 steps) | 0.1324 (9.5 steps) | **0.1045 (8.0 steps)** | 0.1324 (9.5 steps) |
| `olympus_benzylation` | 0.0370 (10.0 steps) | **0.0000** (9.5 steps) | 0.0370 (10.0 steps) | **0.0000 (9.5 steps)** |
| `olympus_fullerenes` | 0.0232 (10.0 steps) | **0.0146** (10.0 steps) | 0.0258 (10.0 steps) | 0.0276 (10.0 steps) |

이산 촉매·리간드·염기·용매 조합이 중요한 `direct_arylation_nature2021`에서는 `Qwen3.5-4B` RL 단독이 플래너와 랜덤을 모두 앞질렀고, LLM 단독이 약한 `olympus_benzylation`에서는 World Model을 붙인 `Hybrid_Brain_WM`이 `0.0000`으로 보완해 줬습니다.

---

## 학습된 모델 체크포인트 (Hugging Face Public)

어댑터 파일이 각 240MB 정도라 GitHub 대신 Hugging Face에 공개로 올려 두었습니다.

- Proposer RL v2 (`Qwen/Qwen3.5-4B`): https://huggingface.co/suwonkim12345/minilab_full_pipeline-qwen3.5-4b-proposer-rl
- Chat Tools SFT (`Qwen/Qwen3.5-4B`): https://huggingface.co/suwonkim12345/minilab_full_pipeline-qwen3.5-4b-chat-tools
- World Model (`InContextLabPFNv3`): https://huggingface.co/suwonkim12345/minilab_full_pipeline-pfn-v3

---

## 빠른 실행

GPU가 없는 로컬 PC에서도 폴백 파서 + World Model v4 조합으로 웹 서버를 바로 띄워볼 수 있습니다.

```bash
pip install -r requirements.txt

# (선택) Colab 등에 vLLM Multi-LoRA를 띄워둔 경우
# set BRAIN_ENDPOINT=https://xxxx.trycloudflare.com

python -W ignore -m uvicorn labworld.web.server:app --host 127.0.0.1 --port 8000
```

브라우저에서 `http://127.0.0.1:8000`으로 접속하면 됩니다.

```bash
# 단위·통합 테스트 10종
python -m unittest discover -s labworld/tests -v

# Multi-Turn DAPO CPU 스모크 테스트
python -m labworld.rl.dapo --dry_run --steps 3

# 공개 실데이터 10종 벤치마크
python -m labworld.benchmarks.harness --out labworld/benchmarks --seeds 3
```

---

## 디렉토리 구조

```text
minilab_pipeline/
├── README.md
├── requirements.txt
├── docs/images/      # 아키텍처 도식화 및 웹 UI 스크린샷
├── labworld/
│   ├── domain/       # DomainSpecV2, SQLite DatasetStore, 자연어 도메인 빌더
│   ├── world_model/  # MixedInputEncoder, PFN-v3, 5-World 앙상블, Conformal 보정
│   ├── brain/        # Multi-LoRA BrainClient, Copilot 오케스트레이터, 10개 도구
│   ├── execution/    # PyLabRobot 96-well 임베드, 벤치 SOP, SiLA 2 라우터
│   ├── rl/           # 절차적 도메인 생성기, Structured-CoT SFT, Multi-Turn DAPO
│   ├── benchmarks/   # 10종 실데이터셋 하네스 및 결과 JSON/리포트
│   ├── web/          # FastAPI 서버 및 웹 프론트엔드
│   ├── weights/      # GPU 사전학습된 PFN-v3 체크포인트
│   └── tests/        # 단위·통합 테스트 10종
└── notebooks/        # Colab GPU용 01~04 사전학습 / SFT / DAPO / vLLM 서빙 노트북
```
