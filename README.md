# minilab_studio

Autonomous laboratory (Self-Driving Lab) prototypes developed independently and consolidated into a single repository for review. The two sub-projects address distinct stages of closed-loop experimentation:

| Sub-Project | Goal | Core Components | Details |
|---|---|---|---|
| **[`minilab_pipeline/`](minilab_pipeline/)** | **Domain-Agnostic SDL Pipeline** — natural-language copilot, virtual rehearsal, human approval gate, and robot simulation execution | `DomainSpecV2`, 5-World Ensemble (`PFN-v3` + ARD-GP + ExtraTrees + Mechanistic + Prior), Online Conformal CI90, `Qwen/Qwen3.5-4B` Dual-LoRA (SFT + Multi-Turn DAPO RL), PyLabRobot 96-well simulator | [`minilab_pipeline/README.md`](minilab_pipeline/README.md) |
| **[`minilab_mvp/`](minilab_mvp/)** | **Noise-Resilient Self-Evolving Virtual Lab (Phase 1)** — separating missing physics from session drift and pipette outliers before revising equations | Reference Drift Filter, `Student-t` Variational EM Residual GP, Mixture-of-Start-Times E-Process ($E_{j,n}$), $2\times$ Replication Gate, Dual-Purpose Selector | [`minilab_mvp/README.md`](minilab_mvp/README.md) |

---

## 1. `minilab_pipeline` — Domain-Agnostic SDL Pipeline & 4B Brain

### Architectural Rationale
* **Schema-Driven Mixed Representation (`DomainSpecV2` & `InContextLabPFNv3`):** Separates continuous, integer, categorical, and SMILES variables into declarative JSON specs so new experimental domains require zero code changes. Uses explicit validity masks (`cont_mask`, `cat_mask`) to distinguish missing values from `0.0`, per-context Z-score standardization to eliminate target-scale bias across domains, and $K=3$ random categorical ID permutations at inference to remove token-index ordering bias.
* **5-World Ensemble & Finite-Sample Conformal CI90:** Combines `Prior` (with a local conflict gate), `PFN-v3`, `ARD Matérn-5/2 GP`, `ExtraTrees`, and `Crystallized Mechanistic` models. Because different experts activate at different sample counts ($N \ge 0, 1, 5, 6, 12$), weights are computed from exponentially decayed per-step log-likelihood ($\gamma = 0.90$) rather than raw cumulative sums, then calibrated via recent nonconformity scores ($|y - \mu| / \sigma$) to keep empirical coverage near 90%.
* **Dual-LoRA `Qwen3.5-4B` & Human Approval Gate:** Separates fast tool translation (`LoRA[chat_tools]`, `enable_thinking=False`) from multi-step experimental hypothesis generation (`LoRA[proposer_rl]`, `enable_thinking=True`) on a shared 4B backbone to prevent reasoning-mode interference. The proposer is trained via Structured-CoT SFT followed by $\gamma=0.85$ Multi-Turn DAPO RL on a 50:50 semantic / counter-intuitive domain curriculum (using chunked selective token log-probs to fit 248K-vocab training on T4 GPUs). Every physical action (`PyLabRobot` simulator viewer, Bench SOP, SiLA 2) is gated behind explicit human approval (`PendingApproval`).

### Benchmark Summary & Honest Failure Analysis
* **World Model (`PFN-v3` 10k-step GPU pre-training, 10 real chemical datasets, `N=20`, 3 seeds):** Achieved **87.0% mean Conformal CI90 coverage** (target 85–95%) and lower simple regret than Random on **6/10 datasets** (`direct_arylation_nature2021`: `10.78` vs `19.96`; `olympus_benzylation`: `0.00` vs `0.20`; `olympus_snar`: `0.00` vs `0.04`). On low-dimensional smooth surfaces, standalone ARD-GP still achieves slightly lower point RMSE (`8/10`), and overly aggressive exploration weights in `acquisition.py` caused higher regret on `olympus_hplc` and `olympus_p3ht` within a 15-step budget. *(Note: `labworld/benchmarks/report.md` preserves the earlier CPU-bootstrapped 160-step baseline log.)*
* **Multi-Turn DAPO RL Sequential Evaluation (`n_init=5, budget=10, seeds=2`):**

| Real Dataset | `Random` | `LabWorld_v4_Planner` | **`Brain_Policy` (Qwen3.5-4B RL)** | **`Hybrid_Brain_WM`** |
|---|---:|---:|---:|---:|
| `direct_arylation_nature2021` | 0.2985 (10.0 steps) | 0.1324 (9.5 steps) | **0.1045 (8.0 steps)** | 0.1324 (9.5 steps) |
| `olympus_benzylation` | 0.0370 (10.0 steps) | **0.0000** (9.5 steps) | 0.0370 (10.0 steps) | **0.0000** (9.5 steps) |
| `olympus_fullerenes` | 0.0232 (10.0 steps) | **0.0146** (10.0 steps) | 0.0258 (10.0 steps) | 0.0276 (10.0 steps) |

* **Diagnosed Limitations:** (1) On `direct_arylation_nature2021`, `Brain_Policy` reduced mean regret by 65% over Random, though `seeds=2` leaves wide variance ($\pm 0.1448$); (2) `Hybrid_Brain_WM` degenerated to `LabWorld_v4_Planner` because `refine_around_seeds()` retained 72 local candidates without ranking priority for the LLM-proposed seed; (3) In Kaggle RL `Seg 5`, valid JSON rate dropped from 100% to 33.3% due to `<think>` truncation on high-dimensional constraint domains.

### Public Model Checkpoints (Hugging Face)
* **Proposer RL v2 (`Qwen/Qwen3.5-4B`):** https://huggingface.co/suwonkim12345/minilab_full_pipeline-qwen3.5-4b-proposer-rl
* **Chat Tools SFT (`Qwen/Qwen3.5-4B`):** https://huggingface.co/suwonkim12345/minilab_full_pipeline-qwen3.5-4b-chat-tools
* **World Model (`InContextLabPFNv3`):** https://huggingface.co/suwonkim12345/minilab_full_pipeline-pfn-v3

---

## 2. `minilab_mvp` — Noise-Resilient Self-Evolving Virtual Lab (Phase 1)

### Architectural Rationale
In wet-lab execution, raw observations conflate missing physics with session-level drift and heavy-tailed pipette errors:
$$y_{\text{raw},t}(x) = f_{\text{base}}(x) + f_{\text{hidden}}(x) + b_t + \epsilon_t + \eta_t$$

* **Reference-Based Session Drift Filter:** Measures a known reference condition ($x_{\text{ref}}$) twice at the start of each session. If $|d_1 - d_2| > 4\sigma\sqrt{2}$, a single-shot outlier is detected and rejected against a 5-session linear drift extrapolation before subtracting $\hat{b}_t$.
* **Fast Loop (`Student-t` Variational EM Residual GP) & Dual-Purpose Selector:** Keeps $f_{\text{base}}$ frozen and models residuals with a heavy-tailed `Student-t` likelihood. Uses MAD initialization and alternating Variational EM (updating precision weights $\lambda_i$ and kernel hyperparameters separately) to prevent signal collapse ($\lambda_i \to 0$ on true physical structure). Real experimental slots are split between **Optimization** (anchored on posterior-mean incumbent rather than noisy raw maxima) and **Falsification** (targeting high disagreement across candidate symbolic edits).
* **Slow Loop (Mixture-of-Start-Times E-Process & Replication Gate):** Computes an anytime-valid sequential E-process $E_{j,n}$ with telescoping suffix weights $1/((r+1)(r+2))$ so early small-sample interpolation debt does not mask late-emerging physical discrepancies. Crossing $E_{j,n} \ge 1/\alpha$ triggers mandatory $2\times$ replication at the suspect condition; only reproduced discrepancies permanently append a symbolic term via BIC and reset the residual GP.

### 5-Seed Ablation Summary (`[0,1]^3`, 25 Sessions, 8% Outliers + Drift)
Evaluated with two hidden mechanisms (cooperative Hill saturation + high-temperature thermal degradation) under strict target isolation:

| Condition (5 Seeds) | Test RMSE | Final Regret | Structure Recovery | Spurious Revision Rate |
|---|---:|---:|---:|---:|
| **Full Self-Evolving Lab** | **0.044 ± 0.004** | 0.001 ± 0.001 | **80% (4/5)** | **0% (0/5)** |
| Fast Loop Only (No Revision) | 0.091 ± 0.010 | 0.004 ± 0.004 | 0% (0/5) | 0% (0/5) |
| No Falsification (Opt Only) | 0.635 ± 0.113 | 0.000 ± 0.000 | 0% (0/5) | 0% (0/5) |
| No Drift Filter | 0.505 ± 0.056 | 0.000 ± 0.000 | 0% (0/5) | 0% (0/5) |
| Naive Gaussian (No Defense) | 0.515 ± 0.076 | 0.002 ± 0.001 | 20% (1/5) | **80% (4/5)** |
| Null Control (`True = M_0`) | 0.053 ± 0.004 | 0.003 ± 0.001 | 100% intact | **0% (0/5)** |

---

## Quick Start

### 1. Run `minilab_pipeline` (Local Fallback Parser + World Model v4)
```bash
cd minilab_pipeline
pip install -r requirements.txt
python -W ignore -m uvicorn labworld.web.server:app --host 127.0.0.1 --port 8000
```

### 2. Run `minilab_mvp` (Closed-Loop & 5-Seed Ablation)
```bash
cd minilab_mvp
pip install -r requirements.txt
python scripts/run_loop.py
python scripts/evaluate_baselines.py
```

---

## Repository Structure

```text
minilab_studio/
├── README.md
├── minilab_pipeline/       # Domain-agnostic SDL pipeline (DomainSpecV2, PFN-v3, Dual-LoRA, PyLabRobot)
│   ├── labworld/           # domain, world_model, brain, execution, rl, benchmarks, web, weights, tests
│   └── notebooks/          # Colab/Kaggle GPU training & vLLM Multi-LoRA serving notebooks (01–04)
└── minilab_mvp/            # Self-evolving virtual lab prototype (Phase 1)
    ├── agent/ configs/ data/ env/ evolution/ models/ results/ scripts/ tests/ web/
    ├── SPEC.md
    └── LabWorld_Technical_Overview.pdf
```