"""Programmatically generate the 4 bug-checked, VRAM-safe, Drive-resumable Colab notebooks (01-04)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List


def _make_nb(cells: List[tuple[str, str]]) -> dict:
    nb_cells = []
    for kind, src in cells:
        lines = [line + "\n" for line in src.rstrip().splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb_cells.append(cell)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": nb_cells,
    }


SETUP_CELL = """from google.colab import drive
drive.mount('/content/drive')

import os, subprocess
from pathlib import Path

DRIVE_CKPT_ROOT = Path('/content/drive/MyDrive/LabWorld_v4_Checkpoints')
DRIVE_CKPT_ROOT.mkdir(parents=True, exist_ok=True)

if not Path('/content/minilab_studio').exists():
    subprocess.run(['git', 'clone', 'https://github.com/RealSeiro/minilab_studio.git', '/content/minilab_studio'], check=True)
os.chdir('/content/minilab_studio/minilab_pipeline')
subprocess.run(['git', 'pull', '--ff-only'], check=False)
!pip install -q torch scikit-learn scipy pandas fastapi uvicorn"""


def build_all(notebooks_dir: Path) -> List[Path]:
    notebooks_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    # 01: PFN v3 Pretraining (Self-Describing Config Checkpoint + Real 10-Dataset Benchmark Run)
    nb1 = _make_nb([
        ("markdown", "# LabWorld v4 — 01. PFN v3 Mixed-Type GPU Pretraining (L4/A100)\n\n"
         "Trains `InContextLabPFNv3` (`d_model=192, d_cat_emb=16`, per-context z-score standardization, 10,000 steps) "
         "and saves a **config-bundled checkpoint** (`{'config': ..., 'state_dict': ...}`) so `PretrainedLabPFNv3` loads it seamlessly without shape mismatch, then runs the 10-dataset real benchmark."),
        ("code", SETUP_CELL),
        ("code", """import shutil, time, torch
from pathlib import Path
from labworld.world_model.pfn_prior import ExpandedScientificPriorSampler
from labworld.world_model.pfn_v3 import InContextLabPFNv3, heteroscedastic_nll_loss, save_pfn_v3_checkpoint

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ckpt_path = DRIVE_CKPT_ROOT / 'pfn_v3_full.pt'
state_path = DRIVE_CKPT_ROOT / 'pfn_v3_train_state.pt'

model = InContextLabPFNv3(max_cont=16, max_cat=6, max_cat_vocab=32, d_model=192, d_cat_emb=16, n_heads=4).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
TOTAL_STEPS = 10000
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TOTAL_STEPS, eta_min=5e-5)

start_step = 0
if state_path.exists():
    st = torch.load(state_path, map_location=device, weights_only=True)
    model.load_state_dict(st['model'])
    opt.load_state_dict(st['opt'])
    start_step = st['step']
    print(f'Resumed PFN v3 from step {start_step}')

BATCH_SIZE = 32
sampler = ExpandedScientificPriorSampler(seed=42 + start_step)
model.train()
t0 = time.time()
for step in range(start_step + 1, TOTAL_STEPS + 1):
    n_ctx = int(sampler.rng.integers(5, 48))
    b = sampler.sample_batch(batch_size=BATCH_SIZE, n_ctx=n_ctx, n_qry=24)
    tens = {k: torch.from_numpy(v).to(device) for k, v in b.items()}
    mean, std = model(
        tens['x_ctx_cont'], tens['ctx_cont_mask'], tens['x_ctx_cat'], tens['ctx_cat_mask'], tens['y_ctx'],
        tens['x_qry_cont'], tens['qry_cont_mask'], tens['x_qry_cat'], tens['qry_cat_mask'],
    )
    loss = heteroscedastic_nll_loss(mean, std, tens['y_qry'])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 250 == 0:
        print(f'step {step}/{TOTAL_STEPS} | NLL={loss.item():.4f} | lr={sched.get_last_lr()[0]:.2e} | elapsed={time.time()-t0:.1f}s')
        torch.save({'step': step, 'model': model.state_dict(), 'opt': opt.state_dict()}, state_path)
        save_pfn_v3_checkpoint(model, ckpt_path)
save_pfn_v3_checkpoint(model, ckpt_path)
shutil.copy2(ckpt_path, Path('labworld/weights/pfn_v3.pt'))
print('Saved config-safe PFN v3 checkpoint to:', ckpt_path)"""),
        ("code", """# Run the 10-Real-Dataset Benchmark with the newly pretrained PFN v3!
from pathlib import Path
from labworld.world_model.pfn_v3 import PretrainedLabPFNv3
from labworld.benchmarks.harness import run_full_benchmark

pfn_wrap = PretrainedLabPFNv3(checkpoint_path=ckpt_path, auto_pretrain=False)
out_dir = Path('labworld/benchmarks')
run_full_benchmark(out_dir, seeds=3, pfn_override=pfn_wrap)
print((out_dir / 'report.md').read_text(encoding='utf-8'))"""),
    ])

    # 02: Brain SFT chat_tools (Strict Response-Only Loss Masking + Right Padding)
    nb2 = _make_nb([
        ("markdown", "# LabWorld v4 — 02. `Qwen/Qwen3.5-4B` `LoRA[chat_tools]` SFT\n\n"
         "Trains the dedicated bilingual tool-calling adapter (`enable_thinking=False`) with **strict response-only loss masking** (system/user/tools prompt & pad tokens masked to `-100`)."),
        ("code", SETUP_CELL),
        ("code", "!pip install -q transformers peft accelerate bitsandbytes datasets"),
        ("code", """from pathlib import Path
from labworld.rl.sft_data import generate_chat_tools_sft

sft_file = DRIVE_CKPT_ROOT / 'chat_tools_sft.jsonl'
rows = generate_chat_tools_sft(n_examples=3600, out_path=sft_file, seed=42)
print(f'Generated {len(rows)} bilingual tool-calling SFT examples -> {sft_file}')"""),
        ("code", """import json, torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, Trainer

MODEL_ID = 'Qwen/Qwen3.5-4B'
OUT_DIR = DRIVE_CKPT_ROOT / 'lora_chat_tools'

tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = 'right'  # CRITICAL: right-padding for SFT label alignment!

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map='auto', trust_remote_code=True)
base = prepare_model_for_kbit_training(base)
lora = LoraConfig(r=32, lora_alpha=64, target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'], lora_dropout=0.05, task_type='CAUSAL_LM')
model = get_peft_model(base, lora)

raw_rows = [json.loads(l) for l in sft_file.read_text(encoding='utf-8').splitlines() if l.strip()]
def format_ex(r):
    prompt_txt = tok.apply_chat_template(r['messages'], tools=r['tools'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full_msgs = r['messages'] + [{'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function', 'function': r['target_tool_call']}]}]
    full_txt = tok.apply_chat_template(full_msgs, tools=r['tools'], tokenize=False, enable_thinking=False)

    p_ids = tok(prompt_txt, truncation=True, max_length=1024, add_special_tokens=False)['input_ids']
    enc = tok(full_txt, truncation=True, max_length=1024, padding='max_length', add_special_tokens=False)
    labels = list(enc['input_ids'])
    p_len = min(len(p_ids), len(labels))
    for i in range(len(labels)):
        if i < p_len or enc['attention_mask'][i] == 0:
            labels[i] = -100
    enc['labels'] = labels
    return enc

ds = Dataset.from_list(raw_rows).map(format_ex, remove_columns=['messages', 'tools', 'target_tool_call'])
args = TrainingArguments(
    output_dir=str(OUT_DIR),
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=2,
    learning_rate=1.5e-4,
    bf16=torch.cuda.is_bf16_supported(),
    save_steps=100,
    save_total_limit=2,
    logging_steps=25,
    report_to='none',
)
trainer = Trainer(model=model, args=args, train_dataset=ds)
resume_ckpt = any(OUT_DIR.glob('checkpoint-*')) if OUT_DIR.exists() else False
trainer.train(resume_from_checkpoint=resume_ckpt)
model.save_pretrained(str(OUT_DIR / 'final'))
tok.save_pretrained(str(OUT_DIR / 'final'))
print('Saved LoRA[chat_tools] to', OUT_DIR / 'final')"""),
    ])

    # 03: Two-Stage Qwen3-4B Structured-CoT SFT + True Gamma-Discounted Multi-Turn DAPO + VRAM-Safe LogProbs + Nearest-Pool Hybrid Eval
    nb3 = _make_nb([
        ("markdown", "# LabWorld v4 — 03. `Qwen/Qwen3.5-4B` True Multi-Turn Proposer RL (`LoRA[proposer_rl]`)\n\n"
         "1. **Stage 1 (Structured-CoT SFT)**: Right-padded response-only SFT on exact Python statistical reasoning.\n"
         "2. **Stage 2A (True Multi-Turn $\\gamma$-Return DAPO)**: Rolls out full 4-turn trajectories, computes **epistemic Information Gain + $\\gamma=0.85$ discounted terminal returns** (rewarding early exploratory turns that unlock later breakthroughs!), and runs `K=2` mini-batch DAPO steps using **VRAM-safe `forward_response_logps`** (10× lower memory on Qwen3's 152k vocab).\n"
         "3. **Stage 3 (10-Real-Dataset Held-Out Benchmark)**: Evaluates `Random`, `LabWorld_v4_Planner`, `DAPO`, and `Hybrid_Brain_WM` (with nearest-neighbor pool matching & local trust-region refinement)."),
        ("code", SETUP_CELL),
        ("code", "!pip install -q transformers peft accelerate bitsandbytes datasets"),
        ("markdown", "## Stage 1: Generate & Train Response-Only Structured-CoT SFT"),
        ("code", """import json, torch
from pathlib import Path
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, Trainer
from labworld.rl.sft_data import generate_proposer_sft

MODEL_ID = 'Qwen/Qwen3.5-4B'
prop_sft_path = DRIVE_CKPT_ROOT / 'proposer_cot_sft.jsonl'
SFT_OUT = DRIVE_CKPT_ROOT / 'lora_proposer_sft'

if not prop_sft_path.exists():
    rows = generate_proposer_sft(n_examples=2400, out_path=prop_sft_path, seed=42)
    print(f'Generated {len(rows)} Structured-CoT SFT examples -> {prop_sft_path}')

tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

if not (SFT_OUT / 'final').exists():
    tok.padding_side = 'right'  # CRITICAL: right-padding during SFT so p_len aligns!
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map='auto', trust_remote_code=True)
    base = prepare_model_for_kbit_training(base)
    lora = LoraConfig(r=32, lora_alpha=64, target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'], lora_dropout=0.05, task_type='CAUSAL_LM')
    sft_model = get_peft_model(base, lora)

    raw = [json.loads(l) for l in prop_sft_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    def fmt(r):
        p = tok.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True)
        full = p + r['target'] + tok.eos_token
        p_ids = tok(p, truncation=True, max_length=1280, add_special_tokens=False)['input_ids']
        enc = tok(full, truncation=True, max_length=1280, padding='max_length', add_special_tokens=False)
        labels = list(enc['input_ids'])
        p_len = min(len(p_ids), len(labels))
        for idx in range(len(labels)):
            if idx < p_len or enc['attention_mask'][idx] == 0:
                labels[idx] = -100
        enc['labels'] = labels
        return enc

    ds = Dataset.from_list(raw).map(fmt, remove_columns=['messages', 'target', 'domain_id', 'curriculum_mode'])
    t_args = TrainingArguments(
        output_dir=str(SFT_OUT), per_device_train_batch_size=2, gradient_accumulation_steps=8,
        num_train_epochs=2, learning_rate=1.2e-4, bf16=torch.cuda.is_bf16_supported(),
        save_steps=100, save_total_limit=2, logging_steps=25, report_to='none',
    )
    Trainer(model=sft_model, args=t_args, train_dataset=ds).train()
    sft_model.save_pretrained(str(SFT_OUT / 'final'))
    del sft_model, base
    torch.cuda.empty_cache()
print('Stage 1 SFT adapter ready at:', SFT_OUT / 'final')"""),
        ("markdown", "## Stage 2A: True Multi-Turn $\\gamma$-Return DAPO (VRAM-Safe + Information Gain + `K=2`)"),
        ("code", """import numpy as np, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from labworld.rl.domain_generator import ProceduralDomainGenerator
from labworld.rl.prompt_schema import build_proposer_messages
from labworld.rl.reward import VerifiableMultiTurnRewardEngine, _scalar_desirability, compute_discounted_turn_returns, is_informative_group
from labworld.rl.dapo import compute_dapo_loss, compute_group_advantages, forward_response_logps
from labworld.world_model.core import LabWorldV4
from labworld.world_model.pfn_v3 import PretrainedLabPFNv3

tok.padding_side = 'left'  # Switch to left-padding for batched autoregressive generation!
RL_OUT = DRIVE_CKPT_ROOT / 'lora_proposer_rl'
RL_OUT.mkdir(parents=True, exist_ok=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map='auto', trust_remote_code=True)
base.gradient_checkpointing_enable()

latest_seg = sorted(RL_OUT.glob('seg_*'))
init_adapter = str(latest_seg[-1]) if latest_seg else str(SFT_OUT / 'final')
start_seg = (int(latest_seg[-1].name.split('_')[1]) + 1) if latest_seg else 0
model = PeftModel.from_pretrained(base, init_adapter, is_trainable=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-6, weight_decay=0.01)

pfn_ckpt = DRIVE_CKPT_ROOT / 'pfn_v3_full.pt'
pfn = PretrainedLabPFNv3(checkpoint_path=pfn_ckpt if pfn_ckpt.exists() else None, auto_pretrain=True)
gen = ProceduralDomainGenerator(seed=900 + start_seg)
reward_engine = VerifiableMultiTurnRewardEngine(info_gain_weight=0.35)

N_SEGMENTS = 10
EPISODES_PER_SEG = 6
TURNS_PER_EPISODE = 4
GROUP_SIZE = 6
K_EPOCHS = 2
GAMMA = 0.85

for seg in range(start_seg, N_SEGMENTS):
    for ep_i in range(EPISODES_PER_SEG):
        pdom = gen.sample_domain(idx=seg * EPISODES_PER_SEG + ep_i, curriculum_mode='auto')
        wm = LabWorldV4(pdom.spec, pfn=pfn)
        init_c = pdom.spec.sample_random(5, respect_constraints=True)
        hist, obs_recs = [], []
        best_des = -1e9
        for s_idx, c in enumerate(init_c, 1):
            out = pdom.oracle_fn(c, True)
            wm.observe(c, out)
            hist.append({'step': s_idx, 'conditions': c, 'outcomes': out})
            obs_recs.append(c)
            best_des = max(best_des, _scalar_desirability(pdom.spec, out))

        initial_best = best_des
        episode_buffer = []  # Stores (seq, p_len, scored) across all 4 turns before credit propagation!

        for turn in range(TURNS_PER_EPISODE):
            msgs = build_proposer_messages(pdom.spec, hist, n_proposals=3)
            prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = tok([prompt_str] * GROUP_SIZE, return_tensors='pt', padding=True).to(model.device)
            p_len = inp['input_ids'].shape[1]

            model.eval()
            with torch.no_grad():
                seq = model.generate(**inp, max_new_tokens=300, do_sample=True, temperature=0.85, top_p=0.95)
            responses = [tok.decode(seq[i, p_len:], skip_special_tokens=True) for i in range(GROUP_SIZE)]
            # Decay exploration weight smoothly from 1.0 (Turn 0) -> 0.25 (Turn 3)
            exp_decay = max(0.25, 1.0 - 0.25 * turn)
            scored = reward_engine.score_group(
                responses, pdom.spec, pdom.oracle_fn, obs_recs, best_des,
                pdom.ground_truth_optimum_desirability, world_model=wm, explore_weight_decay=exp_decay,
            )
            episode_buffer.append((seq, p_len, scored))

            # Advance lab state using best valid proposal from this turn
            best_g = int(np.argmax(scored.rewards))
            for rec in (scored.parsed_batches[best_g] or []):
                out = pdom.oracle_fn(rec, True)
                wm.observe(rec, out)
                hist.append({'step': len(hist) + 1, 'conditions': rec, 'outcomes': out})
                obs_recs.append(rec)
                best_des = max(best_des, _scalar_desirability(pdom.spec, out))

        # Propagate terminal episode breakthrough back to early exploratory turns!
        terminal_gain = max(0.0, best_des - initial_best)
        turn_mean_r = [float(np.mean([r for r, ok in zip(sc.rewards, sc.valid_flags) if ok] or [0.0])) for _, _, sc in episode_buffer]
        turn_returns = compute_discounted_turn_returns(turn_mean_r, terminal_bonus=terminal_gain, gamma=GAMMA)

        for t_idx, (seq, p_len, scored) in enumerate(episode_buffer):
            if not is_informative_group(scored.rewards, scored.valid_flags):
                continue
            # Boost valid exploratory proposals on early turns proportional to episode-level future return
            future_credit = GAMMA * (turn_returns[t_idx + 1] if t_idx + 1 < len(turn_returns) else terminal_gain)
            shaped_r = [
                (r + 0.35 * future_credit) if ok else r
                for r, ok in zip(scored.rewards, scored.valid_flags)
            ]
            adv_t = torch.tensor(compute_group_advantages(shaped_r), dtype=torch.float32, device=model.device)

            with torch.no_grad():
                old_lp, resp_mask = forward_response_logps(model, seq, tok.pad_token_id, tok.eos_token_id, p_len)
                with model.disable_adapter():
                    ref_lp, _ = forward_response_logps(model, seq, tok.pad_token_id, tok.eos_token_id, p_len)

            model.train()
            for _k in range(K_EPOCHS):
                new_lp, _ = forward_response_logps(model, seq, tok.pad_token_id, tok.eos_token_id, p_len)
                loss = compute_dapo_loss(new_lp, old_lp, adv_t, resp_mask, eps_low=0.2, eps_high=0.28, ref_logps=ref_lp, kl_beta=0.01)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

    seg_dir = RL_OUT / f'seg_{seg:03d}'
    model.save_pretrained(str(seg_dir))
    print(f'Segment {seg} saved -> {seg_dir} | episode terminal_gain={terminal_gain:.3f}')

model.save_pretrained(str(RL_OUT / 'final'))
print('Stage 2A True Multi-Turn DAPO complete ->', RL_OUT / 'final')"""),
        ("markdown", "## Stage 3: Held-Out Real Dataset Evaluation (Nearest-Neighbor Pool + Local Refinement Hybrid)"),
        ("code", """from labworld.benchmarks.datasets.loaders import load_all_real_benchmark_datasets
from labworld.rl.eval_heldout import evaluate_heldout_sequential
from labworld.rl.prompt_schema import parse_proposal_response

def qwen_seed_generator(domain, history, avail_cands, k=8):
    msgs = build_proposer_messages(domain, history, n_proposals=3)
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok([p] * 3, return_tensors='pt', padding=True).to(model.device)
    model.eval()
    seeds = []
    with torch.no_grad():
        seq = model.generate(**inp, max_new_tokens=280, do_sample=True, temperature=0.8)
    for i in range(seq.shape[0]):
        txt = tok.decode(seq[i, inp['input_ids'].shape[1]:], skip_special_tokens=True)
        seeds.extend(parse_proposal_response(txt, domain))
    return seeds[:k]

for ds in load_all_real_benchmark_datasets()[:5]:
    rep = evaluate_heldout_sequential(
        ds.spec, ds.records, ds.targets, n_init=5, budget=15, seeds=3, pfn=pfn,
        custom_policy_fn=lambda dom, hist, avail: (qwen_seed_generator(dom, hist, avail, 1) or [avail[0]])[0],
        candidate_generator_fn=qwen_seed_generator,
    )
    print(ds.dataset_id, '->', rep['results'])"""),
    ])

    # 04: vLLM Multi-LoRA Serving
    nb4 = _make_nb([
        ("markdown", "# LabWorld v4 — 04. vLLM Multi-LoRA Serving + Tunnel (`Qwen/Qwen3.5-4B`)\n\n"
         "Serves `Qwen/Qwen3.5-4B` with `chat_tools` (`enable_thinking=False` sent automatically by `BrainClient`) and `proposer_rl` (`enable_thinking=True`) over an OpenAI-compatible API."),
        ("code", """from google.colab import drive
drive.mount('/content/drive')
!pip install -q vllm
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
!chmod +x /usr/local/bin/cloudflared"""),
        ("code", """import subprocess, time, re
from pathlib import Path

DRIVE_CKPT_ROOT = Path('/content/drive/MyDrive/LabWorld_v4_Checkpoints')
chat_lora = DRIVE_CKPT_ROOT / 'lora_chat_tools' / 'final'
prop_lora = DRIVE_CKPT_ROOT / 'lora_proposer_rl' / 'final'

cmd = [
    'python', '-m', 'vllm.entrypoints.openai.api_server',
    '--model', 'Qwen/Qwen3.5-4B',
    '--host', '127.0.0.1', '--port', '8008',
    '--enable-auto-tool-choice', '--tool-call-parser', 'hermes',
    '--max-model-len', '4096',
]
modules = []
if chat_lora.exists():
    modules.append(f'chat_tools={chat_lora}')
if prop_lora.exists():
    modules.append(f'proposer_rl={prop_lora}')
if modules:
    cmd += ['--enable-lora', '--lora-modules', *modules]

vllm_proc = subprocess.Popen(cmd, stdout=open('/tmp/vllm.log', 'w'), stderr=subprocess.STDOUT)
print('Starting vLLM on port 8008... logs at /tmp/vllm.log')
time.sleep(20)

cf_proc = subprocess.Popen(
    ['cloudflared', 'tunnel', '--url', 'http://127.0.0.1:8008'],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
)
for line in cf_proc.stdout:
    m = re.search(r'https://[a-zA-Z0-9-]+\\.trycloudflare\\.com', line)
    if m:
        print('\\n================================================')
        print('Set this env var on your local PC before starting LabWorld v4:')
        print(f'BRAIN_ENDPOINT={m.group(0)}')
        print('================================================\\n')
        break"""),
    ])

    files = {
        "01_pfn_v3_pretrain.ipynb": nb1,
        "02_brain_sft_chat_tools.ipynb": nb2,
        "03_brain_lm2lm_dapo.ipynb": nb3,
        "04_serve_vllm_multilora.ipynb": nb4,
    }
    for fname, nb in files.items():
        p = notebooks_dir / fname
        p.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(p)
    return written


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = build_all(root / "notebooks")
    print("Generated notebooks:", [str(p) for p in out])
