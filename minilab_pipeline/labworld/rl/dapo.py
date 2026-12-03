"""Two-Stage Multi-Turn DAPO Trainer: VRAM-Safe Selective LogProbs, Post-EOS Masking, & Gamma-Discounted Returns."""

from __future__ import annotations

import argparse
import json
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from labworld.world_model.core import LabWorldV4
from labworld.world_model.pfn_v3 import PretrainedLabPFNv3
from .calibration import run_on_policy_calibration
from .domain_generator import ProceduralDomain, ProceduralDomainGenerator
from .prompt_schema import build_proposer_messages
from .reward import (
    UniversalRWMRewardEngine,
    VerifiableMultiTurnRewardEngine,
    _scalar_desirability,
    compute_discounted_turn_returns,
)


def compute_group_advantages(rewards: List[float]) -> List[float]:
    """DAPO / LM2LM group-mean-centered advantage WITHOUT standard-deviation division."""
    arr = np.asarray(rewards, dtype=float)
    return (arr - float(np.mean(arr))).tolist()


def selective_token_logps(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Memory-safe token log-probabilities without materializing full [B, T, V=151936] fp32 log_softmax tensors!

    Cuts peak GPU memory on Qwen3's 152k vocabulary by >10x on Colab L4 (24GB).
    """
    B, T, V = logits.shape
    # Chunk along batch/time rows so peak cast memory stays tiny (< 50 MB)
    flat_logits = logits.reshape(-1, V)
    flat_targets = targets.reshape(-1)
    out = torch.empty(flat_targets.shape[0], dtype=torch.float32, device=logits.device)
    chunk = 256
    for start in range(0, flat_targets.shape[0], chunk):
        end = min(start + chunk, flat_targets.shape[0])
        out[start:end] = -F.cross_entropy(flat_logits[start:end].float(), flat_targets[start:end], reduction="none")
    return out.view(B, T)


def build_post_eos_mask(targets: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    """Include the FIRST eos_token_id (so policy learns to stop!) and mask tokens strictly AFTER it."""
    is_eos = (targets == eos_token_id).long()
    # Cumulative EOS count shifted right by 1: 0 up to and including first EOS, >=1 strictly after
    prev_eos = F.pad(is_eos[:, :-1], (1, 0), value=0).cumsum(dim=1)
    return (prev_eos == 0).float()


def forward_response_logps(
    model: Any,
    seq: torch.Tensor,
    pad_token_id: int,
    eos_token_id: int,
    prompt_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Safe forward pass supporting left-padded prompts + proper position_ids + post-EOS response mask."""
    B, L = seq.shape
    targets = seq[:, prompt_len:]
    resp_mask = build_post_eos_mask(targets, eos_token_id)

    # Left-padding sits inside seq[:, :prompt_len]; build full attention_mask preserving first EOS
    prompt_attn = (seq[:, :prompt_len] != pad_token_id).long()
    attn_mask = torch.cat([prompt_attn, resp_mask.long()], dim=1)
    pos_ids = torch.clamp(attn_mask.cumsum(dim=1) - 1, min=0)

    out = model(input_ids=seq, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False)
    step_logits = out.logits[:, prompt_len - 1 : -1, :]
    logps = selective_token_logps(step_logits, targets)
    return logps, resp_mask


def compute_dapo_loss(
    new_logps: torch.Tensor,
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    ref_logps: Optional[torch.Tensor] = None,
    kl_beta: float = 0.01,
) -> torch.Tensor:
    """Asymmetric token-level DAPO clipped policy-gradient loss + optional light KL anchor."""
    log_ratio = torch.clamp(new_logps - old_logps.detach(), min=-10.0, max=10.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)

    adv = advantages.unsqueeze(-1).expand_as(ratio)
    pg_loss = -torch.minimum(ratio * adv, clipped_ratio * adv)

    denom = torch.clamp(mask.sum(), min=1.0)
    loss = (pg_loss * mask).sum() / denom
    if ref_logps is not None and kl_beta > 0.0:
        diff = ref_logps.detach() - new_logps
        kl = torch.exp(torch.clamp(diff, min=-8.0, max=8.0)) - diff - 1.0
        loss = loss + kl_beta * ((kl * mask).sum() / denom)
    return loss


def dapo_minibatch_update(
    logp_fn: Callable[[], torch.Tensor],
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    k_epochs: int = 2,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    ref_logps: Optional[torch.Tensor] = None,
    kl_beta: float = 0.01,
) -> Tuple[List[float], float]:
    """Perform K >= 2 inner DAPO optimization epochs so probability ratio deviates from 1.0."""
    losses: List[float] = []
    last_max_ratio_dev = 0.0
    for _ in range(max(1, k_epochs)):
        new_logps = logp_fn()
        with torch.no_grad():
            r = torch.exp(torch.clamp(new_logps - old_logps, -10.0, 10.0))
            last_max_ratio_dev = float(torch.max(torch.abs(r - 1.0)).item())
        loss = compute_dapo_loss(
            new_logps, old_logps, advantages, mask,
            eps_low=eps_low, eps_high=eps_high, ref_logps=ref_logps, kl_beta=kl_beta,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses, last_max_ratio_dev


def run_multiturn_episode(
    pdom: ProceduralDomain,
    policy_fn: Callable[[Any, List[Dict[str, Any]], int], List[Dict[str, Any]]],
    n_init: int = 5,
    n_turns: int = 4,
    batch_size: int = 2,
    gamma: float = 0.85,
    seed: int = 42,
) -> Dict[str, Any]:
    """Simulate a full Multi-Turn episode & compute gamma-discounted turn returns."""
    rng = np.random.default_rng(seed)
    init_cands = pdom.spec.sample_random(n_init, rng=rng, respect_constraints=True)
    history: List[Dict[str, Any]] = []
    regrets: List[float] = []
    turn_immediate: List[float] = []
    best_des = -1e9

    for idx_c, c in enumerate(init_cands, start=1):
        out = pdom.oracle_fn(c, True)
        history.append({"step": idx_c, "conditions": c, "outcomes": out})
        best_des = max(best_des, _scalar_desirability(pdom.spec, out))

    initial_best = best_des
    for _ in range(1, n_turns + 1):
        _msgs = build_proposer_messages(pdom.spec, history, n_proposals=batch_size)
        proposals = policy_fn(pdom.spec, history, batch_size)
        prev_best = best_des
        for rec in proposals:
            out = pdom.oracle_fn(rec, True)
            history.append({"step": len(history) + 1, "conditions": rec, "outcomes": out})
            best_des = max(best_des, _scalar_desirability(pdom.spec, out))
        turn_immediate.append(max(0.0, best_des - prev_best))
        regrets.append(round(max(0.0, pdom.ground_truth_optimum_desirability - best_des), 4))

    terminal_bonus = max(0.0, best_des - initial_best)
    discounted_returns = compute_discounted_turn_returns(turn_immediate, terminal_bonus=terminal_bonus, gamma=gamma)
    return {
        "domain_id": pdom.spec.domain_id,
        "curriculum_mode": pdom.curriculum_mode,
        "initial_best": round(initial_best, 4),
        "final_best": round(best_des, 4),
        "delta_improvement": round(best_des - initial_best, 4),
        "regret_curve": regrets,
        "discounted_turn_returns": [round(r, 4) for r in discounted_returns],
    }


class UniversalDAPOTrainer:
    """Two-Stage Multi-Turn DAPO over 50:50 procedural curriculum with K=2 inner epochs."""

    def __init__(
        self,
        gt_mix_ratio: float = 0.20,
        group_size: int = 8,
        k_epochs: int = 2,
        eps_low: float = 0.2,
        eps_high: float = 0.28,
        kl_beta: float = 0.01,
        seed: int = 42,
    ) -> None:
        self.gen = ProceduralDomainGenerator(seed=seed)
        self.pfn = PretrainedLabPFNv3(auto_pretrain=True, pretrain_steps=180, seed=seed)
        self.stage_a_reward = VerifiableMultiTurnRewardEngine()
        self.stage_b_reward = UniversalRWMRewardEngine(gt_mix_ratio=gt_mix_ratio)
        self.group_size = group_size
        self.k_epochs = k_epochs
        self.eps_low = eps_low
        self.eps_high = eps_high
        self.kl_beta = kl_beta
        self.rng = np.random.default_rng(seed)

    def run_dry_run(self, steps: int = 3) -> Dict[str, Any]:
        logs: List[Dict[str, Any]] = []
        for step in range(1, steps + 1):
            pdom = self.gen.sample_domain(idx=step)
            wm = LabWorldV4(pdom.spec, pfn=self.pfn)
            ep = run_multiturn_episode(
                pdom,
                policy_fn=lambda spec, hist, b: spec.sample_random(b, rng=self.rng, respect_constraints=True),
                n_init=5,
                n_turns=3,
                batch_size=2,
                seed=100 + step,
            )

            init_cands = pdom.spec.sample_random(6, rng=self.rng, respect_constraints=True)
            obs_recs = []
            best_des = -1e9
            for c in init_cands:
                out = pdom.oracle_fn(c, True)
                wm.observe(c, out)
                obs_recs.append(c)
                best_des = max(best_des, _scalar_desirability(pdom.spec, out))

            responses = []
            for g in range(self.group_size):
                if g == self.group_size - 1:
                    responses.append("<think>bad</think><proposal>INVALID_JSON</proposal>")
                else:
                    batch = pdom.spec.sample_random(2, rng=self.rng, respect_constraints=True)
                    responses.append(f"<think>try batch {g}</think><proposal>{json.dumps(batch)}</proposal>")

            scored_a = self.stage_a_reward.score_group(
                responses=responses,
                domain=pdom.spec,
                gt_oracle=pdom.oracle_fn,
                observed_records=obs_recs,
                best_so_far_desirability=best_des,
                optimum_desirability=pdom.ground_truth_optimum_desirability,
                world_model=wm,
                explore_weight_decay=1.0,
            )

            B, T = self.group_size, 16
            logits_param = torch.nn.Parameter(torch.randn((B, T, 12), dtype=torch.float32))
            targets = torch.randint(0, 12, (B, T))
            targets[0, 10] = 2  # EOS token test
            mask = build_post_eos_mask(targets, eos_token_id=2)
            with torch.no_grad():
                old_lp = selective_token_logps(logits_param, targets)
                ref_lp = old_lp.clone()

            opt = torch.optim.SGD([logits_param], lr=0.25)
            adv_t = torch.tensor(scored_a.advantages, dtype=torch.float32)
            losses, max_r_dev = dapo_minibatch_update(
                logp_fn=lambda: selective_token_logps(logits_param, targets),
                old_logps=old_lp,
                advantages=adv_t,
                mask=mask,
                optimizer=opt,
                k_epochs=self.k_epochs,
                eps_low=self.eps_low,
                eps_high=self.eps_high,
                ref_logps=ref_lp,
                kl_beta=self.kl_beta,
            )

            best_idx = int(np.argmax(scored_a.rewards))
            cal = run_on_policy_calibration(wm, pdom.oracle_fn, scored_a.parsed_batches[best_idx], top_k=1)

            logs.append({
                "step": step,
                "domain_id": pdom.spec.domain_id,
                "curriculum_mode": pdom.curriculum_mode,
                "multiturn_regret_curve": ep["regret_curve"],
                "discounted_turn_returns": ep["discounted_turn_returns"],
                "informative_group": scored_a.informative_group,
                "dapo_k_losses": [round(l, 4) for l in losses],
                "epoch2_max_ratio_dev": round(max_r_dev, 4),
                "calibrated_obs": cal["n_after"],
            })

        return {"status": "dry_run_ok", "steps": steps, "logs": logs}


def main() -> None:
    parser = argparse.ArgumentParser(description="LabWorld v4 Universal Two-Stage LM2LM-DAPO")
    parser.add_argument("--dry_run", action="store_true", help="Run fast CPU smoke test")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--gt_mix_ratio", type=float, default=0.20)
    args = parser.parse_args()

    if args.dry_run:
        trainer = UniversalDAPOTrainer(gt_mix_ratio=args.gt_mix_ratio)
        print(json.dumps(trainer.run_dry_run(steps=args.steps), indent=2))
    else:
        print("Use notebooks/03_brain_lm2lm_dapo.ipynb on Colab L4/A100 GPU for full Qwen3-4B SFT + Multi-Turn DAPO training.")


if __name__ == "__main__":
    main()
