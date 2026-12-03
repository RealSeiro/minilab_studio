"""Phase 4 Tests: 50:50 Curriculum, Ranked Prompts, Structured-CoT SFT, Verifiable Multi-Turn DAPO, Hybrid Eval."""

from __future__ import annotations

import unittest
import torch

from labworld.benchmarks.datasets.loaders import load_all_real_benchmark_datasets
from labworld.rl.calibration import run_on_policy_calibration
from labworld.rl.dapo import (
    UniversalDAPOTrainer,
    build_post_eos_mask,
    compute_dapo_loss,
    compute_group_advantages,
    dapo_minibatch_update,
    run_multiturn_episode,
    selective_token_logps,
)
from labworld.rl.domain_generator import ProceduralDomainGenerator
from labworld.rl.eval_heldout import evaluate_heldout_sequential, nearest_pool_position
from labworld.rl.prompt_schema import build_proposer_messages
from labworld.rl.reward import (
    VerifiableMultiTurnRewardEngine,
    compute_discounted_turn_returns,
    is_informative_group,
    overlong_penalty,
)
from labworld.rl.sft_data import generate_chat_tools_sft, generate_proposer_sft
from labworld.world_model.core import LabWorldV4
from labworld.world_model.encoder import MixedInputEncoder
from labworld.world_model.pfn_v3 import PretrainedLabPFNv3


class TestRLUniversal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pfn = PretrainedLabPFNv3(auto_pretrain=True, pretrain_steps=120, seed=42)

    def test_curriculum_ranked_prompt_and_calibration(self) -> None:
        gen = ProceduralDomainGenerator(seed=99)
        d0 = gen.sample_domain(idx=0, curriculum_mode="auto")
        d1 = gen.sample_domain(idx=1, curriculum_mode="auto")
        self.assertEqual(d0.curriculum_mode, "semantic_aligned")
        self.assertEqual(d1.curriculum_mode, "counter_intuitive")

        wm = LabWorldV4(d0.spec, pfn=self.pfn)
        cands = d0.spec.sample_random(7, respect_constraints=True)
        hist = []
        for idx_c, c in enumerate(cands, 1):
            out = d0.oracle_fn(c, True)
            wm.observe(c, out)
            hist.append({"step": idx_c, "conditions": c, "outcomes": out})

        msgs = build_proposer_messages(d0.spec, hist, n_proposals=3)
        self.assertIn("[#1 BEST]", msgs[1]["content"])
        self.assertIn("[WORST]", msgs[1]["content"])

        cal = run_on_policy_calibration(wm, d0.oracle_fn, cands[:1], top_k=1)
        self.assertEqual(cal["n_after"], 8)

    def test_multiturn_verifiable_reward_and_k2_dapo(self) -> None:
        self.assertEqual(compute_group_advantages([1.0, 1.0, 1.0]), [0.0, 0.0, 0.0])
        self.assertEqual(overlong_penalty("short"), 0.0)
        self.assertGreater(overlong_penalty("x" * 1700), 0.5)
        self.assertFalse(is_informative_group([0.5, 0.5, 0.5], [True, True, True]))
        self.assertFalse(is_informative_group([0.1, 0.2], [False, False]))

        # Verify gamma-discounted turn returns credit Turn 0 when Turn 3 achieves breakthrough
        disc_r = compute_discounted_turn_returns([0.0, 0.0, 0.0, 1.0], terminal_bonus=0.5, gamma=0.8)
        self.assertGreater(disc_r[0], 0.5)

        # Verify selective_token_logps matches exact log_softmax without full vocab allocation
        dummy_logits = torch.randn((3, 7, 50), dtype=torch.float32)
        dummy_tgts = torch.randint(0, 50, (3, 7))
        exact_lp = torch.gather(torch.log_softmax(dummy_logits, dim=-1), -1, dummy_tgts.unsqueeze(-1)).squeeze(-1)
        sel_lp = selective_token_logps(dummy_logits, dummy_tgts)
        self.assertTrue(torch.allclose(exact_lp, sel_lp, atol=1e-5))

        # Verify post-EOS mask includes first EOS and masks strictly after
        eos_mask = build_post_eos_mask(torch.tensor([[5, 9, 2, 2, 7]]), eos_token_id=2)
        self.assertEqual(eos_mask[0].tolist(), [1.0, 1.0, 1.0, 0.0, 0.0])

        logits_p = torch.nn.Parameter(torch.randn((4, 8, 6), dtype=torch.float32))
        targets = torch.randint(0, 6, (4, 8))
        mask = torch.ones((4, 8))
        with torch.no_grad():
            old_lp = torch.gather(torch.log_softmax(logits_p, dim=-1), -1, targets.unsqueeze(-1)).squeeze(-1)
            ref_lp = old_lp.clone()
        opt = torch.optim.SGD([logits_p], lr=0.3)
        losses, max_dev = dapo_minibatch_update(
            logp_fn=lambda: torch.gather(torch.log_softmax(logits_p, dim=-1), -1, targets.unsqueeze(-1)).squeeze(-1),
            old_logps=old_lp,
            advantages=torch.tensor([1.0, -0.5, 0.2, -0.7]),
            mask=mask,
            optimizer=opt,
            k_epochs=2,
            ref_logps=ref_lp,
            kl_beta=0.01,
        )
        self.assertEqual(len(losses), 2)
        self.assertGreater(max_dev, 1e-4)

        trainer = UniversalDAPOTrainer(gt_mix_ratio=0.20, group_size=4, k_epochs=2)
        dry = trainer.run_dry_run(steps=2)
        self.assertEqual(dry["status"], "dry_run_ok")
        self.assertGreater(dry["logs"][0]["epoch2_max_ratio_dev"], 0.0)

    def test_structured_cot_sft_and_hybrid_heldout_eval(self) -> None:
        chat_rows = generate_chat_tools_sft(n_examples=28, seed=42)
        self.assertEqual(len(chat_rows), 28)

        prop_rows = generate_proposer_sft(n_examples=6, pfn=self.pfn, seed=42)
        self.assertEqual(len(prop_rows), 6)
        self.assertIn("Spearman correlations", prop_rows[0]["target"])
        self.assertIn("Batch strategy", prop_rows[0]["target"])

        datasets = load_all_real_benchmark_datasets()
        ds = datasets[0]
        # Verify nearest_pool_position snaps continuous floats to closest pool item (not default index 0!)
        enc = MixedInputEncoder(ds.spec)
        pool_sub = ds.records[:20]
        pool_flat = enc.to_flat_numeric(pool_sub)
        perturbed = dict(pool_sub[13])
        for v in ds.spec.variables:
            if v.kind == "continuous":
                perturbed[v.name] = float(perturbed[v.name]) + 1e-4 * (v.high - v.low)
        self.assertEqual(nearest_pool_position(enc, pool_flat, perturbed), 13)

        res = evaluate_heldout_sequential(
            ds.spec,
            ds.records[:100],
            ds.targets[:100],
            n_init=4,
            budget=5,
            seeds=2,
            pfn=self.pfn,
            candidate_generator_fn=lambda dom, hist, avail, k: avail[:k],
        )
        self.assertIn("LabWorld_v4_Planner", res["results"])
        self.assertIn("Hybrid_Brain_WM", res["results"])


if __name__ == "__main__":
    unittest.main()
