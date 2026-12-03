"""InContextLabPFN v3: Config-Safe Checkpoints, Per-Context Z-Score, & Categorical Permutation Invariance."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import MixedEncodedBatch
from .pfn_prior import ExpandedScientificPriorSampler


class MixedDistanceCrossAttention(nn.Module):
    """Multi-head attention with learned multi-scale mixed distance bias (continuous L2^2 + categorical mismatch)."""

    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.log_gamma = nn.Parameter(torch.linspace(0.4, 2.2, n_heads))

    def forward(
        self,
        h_q: torch.Tensor,
        h_kv: torch.Tensor,
        sq_dist: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Nq, D = h_q.shape
        Nc = h_kv.shape[1]
        q = self.q_proj(h_q).view(B, Nq, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h_kv).view(B, Nc, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h_kv).view(B, Nc, self.n_heads, self.d_head).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        gamma = torch.exp(self.log_gamma).view(1, self.n_heads, 1, 1)
        logits = logits - gamma * sq_dist.unsqueeze(1)

        attn = F.softmax(logits, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, Nq, D)
        return self.out_proj(out), attn.mean(dim=1)


class InContextLabPFNv3(nn.Module):
    """Mixed-type (continuous + categorical token embeddings + mask) In-Context PFN v3."""

    def __init__(
        self,
        max_cont: int = 16,
        max_cat: int = 6,
        max_cat_vocab: int = 32,
        d_model: int = 96,
        d_cat_emb: int = 8,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.max_cont = max_cont
        self.max_cat = max_cat
        self.max_cat_vocab = max_cat_vocab
        self.d_model = d_model
        self.d_cat_emb = d_cat_emb
        self.n_heads = n_heads

        self.cat_emb = nn.Embedding(max_cat_vocab + 1, d_cat_emb, padding_idx=0)
        self.cat_dist_weight = nn.Parameter(torch.tensor(0.35))

        in_dim = max_cont * 2 + max_cat * d_cat_emb + max_cat
        self.x_enc = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.xy_enc = nn.Sequential(
            nn.Linear(in_dim + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.ctx_self1 = MixedDistanceCrossAttention(d_model, n_heads)
        self.ctx_n1 = nn.LayerNorm(d_model)
        self.ctx_ff1 = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.ctx_n2 = nn.LayerNorm(d_model)

        self.ctx_self2 = MixedDistanceCrossAttention(d_model, n_heads)
        self.ctx_n3 = nn.LayerNorm(d_model)
        self.ctx_ff2 = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.ctx_n4 = nn.LayerNorm(d_model)

        self.cross1 = MixedDistanceCrossAttention(d_model, n_heads)
        self.q_n1 = nn.LayerNorm(d_model)
        self.q_ff1 = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.q_n2 = nn.LayerNorm(d_model)

        self.cross2 = MixedDistanceCrossAttention(d_model, n_heads)
        self.q_n3 = nn.LayerNorm(d_model)
        self.q_ff2 = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.q_n4 = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model + 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )

    def get_config(self) -> Dict[str, int]:
        return {
            "max_cont": self.max_cont,
            "max_cat": self.max_cat,
            "max_cat_vocab": self.max_cat_vocab,
            "d_model": self.d_model,
            "d_cat_emb": self.d_cat_emb,
            "n_heads": self.n_heads,
        }

    def _encode_inputs(
        self,
        x_cont: torch.Tensor,
        cont_mask: torch.Tensor,
        x_cat: torch.Tensor,
        cat_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, N, _ = x_cont.shape
        emb = self.cat_emb(torch.clamp(x_cat, 0, self.max_cat_vocab)) * cat_mask.unsqueeze(-1)
        emb_flat = emb.view(B, N, -1)
        return torch.cat([x_cont * cont_mask, cont_mask, emb_flat, cat_mask], dim=-1)

    def _mixed_sq_dist(
        self,
        xc1: torch.Tensor,
        cm1: torch.Tensor,
        xk1: torch.Tensor,
        km1: torch.Tensor,
        xc2: torch.Tensor,
        cm2: torch.Tensor,
        xk2: torch.Tensor,
        km2: torch.Tensor,
    ) -> torch.Tensor:
        diff = (xc1.unsqueeze(2) - xc2.unsqueeze(1)) * (cm1.unsqueeze(2) * cm2.unsqueeze(1))
        cont_d2 = torch.sum(diff * diff, dim=-1)
        cat_active = km1.unsqueeze(2) * km2.unsqueeze(1)
        mismatch = (xk1.unsqueeze(2) != xk2.unsqueeze(1)).float() * cat_active
        cat_w = F.softplus(self.cat_dist_weight)
        return cont_d2 + cat_w * torch.sum(mismatch, dim=-1)

    def forward(
        self,
        x_ctx_cont: torch.Tensor,
        ctx_cont_mask: torch.Tensor,
        x_ctx_cat: torch.Tensor,
        ctx_cat_mask: torch.Tensor,
        y_ctx: torch.Tensor,
        x_qry_cont: torch.Tensor,
        qry_cont_mask: torch.Tensor,
        x_qry_cat: torch.Tensor,
        qry_cat_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (mean [B, Nq], std [B, Nq]) with automatic per-context y standardization."""
        B, Nc, _ = x_ctx_cont.shape
        Nq = x_qry_cont.shape[1]
        if Nc == 0:
            return torch.full((B, Nq), 0.5, device=x_qry_cont.device), torch.full((B, Nq), 0.25, device=x_qry_cont.device)

        # Per-context affine standardization so skewed real y ranges never suffer 0.5 pull bias
        if Nc >= 2:
            y_mu = y_ctx.mean(dim=1, keepdim=True)
            y_sd = torch.clamp(y_ctx.std(dim=1, unbiased=False, keepdim=True), min=0.05)
        else:
            y_mu = y_ctx.mean(dim=1, keepdim=True)
            y_sd = torch.full_like(y_mu, 0.20)
        y_ctx_z = (y_ctx - y_mu) / y_sd

        cc_dist = self._mixed_sq_dist(
            x_ctx_cont, ctx_cont_mask, x_ctx_cat, ctx_cat_mask,
            x_ctx_cont, ctx_cont_mask, x_ctx_cat, ctx_cat_mask,
        )
        qc_dist = self._mixed_sq_dist(
            x_qry_cont, qry_cont_mask, x_qry_cat, qry_cat_mask,
            x_ctx_cont, ctx_cont_mask, x_ctx_cat, ctx_cat_mask,
        )

        feat_c = self._encode_inputs(x_ctx_cont, ctx_cont_mask, x_ctx_cat, ctx_cat_mask)
        feat_q = self._encode_inputs(x_qry_cont, qry_cont_mask, x_qry_cat, qry_cat_mask)

        h_c = self.xy_enc(torch.cat([feat_c, y_ctx_z.unsqueeze(-1)], dim=-1))
        h_q = self.x_enc(feat_q)

        a1, _ = self.ctx_self1(h_c, h_c, cc_dist)
        h_c = self.ctx_n1(h_c + a1)
        h_c = self.ctx_n2(h_c + self.ctx_ff1(h_c))

        a2, _ = self.ctx_self2(h_c, h_c, cc_dist)
        h_c = self.ctx_n3(h_c + a2)
        h_c = self.ctx_n4(h_c + self.ctx_ff2(h_c))

        c1, _ = self.cross1(h_q, h_c, qc_dist)
        h_q = self.q_n1(h_q + c1)
        h_q = self.q_n2(h_q + self.q_ff1(h_q))

        c2, attn = self.cross2(h_q, h_c, qc_dist)
        h_q = self.q_n3(h_q + c2)
        h_q = self.q_n4(h_q + self.q_ff2(h_q))

        nw_mean_z = torch.bmm(attn, y_ctx_z.unsqueeze(-1)).squeeze(-1)
        y_diff2 = (y_ctx_z.unsqueeze(1) - nw_mean_z.unsqueeze(-1)).square()
        nw_std_z = torch.sqrt(torch.sum(attn * y_diff2, dim=-1) + 1e-4)

        head_in = torch.cat([h_q, nw_mean_z.unsqueeze(-1), nw_std_z.unsqueeze(-1)], dim=-1)
        out = self.head(head_in)
        mean_z = nw_mean_z + 0.45 * out[..., 0]
        log_var_z = torch.clamp(out[..., 1], min=-5.0, max=1.5)
        std_z = torch.sqrt(torch.exp(log_var_z) + (0.25 * nw_std_z) ** 2 + 1e-4)

        mean = mean_z * y_sd + y_mu
        std = std_z * y_sd
        return mean, std


def heteroscedastic_nll_loss(mean: torch.Tensor, std: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    var = torch.clamp(std.square(), min=1e-5)
    return 0.5 * torch.mean(torch.log(var) + (target - mean).square() / var)


def save_pfn_v3_checkpoint(model: InContextLabPFNv3, path: Path) -> None:
    """Save self-describing checkpoint containing both architecture config and state_dict."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.get_config(), "state_dict": model.state_dict()}, path)


class PretrainedLabPFNv3:
    """Config-aware wrapper supporting arbitrary GPU checkpoint sizes + permutation-invariant inference."""

    DEFAULT_CKPT = Path(__file__).resolve().parents[1] / "weights" / "pfn_v3.pt"

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        auto_pretrain: bool = True,
        pretrain_steps: int = 180,
        seed: int = 42,
        device: Optional[str] = None,
        model_config: Optional[Dict[str, int]] = None,
        n_cat_permutations: int = 3,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else self.DEFAULT_CKPT
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.n_cat_permutations = max(1, n_cat_permutations)
        cfg = model_config or {}
        self.model = InContextLabPFNv3(**cfg).to(self.device)
        self.is_trained = False

        if self.checkpoint_path.exists():
            try:
                payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
                if isinstance(payload, dict) and "state_dict" in payload and "config" in payload:
                    self.model = InContextLabPFNv3(**payload["config"]).to(self.device)
                    self.model.load_state_dict(payload["state_dict"])
                    self.is_trained = True
                elif isinstance(payload, dict):
                    # Legacy raw state_dict: infer d_model & d_cat_emb from weight shapes if needed
                    inferred_d = int(payload["x_enc.0.weight"].shape[0])
                    inferred_cat_emb = int(payload["cat_emb.weight"].shape[1])
                    self.model = InContextLabPFNv3(d_model=inferred_d, d_cat_emb=inferred_cat_emb).to(self.device)
                    self.model.load_state_dict(payload)
                    self.is_trained = True
            except Exception as exc:
                # Never silently overwrite an existing user checkpoint on load failure!
                raise RuntimeError(f"Failed to load PFN v3 checkpoint at {self.checkpoint_path}: {exc}") from exc

        if not self.is_trained and auto_pretrain:
            self.pretrain(steps=pretrain_steps, seed=seed, save=not self.checkpoint_path.exists())

    def pretrain(
        self,
        steps: int = 180,
        batch_size: int = 16,
        lr: float = 1.2e-3,
        seed: int = 42,
        save: bool = True,
    ) -> float:
        sampler = ExpandedScientificPriorSampler(seed=seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.model.train()
        last_loss = 0.0
        for _ in range(steps):
            n_ctx = int(sampler.rng.integers(5, 36))
            b = sampler.sample_batch(batch_size=batch_size, n_ctx=n_ctx, n_qry=20)
            t = {k: torch.from_numpy(v).to(self.device) for k, v in b.items()}
            mean, std = self.model(
                t["x_ctx_cont"], t["ctx_cont_mask"], t["x_ctx_cat"], t["ctx_cat_mask"], t["y_ctx"],
                t["x_qry_cont"], t["qry_cont_mask"], t["x_qry_cat"], t["qry_cat_mask"],
            )
            loss = heteroscedastic_nll_loss(mean, std, t["y_qry"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())

        self.model.eval()
        self.is_trained = True
        if save and self.checkpoint_path:
            save_pfn_v3_checkpoint(self.model, self.checkpoint_path)
        return last_loss

    @torch.no_grad()
    def predict(
        self,
        ctx_batch: MixedEncodedBatch,
        y_ctx: np.ndarray,
        qry_batch: MixedEncodedBatch,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        nq = qry_batch.x_cont.shape[0]
        if len(y_ctx) == 0:
            return np.full(nq, 0.5, dtype=float), np.full(nq, 0.25, dtype=float)

        has_cats = bool(np.any(ctx_batch.cat_mask > 0.5) or np.any(qry_batch.cat_mask > 0.5))
        K = self.n_cat_permutations if has_cats else 1
        vocab_sz = self.model.max_cat_vocab

        # Build K deterministic token permutations (token 0 stays 0) to eliminate static embedding index bias
        xc_c = np.repeat(ctx_batch.x_cont[None, ...], K, axis=0)
        cm_c = np.repeat(ctx_batch.cont_mask[None, ...], K, axis=0)
        km_c = np.repeat(ctx_batch.cat_mask[None, ...], K, axis=0)
        yc = np.repeat(np.asarray(y_ctx, dtype=np.float32)[None, :], K, axis=0)

        xc_q = np.repeat(qry_batch.x_cont[None, ...], K, axis=0)
        cm_q = np.repeat(qry_batch.cont_mask[None, ...], K, axis=0)
        km_q = np.repeat(qry_batch.cat_mask[None, ...], K, axis=0)

        xk_c = np.zeros((K, *ctx_batch.x_cat.shape), dtype=np.int64)
        xk_q = np.zeros((K, *qry_batch.x_cat.shape), dtype=np.int64)
        rng = np.random.default_rng(17)
        for p_idx in range(K):
            if p_idx == 0:
                xk_c[p_idx] = ctx_batch.x_cat
                xk_q[p_idx] = qry_batch.x_cat
            else:
                lut = np.zeros(vocab_sz + 1, dtype=np.int64)
                lut[1:] = rng.permutation(np.arange(1, vocab_sz + 1))
                xk_c[p_idx] = lut[np.clip(ctx_batch.x_cat, 0, vocab_sz)]
                xk_q[p_idx] = lut[np.clip(qry_batch.x_cat, 0, vocab_sz)]

        mean_t, std_t = self.model(
            torch.from_numpy(xc_c).to(self.device),
            torch.from_numpy(cm_c).to(self.device),
            torch.from_numpy(xk_c).to(self.device),
            torch.from_numpy(km_c).to(self.device),
            torch.from_numpy(yc).to(self.device),
            torch.from_numpy(xc_q).to(self.device),
            torch.from_numpy(cm_q).to(self.device),
            torch.from_numpy(xk_q).to(self.device),
            torch.from_numpy(km_q).to(self.device),
        )
        means = mean_t.cpu().numpy().astype(float)
        stds = std_t.cpu().numpy().astype(float)
        ens_mean = np.mean(means, axis=0)
        ens_var = np.mean(stds ** 2, axis=0) + np.var(means, axis=0)
        return ens_mean, np.clip(np.sqrt(ens_var), 0.02, 0.70)
