"""PyTorch CNN + 1D-Conv Physics-Informed Deep Generative Multimodal World Model."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.multimodal import IMAGE_SIZE, PROCESS_TIMES, WAVELENGTHS


class _MultimodalCVAE(nn.Module):
    """True multimodal CVAE using 1D-Conv (spectra), 2D-CNN (images), and MLP (process/scalars)."""

    def __init__(
        self,
        x_dim: int = 3,
        spec_dim: int = 40,
        proc_dim: int = 20,
        img_size: int = IMAGE_SIZE,
        z_dim: int = 8,
    ) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.spec_dim = spec_dim
        self.proc_dim = proc_dim
        self.img_size = img_size
        self.z_dim = z_dim

        # 1D-Conv encoder for UV-Vis spectrum -> 32D
        self.spec_conv = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        # 2D-CNN encoder for 16x16 morphology microscopy image -> 16D
        self.img_cnn = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        # Process trajectory encoder -> 16D
        self.proc_enc = nn.Sequential(
            nn.Linear(proc_dim, 16),
            nn.SiLU(),
        )

        # Shared fusion encoder q(z | x, spectrum, process_log, image, y_corr)
        fusion_in = x_dim + 32 + 16 + 16 + 1  # 68D
        self.encoder_net = nn.Sequential(
            nn.Linear(fusion_in, 48),
            nn.SiLU(),
        )
        self.enc_mu = nn.Linear(48, z_dim)
        self.enc_logvar = nn.Linear(48, z_dim)

        # Conditional Prior p(z | x)
        self.prior_net = nn.Sequential(
            nn.Linear(x_dim, 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
        )
        self.prior_mu = nn.Linear(32, z_dim)
        self.prior_logvar = nn.Linear(32, z_dim)

        # Multimodal Decoders p(spectrum, process_log, image, yield | z, x)
        self.dec_trunk = nn.Sequential(
            nn.Linear(z_dim + x_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.spectrum_head = nn.Linear(64, spec_dim)
        self.process_head = nn.Linear(64, proc_dim)
        self.image_head = nn.Sequential(
            nn.Linear(64, 128),
            nn.SiLU(),
            nn.Linear(128, img_size * img_size),
        )
        self.yield_head = nn.Linear(64, 1)

    def encode(
        self,
        x: torch.Tensor,
        spec: torch.Tensor,
        proc: torch.Tensor,
        img: torch.Tensor,
        y_scaled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spec_emb = self.spec_conv(spec.unsqueeze(1)).flatten(1)  # (B, 32)
        img_emb = self.img_cnn(img.unsqueeze(1)).flatten(1)      # (B, 16)
        proc_emb = self.proc_enc(proc)                           # (B, 16)
        h = self.encoder_net(torch.cat([x, spec_emb, proc_emb, img_emb, y_scaled], dim=-1))
        return self.enc_mu(h), torch.clamp(self.enc_logvar(h), -6.0, 2.0)

    def prior(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.prior_net(x)
        return self.prior_mu(h), torch.clamp(self.prior_logvar(h), -5.0, 1.0)

    def decode(
        self, z: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.dec_trunk(torch.cat([z, x], dim=-1))
        spec_hat = self.spectrum_head(h)
        proc_hat = self.process_head(h)
        img_hat = torch.sigmoid(self.image_head(h)).view(-1, self.img_size, self.img_size)
        y_hat = self.yield_head(h)
        return spec_hat, proc_hat, img_hat, y_hat

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)


class MultimodalGenerativeWorldModel:
    """Online-trainable Physics-Informed Deep Generative Multimodal World Model."""

    def __init__(self, z_dim: int = 8, seed: int = 42) -> None:
        self.z_dim = int(z_dim)
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        self.device = torch.device("cpu")
        self.net = _MultimodalCVAE(z_dim=self.z_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=4e-3, weight_decay=1e-4)

        self._X_buf: list[np.ndarray] = []
        self._spec_buf: list[np.ndarray] = []
        self._proc_buf: list[np.ndarray] = []
        self._img_buf: list[np.ndarray] = []
        self._y_buf: list[float] = []
        self._obs_latents: np.ndarray | None = None

    @property
    def n_obs(self) -> int:
        return len(self._y_buf)

    @staticmethod
    def _physics_losses(
        s_hat: torch.Tensor,
        p_hat: torch.Tensor,
        y_hat: torch.Tensor,
        y_target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1) Non-negativity for absorbance/intensity & conversion
        non_neg = F.relu(-s_hat).mean() + F.relu(-p_hat).mean()
        # 2) Spectral second-derivative smoothness
        smooth = ((s_hat[:, 2:] - 2.0 * s_hat[:, 1:-1] + s_hat[:, :-2]) ** 2).mean()
        # 3) Zero-conversion initial boundary condition at t=0
        bc_t0 = (p_hat[:, 0] ** 2).mean()
        # 4) Latent-to-yield consistency (Beer-Lambert / kinetic alignment)
        yield_cons = F.smooth_l1_loss(y_hat, y_target, beta=0.15)
        return non_neg, smooth, bc_t0, yield_cons

    def fit_online(
        self,
        X: np.ndarray,
        spectra: np.ndarray,
        process_logs: np.ndarray,
        y_corr: np.ndarray,
        images: np.ndarray | None = None,
        epochs: int = 35,
    ) -> float:
        """Append batch observations and run fast Physics-Informed Huber-CVAE online update."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float32))
        spec_arr = np.atleast_2d(np.asarray(spectra, dtype=np.float32))
        proc_arr = np.atleast_2d(np.asarray(process_logs, dtype=np.float32))
        y_arr = np.asarray(y_corr, dtype=np.float32).ravel()
        if images is None:
            img_arr = np.zeros((len(y_arr), IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        else:
            img_arr = np.asarray(images, dtype=np.float32)
            if img_arr.ndim == 2:
                img_arr = img_arr[None, :, :]

        for i in range(len(y_arr)):
            self._X_buf.append(X_arr[i].copy())
            self._spec_buf.append(spec_arr[i].copy())
            self._proc_buf.append(proc_arr[i].copy())
            self._img_buf.append(img_arr[i].copy())
            self._y_buf.append(float(y_arr[i]))

        X_t = torch.tensor(np.vstack(self._X_buf), dtype=torch.float32, device=self.device)
        S_t = torch.tensor(np.vstack(self._spec_buf), dtype=torch.float32, device=self.device)
        P_t = torch.tensor(np.vstack(self._proc_buf), dtype=torch.float32, device=self.device)
        I_t = torch.tensor(np.stack(self._img_buf, axis=0), dtype=torch.float32, device=self.device)
        Y_t = torch.tensor(np.asarray(self._y_buf, dtype=np.float32)[:, None] / 6.0, device=self.device)

        self.net.train()
        last_loss = 0.0
        for _ in range(int(epochs)):
            self.optimizer.zero_grad()
            q_mu, q_logvar = self.net.encode(X_t, S_t, P_t, I_t, Y_t)
            p_mu, p_logvar = self.net.prior(X_t)

            z = self.net.reparameterize(q_mu, q_logvar)
            s_hat, p_hat, i_hat, y_hat = self.net.decode(z, X_t)

            recon_s = F.smooth_l1_loss(s_hat, S_t, beta=0.15)
            recon_p = F.smooth_l1_loss(p_hat, P_t, beta=0.15)
            recon_img = F.smooth_l1_loss(i_hat, I_t, beta=0.10)

            kl = 0.5 * torch.mean(
                p_logvar - q_logvar
                + (torch.exp(q_logvar) + (q_mu - p_mu) ** 2) / torch.exp(p_logvar)
                - 1.0
            )
            s_prior, p_prior, i_prior, y_prior = self.net.decode(p_mu, X_t)
            prior_loss = (
                F.smooth_l1_loss(s_prior, S_t, beta=0.15)
                + F.smooth_l1_loss(p_prior, P_t, beta=0.15)
                + 1.5 * F.smooth_l1_loss(i_prior, I_t, beta=0.05)
            )
            non_neg, smooth, bc_t0, yield_cons = self._physics_losses(
                s_prior, p_prior, y_prior, Y_t
            )

            loss = (
                recon_s
                + recon_p
                + 2.0 * recon_img
                + 0.5 * prior_loss
                + 0.05 * kl
                + 0.30 * non_neg
                + 0.20 * smooth
                + 0.40 * bc_t0
                + 0.25 * yield_cons
            )
            loss.backward()
            self.optimizer.step()
            last_loss = float(loss.item())

        self.net.eval()
        with torch.no_grad():
            q_mu_eval, _ = self.net.encode(X_t, S_t, P_t, I_t, Y_t)
            self._obs_latents = q_mu_eval.cpu().numpy()
        return last_loss

    def rehearse(self, x: np.ndarray, n_samples: int = 12) -> dict[str, Any]:
        """Sample conditional generative predictions (spectrum, process, 16x16 image) for protocol x."""
        x_vec = np.clip(np.asarray(x, dtype=np.float32).ravel()[:3], 0.0, 1.0)
        x_t = torch.tensor(x_vec[None, :], dtype=torch.float32, device=self.device)

        self.net.eval()
        with torch.no_grad():
            p_mu, p_logvar = self.net.prior(x_t)
            p_std = torch.exp(0.5 * p_logvar)
            x_rep = x_t.repeat(int(n_samples), 1)
            eps = torch.randn((int(n_samples), self.z_dim), device=self.device)
            z_samples = p_mu.repeat(int(n_samples), 1) + eps * p_std.repeat(int(n_samples), 1)
            s_samples, p_samples, i_samples, _ = self.net.decode(z_samples, x_rep)

            s_np = s_samples.cpu().numpy()
            p_np = p_samples.cpu().numpy()
            i_np = i_samples.cpu().numpy()
            z_mean = p_mu[0].cpu().numpy()

        spec_mean = np.mean(s_np, axis=0)
        spec_std = np.std(s_np, axis=0)
        proc_mean = np.mean(p_np, axis=0)
        proc_std = np.std(p_np, axis=0)
        img_mean = np.mean(i_np, axis=0)

        idx_445 = int(np.argmin(np.abs(WAVELENGTHS - 445.0)))
        idx_520 = int(np.argmin(np.abs(WAVELENGTHS - 520.0)))
        idx_615 = int(np.argmin(np.abs(WAVELENGTHS - 615.0)))

        non_neg_viol = float(
            np.mean(np.maximum(-spec_mean, 0.0)) + np.mean(np.maximum(-proc_mean, 0.0))
        )
        spec_rough = float(np.mean((spec_mean[2:] - 2.0 * spec_mean[1:-1] + spec_mean[:-2]) ** 2))
        t0_err = float(abs(proc_mean[0]))
        defect_score = float(np.mean(img_mean < 0.25))

        nearest: list[dict[str, Any]] = []
        if self._obs_latents is not None and len(self._obs_latents) > 0:
            dists = np.linalg.norm(self._obs_latents - z_mean[None, :], axis=1)
            top_k = min(3, len(dists))
            for idx in np.argsort(dists)[:top_k]:
                nearest.append(
                    {
                        "x": [round(float(v), 3) for v in self._X_buf[idx]],
                        "y_corr": round(float(self._y_buf[idx]), 3),
                        "latent_dist": round(float(dists[idx]), 3),
                    }
                )

        return {
            "wavelengths": [round(float(w), 1) for w in WAVELENGTHS],
            "spectrum_mean": [round(float(v), 4) for v in spec_mean],
            "spectrum_std": [round(float(v), 4) for v in spec_std],
            "process_times": [round(float(t), 1) for t in PROCESS_TIMES],
            "process_mean": [round(float(v), 4) for v in proc_mean],
            "process_std": [round(float(v), 4) for v in proc_std],
            "image_mean": np.round(img_mean, 4).tolist(),
            "image_defect_score": round(defect_score, 4),
            "latent_z": [round(float(v), 4) for v in z_mean],
            "spectral_features": {
                "peak_445nm_byproduct": round(float(spec_mean[idx_445]), 4),
                "peak_520nm_product": round(float(spec_mean[idx_520]), 4),
                "peak_615nm_hill": round(float(spec_mean[idx_615]), 4),
            },
            "physics_metrics": {
                "non_negativity_violation": round(non_neg_viol, 5),
                "spectral_roughness": round(spec_rough, 5),
                "t0_boundary_error": round(t0_err, 5),
            },
            "nearest_experiments": nearest,
        }

    def evaluate_rmse(
        self,
        X_test: np.ndarray,
        true_spectra: np.ndarray,
        true_process: np.ndarray,
    ) -> tuple[float, float]:
        """Compute prior-mean (spectrum_rmse, process_rmse) across held-out test points."""
        s_rmse, p_rmse, _ = self.evaluate_multimodal_rmse(
            X_test, true_spectra, true_process, true_images=None
        )
        return s_rmse, p_rmse

    def evaluate_multimodal_rmse(
        self,
        X_test: np.ndarray,
        true_spectra: np.ndarray,
        true_process: np.ndarray,
        true_images: np.ndarray | None = None,
    ) -> tuple[float, float, float]:
        """Compute prior-mean (spectrum_rmse, process_rmse, image_rmse) across held-out test points."""
        X_t = torch.tensor(np.atleast_2d(np.asarray(X_test, dtype=np.float32)), device=self.device)
        self.net.eval()
        with torch.no_grad():
            p_mu, _ = self.net.prior(X_t)
            s_hat, p_hat, i_hat, _ = self.net.decode(p_mu, X_t)
            s_rmse = float(np.sqrt(np.mean((s_hat.cpu().numpy() - true_spectra) ** 2)))
            p_rmse = float(np.sqrt(np.mean((p_hat.cpu().numpy() - true_process) ** 2)))
            if true_images is not None:
                i_rmse = float(np.sqrt(np.mean((i_hat.cpu().numpy() - true_images) ** 2)))
            else:
                i_rmse = 0.0
        return s_rmse, p_rmse, i_rmse
