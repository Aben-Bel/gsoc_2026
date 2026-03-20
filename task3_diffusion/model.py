"""
Task 3: Diffusion model for jet image latent space.

Operates on 256D latent vectors from the Task 1 autoencoder.
Predicts epsilon (noise) added to latent vectors; reconstruction uses
the closed-form z0 = (z_t - sqrt(1-alpha_bar)*eps) / sqrt(alpha_bar).

Architecture: Residual MLP with per-block timestep conditioning.
  Each block: LayerNorm -> Linear -> SiLU -> Linear -> add timestep -> add residual.
  Timestep injected at EVERY block (not just input), following EDM/DiT practice.

Noise schedule: cosine (Nichol & Dhariwal 2021, arXiv:2102.09672)
Training loss: Min-SNR weighted MSE (Hang et al. 2023, arXiv:2204.00227, gamma=5)
"""

import math
import torch
import torch.nn as nn
import pytorch_lightning as pl


def cosine_beta_schedule(T, s=0.008):
    """Cosine noise schedule (Nichol & Dhariwal 2021)."""
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1 + s) * (math.pi / 2)) ** 2
    alphas_cumprod = f / f[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clamp(betas, max=0.999)
    alphas_cumprod = alphas_cumprod[1:]
    return betas.float(), alphas_cumprod.float()


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal positional embedding for timestep t."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half_dim = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half_dim, device=t.device) / half_dim
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResidualBlock(nn.Module):
    """Residual block with timestep conditioning.

    LayerNorm(x) -> Linear -> SiLU -> Linear -> + t_proj(t_emb) -> + residual
    """

    def __init__(self, hidden_dim, t_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.t_proj = nn.Linear(t_dim, hidden_dim)

    def forward(self, x, t_emb):
        residual = x
        h = self.norm(x)
        h = self.act(self.linear1(h))
        h = self.linear2(h)
        h = h + self.t_proj(t_emb)
        return h + residual


class ResidualDenoisingMLP(nn.Module):
    """Residual MLP with per-block timestep injection."""

    def __init__(self, latent_dim=256, hidden_dim=1024, n_blocks=4, t_embed_dim=128):
        super().__init__()

        self.t_embed = SinusoidalEmbedding(t_embed_dim)
        self.t_proj = nn.Sequential(
            nn.Linear(t_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.input_proj = nn.Linear(latent_dim, hidden_dim)

        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, hidden_dim) for _ in range(n_blocks)
        ])

        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(self, z_t, t):
        t_emb = self.t_proj(self.t_embed(t))
        h = self.input_proj(z_t)
        for block in self.blocks:
            h = block(h, t_emb)
        h = self.output_norm(h)
        return self.output_proj(h)


class LitDiffusion(pl.LightningModule):
    def __init__(self, latent_dim=256, hidden_dim=1024, n_blocks=4,
                 T=1000, learning_rate=2e-4, snr_gamma=5.0):
        """
        Args:
            snr_gamma: Min-SNR weighting clamp (arXiv:2204.00227).
                0 = uniform weighting; 5.0 = paper recommendation.
                Downweights easy (low-noise) timesteps, clips weight for hard (high-noise).
        """
        super().__init__()
        self.save_hyperparameters()
        self.T = T
        self.learning_rate = learning_rate
        self.snr_gamma = snr_gamma

        self.model = ResidualDenoisingMLP(
            latent_dim=latent_dim, hidden_dim=hidden_dim, n_blocks=n_blocks,
        )

        betas, alphas_cumprod = cosine_beta_schedule(T)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1 - alphas_cumprod))

        # Min-SNR weights
        snr = alphas_cumprod / (1 - alphas_cumprod)
        if snr_gamma > 0:
            min_snr_weights = torch.clamp(snr, max=snr_gamma) / snr
        else:
            min_snr_weights = torch.ones_like(snr)
        self.register_buffer("min_snr_weights", min_snr_weights)

    def forward_diffuse(self, z_0, t, noise=None):
        """q(z_t | z_0) = sqrt(alpha_bar_t) * z_0 + sqrt(1 - alpha_bar_t) * epsilon"""
        if noise is None:
            noise = torch.randn_like(z_0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t].unsqueeze(1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(1)
        z_t = sqrt_alpha * z_0 + sqrt_one_minus * noise
        return z_t, noise

    def training_step(self, batch, batch_idx):
        z_0 = batch
        t = torch.randint(0, self.T, (z_0.shape[0],), device=z_0.device)
        z_t, noise = self.forward_diffuse(z_0, t)
        noise_pred = self.model(z_t, t)

        per_sample_loss = ((noise_pred - noise) ** 2).mean(dim=1)
        weights = self.min_snr_weights[t]
        loss = (per_sample_loss * weights).mean()

        self.log("train/loss", loss, prog_bar=True, batch_size=z_0.shape[0])
        return loss

    def validation_step(self, batch, batch_idx):
        z_0 = batch
        t = torch.randint(0, self.T, (z_0.shape[0],), device=z_0.device)
        z_t, noise = self.forward_diffuse(z_0, t)
        noise_pred = self.model(z_t, t)
        loss = nn.functional.mse_loss(noise_pred, noise)
        self.log("val/loss", loss, prog_bar=True, batch_size=z_0.shape[0])
        return loss

    @torch.no_grad()
    def eps_to_z0(self, z_t, t):
        """Predict z0 from noisy z_t via epsilon prediction and closed-form conversion."""
        eps_pred = self.model(z_t, t)
        alpha_bar_t = self.alphas_cumprod[t].unsqueeze(1)
        return (z_t - torch.sqrt(1 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t)

    @torch.no_grad()
    def ddim_reverse_step(self, z_t, t):
        """DDIM deterministic reverse step (Song et al. 2020, arXiv:2010.02502)."""
        alpha_bar_t = self.alphas_cumprod[t].unsqueeze(1)
        eps_pred = self.model(z_t, t)
        z0_pred = (z_t - torch.sqrt(1 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t)
        if t[0].item() > 0:
            alpha_bar_prev = self.alphas_cumprod[t - 1].unsqueeze(1)
            return torch.sqrt(alpha_bar_prev) * z0_pred + torch.sqrt(1 - alpha_bar_prev) * eps_pred
        return z0_pred

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
