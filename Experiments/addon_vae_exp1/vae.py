"""[OUR CODE] Drop-in Variational AutoEncoder for LatentTSF (add-on Part B, approach A).

Same widths and the same interface as the authors' MLP ``AutoEncoder`` (my_AE.py):
  * applied per time step: (batch, seq_len, C) -> (batch, seq_len, D)
  * ``encode(x)`` returns the posterior MEAN mu, deterministically. Stage 2 (my_train.py)
    therefore sees a fixed latent target, exactly as with the frozen AE, and the paper's
    losses (alpha=10 L_Pred + beta=15 L_Align) and metrics (MSE/MAE) apply unchanged.
  * ``decode(z)`` maps a latent back to observations.
  * ``.encoder`` / ``.decoder`` submodules exist, so my_train.py's freeze logic works.

Only Stage 1 differs from the AE: the encoder outputs (mu, log sigma^2), training samples
z = mu + sigma * eps and adds beta_kl * KL(q(z|x) || N(0, I)) to the L1 reconstruction.
"""
from __future__ import annotations

import torch
import torch.nn as nn

LATENT_ACTS = ("relu", "softplus", "none")


def _act(name: str) -> nn.Module:
    return {"relu": nn.ReLU(), "softplus": nn.Softplus(), "none": nn.Identity()}[name]


class GaussianEncoder(nn.Module):
    """C -> d_ff -> (mu, logvar) in R^D. With latent_act='relu' mu lives in the same
    non-negative orthant as the AE's latent (the AE encoder ends in a ReLU)."""

    def __init__(self, enc_in: int, d_ff: int, d_model: int, latent_act: str = "relu"):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(enc_in, d_ff), nn.ReLU())
        self.mu_head = nn.Linear(d_ff, d_model)
        self.logvar_head = nn.Linear(d_ff, d_model)
        self.latent_act = _act(latent_act)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        mu = self.latent_act(self.mu_head(h))
        logvar = self.logvar_head(h).clamp(-8.0, 8.0)  # numerical safety
        return mu, logvar


class VariationalAutoEncoder(nn.Module):
    def __init__(self, enc_in: int, d_model: int, d_ff: int, latent_act: str = "relu"):
        super().__init__()
        assert latent_act in LATENT_ACTS, latent_act
        self.enc_in, self.d_model, self.d_ff, self.latent_act_name = enc_in, d_model, d_ff, latent_act
        self.encoder = GaussianEncoder(enc_in, d_ff, d_model, latent_act)
        self.decoder = nn.Sequential(  # identical to the AE decoder
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, enc_in),
        )
        self.last_kl = torch.zeros(())

    # ---- interface used by the authors' my_train.py (Stage 2) --------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encoder(x)
        return mu

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    # ---- Stage 1 ------------------------------------------------------------------------
    @staticmethod
    def kl_to_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Mean over batch, time and latent dims (same scale as the mean L1 reconstruction)."""
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu, logvar = self.encoder(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        self.last_kl = self.kl_to_standard_normal(mu, logvar)
        return self.decode(z)
