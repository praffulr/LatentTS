"""[OUR CODE] Variational AutoEncoder for LatentTSF, experiment 2 (variational encode).

Identical to experiment 1's ``vae.py`` except for three changes:
  1. no ReLU on the mean head: mu is a plain linear output (signed, like the N(0, I) prior);
  2. no clamping of the log-variance head;
  3. ``encode(x)`` performs variational inference: it returns a SAMPLE z = mu + sigma * eps from
     q(z|x), not mu. The authors' my_train.py calls encode() for the inputs Z_X and the targets
     Z_Y during training, and for Z_X at test time, so every Stage-2 latent is a posterior sample.

Unchanged: same widths and interface as the authors' MLP ``AutoEncoder`` (my_AE.py), applied per
time step ((batch, seq_len, C) -> (batch, seq_len, D)); ``decode(z)``; ``.encoder`` / ``.decoder``
submodules for my_train.py's freeze logic; Stage 1 trains with L1 reconstruction + beta_kl * KL.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GaussianEncoder(nn.Module):
    """C -> d_ff -> (mu, logvar) in R^D."""

    def __init__(self, enc_in: int, d_ff: int, d_model: int):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(enc_in, d_ff), nn.ReLU())
        self.mu_head = nn.Linear(d_ff, d_model)      # change 1: no activation on mu
        self.logvar_head = nn.Linear(d_ff, d_model)  # change 2: no clamping of logvar

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.mu_head(h), self.logvar_head(h)


class VariationalAutoEncoder(nn.Module):
    def __init__(self, enc_in: int, d_model: int, d_ff: int):
        super().__init__()
        self.enc_in, self.d_model, self.d_ff = enc_in, d_model, d_ff
        self.encoder = GaussianEncoder(enc_in, d_ff, d_model)
        self.decoder = nn.Sequential(  # identical to the AE decoder
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, enc_in),
        )
        self.last_kl = torch.zeros(())

    # ---- interface used by the authors' my_train.py (Stage 2) --------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Change 3: variational inference, a reparameterised sample from q(z|x)."""
        mu, logvar = self.encoder(x)
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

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
