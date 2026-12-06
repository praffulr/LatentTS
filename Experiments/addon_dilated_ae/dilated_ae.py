"""[OUR CODE] Dilated depthwise temporal filter + the paper's per-step MLP AE.

Encoder, for input x of shape (batch, L, C):
  1. permute to (batch, C, L)
  2. temporal filter, one per channel (depthwise: groups = C, channels never mixed here):
     residual blocks  h <- h + GELU(DepthwiseConv1d_k3_dilation_d(h))  for d in (1, 2, 4, 4)
     receptive field 1 + 2 * (1 + 2 + 4 + 4) = 23 steps (about one day of ETTh1), which fits in
     the 24-step Stage-1 windows. The convolutions are zero-initialised, so training starts
     from the identity, i.e. from the paper's per-step AE.
  3. permute back to (batch, L, C), then the paper AE's encoder per time step:
     Linear(C -> d_ff) -> ReLU -> Linear(d_ff -> D)   (no final ReLU)
Decoder: the paper AE's decoder per time step, Linear(D -> d_ff) -> ReLU -> Linear(d_ff -> C);
each latent step is decoded at its own position.

Drop-in for the paper's MLP AE: latent (batch, L, D) for any length L, so the authors'
my_train.py uses it unchanged. Parameters = paper AE + 4 * (k * C + C)  (+112 on ETTh1).
"""
from __future__ import annotations

import torch
import torch.nn as nn

DILATIONS = (1, 2, 4, 4)
KERNEL = 3


class DilatedTemporalFilter(nn.Module):
    """Per-channel (depthwise) dilated convolutions over time, residual, length-preserving."""

    def __init__(self, channels: int, kernel: int = KERNEL, dilations: tuple[int, ...] = DILATIONS):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv1d(channels, channels, kernel, padding=d * (kernel - 1) // 2, dilation=d, groups=channels)
            for d in dilations)
        self.act = nn.GELU()
        for c in self.convs:  # start as the identity -> the paper's per-step AE
            nn.init.zeros_(c.weight)
            nn.init.zeros_(c.bias)
        self.receptive_field = 1 + (kernel - 1) * sum(dilations)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # (B, C, L) -> (B, C, L)
        for conv in self.convs:
            h = h + self.act(conv(h))
        return h


class DilatedDepthwiseAutoEncoder(nn.Module):
    def __init__(self, enc_in: int, d_model: int, d_ff: int):
        super().__init__()
        self.enc_in, self.d_model, self.d_ff = enc_in, d_model, d_ff
        self.encoder = nn.ModuleDict({   # .encoder / .decoder: same attribute names as the paper AE
            "temporal": DilatedTemporalFilter(enc_in),
            "mlp": nn.Sequential(        # the paper AE's encoder without its final ReLU
                nn.Linear(enc_in, d_ff),
                nn.ReLU(),
                nn.Linear(d_ff, d_model),
            ),
        })
        self.decoder = nn.Sequential(  # identical to the paper AE's decoder
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, enc_in),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, C) -> (B, L, D)
        h = self.encoder["temporal"](x.permute(0, 2, 1)).permute(0, 2, 1)
        return self.encoder["mlp"](h)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:  # (B, L, D) -> (B, L, C)
        return self.decoder(latent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))
