"""[OUR CODE] Variational Recurrent Neural Network (VRNN) for LatentTSF.

Same interface as the VAE add-ons (addon_vae_exp1/vae.py, addon_vae_exp2/vae.py) and the authors'
MLP ``AutoEncoder`` (my_AE.py):
  * constructor ``VRNN(enc_in, d_model, d_ff)``: C input channels, latent size D, MLP width d_ff;
  * same tensor shapes as the VAEs: (..., C) -> latents (..., D), e.g. (batch, seq_len, C) ->
    (batch, seq_len, D). The VAEs treat every position independently; the VRNN reads the
    second-to-last dimension as time and runs its recurrence along it (a 1-D input (C,) is a
    sequence of length 1, a 2-D input (seq_len, C) is one sequence);
  * ``encode(x)`` / ``decode(z)``, the two methods the authors' my_train.py calls in Stage 2;
  * ``.encoder`` / ``.decoder`` submodules, for my_train.py's freeze logic;
  * ``forward(x)`` returns the reconstruction and stores the Stage-1 loss terms in
    ``self.last_kl`` and ``self.last_nll``.

Unlike the VAEs, the latent of time step t depends on the past through the LSTM state h_{t-1}:
  prior      p(z_t | h_{t-1})              = N(prior_network(h_{t-1}))
  posterior  q(z_t | x_t, h_{t-1})         = N(encoder([phi_x(x_t), h_{t-1}]))
  decoder    p(x_t | z_t, h_{t-1})         = N(decoder([phi_z(z_t), h_{t-1}]))
  recurrence h_t = LSTM([phi_x(x_t), phi_z(z_t)], h_{t-1})
Loss per sequence: sum over t of KL(q || p) + Gaussian NLL, divided by seq_len.
Every sequence starts from h_0 = c_0 = 0.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.i2h = nn.Linear(input_size, 4 * hidden_size, bias=False)
        self.h2h = nn.Linear(hidden_size, 4 * hidden_size)

    def forward(self, x, h_prev, c_prev):
        gates = self.i2h(x) + self.h2h(h_prev)
        forget_gate, input_gate, output_gate, cell_gate = gates.chunk(4, dim=-1)
        forget_gate = torch.sigmoid(forget_gate)
        input_gate = torch.sigmoid(input_gate)
        output_gate = torch.sigmoid(output_gate)
        cell_gate = torch.tanh(cell_gate)
        c_current = forget_gate * c_prev + input_gate * cell_gate
        h_current = output_gate * torch.tanh(c_current)
        return h_current, c_current


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.hidden_layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(num_layers - 1)])

    def forward(self, x):
        output = torch.relu(self.input_layer(x))
        for hidden_layer in self.hidden_layers:
            output = torch.relu(hidden_layer(output))
        return output


class GaussNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers):
        super().__init__()
        self.backbone = MLP(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers)
        self.mean_output = nn.Linear(hidden_size, output_size)
        self.logvar_output = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        features = self.backbone(x)
        mean = self.mean_output(features)
        logvar = self.logvar_output(features)
        return mean, logvar


def get_reparameterized(gauss_net, network_input):
    mean, logvar = gauss_net(network_input)
    epsilon = torch.randn_like(logvar)
    return mean, logvar, epsilon * torch.exp(0.5 * logvar) + mean


def gaussian_kl(posterior_mean, posterior_logvar, prior_mean, prior_logvar):
    """KL(q || p) between diagonal Gaussians, summed over the last dimension."""
    return 0.5 * (prior_logvar - posterior_logvar + (posterior_logvar.exp() + (posterior_mean - prior_mean) ** 2) / prior_logvar.exp() - 1).sum(-1)


def gaussian_nll(x, mean, logvar):
    """-log N(x; mean, exp(logvar)), summed over the last dimension."""
    return 0.5 * (logvar + (x - mean) ** 2 / logvar.exp() + math.log(2 * math.pi)).sum(-1)


class VRNN(nn.Module):
    def __init__(self, enc_in: int, d_model: int, d_ff: int,
                 rnn_hidden_size: int, num_mlp_layers: int = 4):
        """enc_in = C, d_model = latent size D, d_ff = MLP width (feature extractors, prior,
        encoder, decoder). rnn_hidden_size defaults to d_ff."""
        super().__init__()
        rnn_hidden_size = rnn_hidden_size or d_ff
        self.enc_in, self.d_model, self.d_ff = enc_in, d_model, d_ff
        self.rnn_hidden_size, self.num_mlp_layers = rnn_hidden_size, num_mlp_layers
        self.lstm_cell = LSTMCell(input_size=d_ff + d_ff, hidden_size=rnn_hidden_size)
        self.prior_network = GaussNet(input_size=rnn_hidden_size, hidden_size=d_ff, output_size=d_model, num_layers=num_mlp_layers)
        self.input_feature_extractor = MLP(input_size=enc_in, hidden_size=d_ff, num_layers=num_mlp_layers)
        self.latent_feature_extractor = MLP(input_size=d_model, hidden_size=d_ff, num_layers=num_mlp_layers)
        self.encoder = GaussNet(input_size=d_ff + rnn_hidden_size, hidden_size=d_ff, output_size=d_model, num_layers=num_mlp_layers)
        self.decoder = GaussNet(input_size=d_ff + rnn_hidden_size, hidden_size=d_ff, output_size=enc_in, num_layers=num_mlp_layers)
        self.last_kl = torch.zeros(())
        self.last_nll = torch.zeros(())

    def _initial_state(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zeros = x.new_zeros(x.shape[0], self.rnn_hidden_size)
        return zeros, zeros.clone()

    @staticmethod
    def _to_sequences(x: torch.Tensor) -> tuple[torch.Tensor, torch.Size]:
        """(..., seq_len, C) -> (batch, seq_len, C), with all leading dimensions folded into the batch;
        (C,) -> (1, 1, C). Returns the leading shape to restore the output with."""
        if x.dim() == 1:
            return x.reshape(1, 1, -1), torch.Size()
        return x.reshape(-1, *x.shape[-2:]), x.shape[:-1]

    def _run(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the VRNN over x (batch, seq_len, C). Returns the posterior samples z (batch, seq_len, D),
        the reconstruction means (batch, seq_len, C), the per-sequence sums over time of KL and
        NLL (batch,), and the posterior means (batch, seq_len, D; recorded for diagnostics only)."""
        rnn_hidden_state, rnn_cell_state = self._initial_state(x)
        latents, reconstructions, posterior_means = [], [], []
        kl_sum = nll_sum = x.new_zeros(x.shape[0])
        for time_index in range(x.shape[1]):
            current_datapoint = x[:, time_index, :]
            input_features = self.input_feature_extractor(current_datapoint)
            prior_latent_mean, prior_latent_logvar, prior_latent_variable = get_reparameterized(self.prior_network, rnn_hidden_state)
            posterior_latent_mean, posterior_latent_logvar, posterior_latent_variable = get_reparameterized(self.encoder, torch.cat((input_features, rnn_hidden_state), dim=-1))
            latent_features = self.latent_feature_extractor(posterior_latent_variable)
            reconstructed_mean, reconstructed_logvar, reconstructed_datapoint = get_reparameterized(self.decoder, torch.cat((latent_features, rnn_hidden_state), dim=-1))
            rnn_hidden_state, rnn_cell_state = self.lstm_cell(torch.cat((input_features, latent_features), dim=-1), rnn_hidden_state, rnn_cell_state)
            kl_sum = kl_sum + gaussian_kl(posterior_latent_mean, posterior_latent_logvar, prior_latent_mean, prior_latent_logvar)
            nll_sum = nll_sum + gaussian_nll(current_datapoint, reconstructed_mean, reconstructed_logvar)
            latents.append(posterior_latent_variable)
            reconstructions.append(reconstructed_mean)
            posterior_means.append(posterior_latent_mean)
        return (torch.stack(latents, dim=1), torch.stack(reconstructions, dim=1), kl_sum, nll_sum,
                torch.stack(posterior_means, dim=1))

    # ---- interface used by the authors' my_train.py (Stage 2) --------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(..., seq_len, C) -> (..., seq_len, D): the posterior samples z_t that drive the
        recurrence."""
        x, lead = self._to_sequences(x)
        latents = self._run(x)[0]
        return latents.reshape(*lead, self.d_model)

    def posterior_means(self, x: torch.Tensor) -> torch.Tensor:
        """(..., seq_len, C) -> (..., seq_len, D): the posterior means along the sampled path
        (diagnostics, e.g. active units; not used by Stage 2)."""
        x, lead = self._to_sequences(x)
        return self._run(x)[4].reshape(*lead, self.d_model)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """(..., seq_len, D) -> (..., seq_len, C). The VRNN generative process with z_t given:
        no observations are available, so the decoder mean x_hat_t takes the place of x_t in the
        recurrence."""
        latent, lead = self._to_sequences(latent)
        rnn_hidden_state, rnn_cell_state = self._initial_state(latent)
        reconstructions = []
        for time_index in range(latent.shape[1]):
            latent_features = self.latent_feature_extractor(latent[:, time_index, :])
            reconstructed_mean, _ = self.decoder(torch.cat((latent_features, rnn_hidden_state), dim=-1))
            input_features = self.input_feature_extractor(reconstructed_mean)
            rnn_hidden_state, rnn_cell_state = self.lstm_cell(torch.cat((input_features, latent_features), dim=-1), rnn_hidden_state, rnn_cell_state)
            reconstructions.append(reconstructed_mean)
        return torch.stack(reconstructions, dim=1).reshape(*lead, self.enc_in)

    # ---- Stage 1 ------------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., seq_len, C) -> reconstruction means (..., seq_len, C). Stores the loss terms, each
        the sum over time divided by seq_len and averaged over the batch:
        loss = model.last_kl + model.last_nll."""
        x, lead = self._to_sequences(x)
        _, reconstructions, kl_sum, nll_sum, _ = self._run(x)
        self.last_kl = (kl_sum / x.shape[1]).mean()
        self.last_nll = (nll_sum / x.shape[1]).mean()
        return reconstructions.reshape(*lead, self.enc_in)
