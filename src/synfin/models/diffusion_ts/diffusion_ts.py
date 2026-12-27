"""Diffusion-TS: interpretable diffusion for financial time series.

A SOTA-tier upgrade over the vanilla DDPM in
:mod:`synfin.models.diffusion`. Two key differences:

1. **x0-prediction with seasonal-trend decomposition.** Instead of predicting
   the noise epsilon with a conv U-Net, a Transformer backbone predicts the
   *clean* signal ``x0`` directly as ``trend + seasonality + residual`` (see
   :mod:`synfin.models.diffusion_ts.decomposition`). Predicting x0 is what makes
   the Fourier loss below well-defined.

2. **Timestep-weighted time and Fourier loss.** The squared error over time plus
   the squared error of the FFT along the time axis, weighted by diffusion
   timestep (paper Eqs. 9-10, scaled as in the authors' code). By Parseval's
   theorem the squared Fourier term is proportional to the time term, so only
   the timestep weighting changes training. The authors' code uses
   absolute errors instead (``loss_type="l1"``). That learns the median of x0
   while the sampler needs its mean, and on returns the samples came out with
   about a third too little spread.

Reference: Yuan & Qiao, "Diffusion-TS: Interpretable Diffusion for General Time
Series Generation", ICLR 2024 (https://arxiv.org/abs/2403.01742).

The public API (``q_sample``, ``training_loss``, ``forward``) mirrors
:class:`~synfin.models.diffusion.diffusion.DiffusionModel` so the model drops
into the existing :class:`~synfin.training.trainer.Trainer` and CLI scripts.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from synfin.models.diffusion.noise_schedule import (
    compute_schedule_constants,
    cosine_beta_schedule,
    linear_beta_schedule,
)
from synfin.models.diffusion_ts.transformer_backbone import TransformerDenoiser

logger = logging.getLogger(__name__)


class DiffusionTS(nn.Module):
    """Interpretable, transformer-based diffusion model for OHLCV sequences.

    Args:
        in_channels: Number of time-series features.
        seq_length: Sequence length (window size).
        num_timesteps: Total diffusion steps T.
        noise_schedule: "linear" or "cosine".
        beta_start: Beta start for the linear schedule.
        beta_end: Beta end for the linear schedule.
        d_model: Transformer hidden dimension.
        n_heads: Number of attention heads.
        n_layers: Number of encoder/decoder layers.
        dim_feedforward: Feed-forward width inside each block.
        dropout: Dropout rate.
        time_embed_dim: Sinusoidal timestep-embedding dimension.
        trend_degree: Polynomial degree for the trend head.
        num_harmonics: Number of Fourier harmonics for the seasonality head.
        fourier_loss_weight: Weight on the frequency-domain loss term. None uses the
            authors' ``sqrt(seq_length) / 5``; 0 turns the term off.
        loss_type: "l2" (the paper's equations) or "l1" (the authors' code).
        timestep_weighting: Weight each sample's loss by its timestep (paper Eq. 9, as
            scaled in the authors' code).
    """

    def __init__(
        self,
        in_channels: int = 8,
        seq_length: int = 30,
        num_timesteps: int = 1000,
        noise_schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        time_embed_dim: int = 128,
        trend_degree: int = 3,
        num_harmonics: int = 6,
        fourier_loss_weight: Optional[float] = None,
        loss_type: str = "l2",
        timestep_weighting: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.seq_length = seq_length
        self.num_timesteps = num_timesteps
        if fourier_loss_weight is None:
            fourier_loss_weight = math.sqrt(seq_length) / 5
        self.fourier_loss_weight = fourier_loss_weight
        if loss_type not in ("l1", "l2"):
            raise ValueError(f"Unknown loss_type {loss_type!r}; use 'l1' or 'l2'.")
        self.loss_type = loss_type

        if noise_schedule == "linear":
            betas = linear_beta_schedule(num_timesteps, beta_start, beta_end)
        elif noise_schedule == "cosine":
            betas = cosine_beta_schedule(num_timesteps)
        else:
            raise ValueError(f"Unknown noise schedule: {noise_schedule!r}")

        for k, v in compute_schedule_constants(betas).items():
            self.register_buffer(k, v)
        weight = torch.ones(num_timesteps)
        if timestep_weighting:
            weight = self.alphas.sqrt() * self.sqrt_one_minus_alphas_cumprod / self.betas / 100
        # Not persistent, so checkpoints saved before this buffer existed still load.
        self.register_buffer("loss_weight", weight, persistent=False)

        self.denoiser = TransformerDenoiser(
            in_channels=in_channels,
            seq_length=seq_length,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            time_embed_dim=time_embed_dim,
            trend_degree=trend_degree,
            num_harmonics=num_harmonics,
        )

    # ------------------------------------------------------------------
    # Forward (noising) process
    # ------------------------------------------------------------------

    def q_sample(self, x0: Tensor, t: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        """Forward diffusion: sample x_t ~ q(x_t | x_0).

        Args:
            x0: Clean input, shape (batch, seq_len, features).
            t: Timestep indices, shape (batch,).
            noise: Optional pre-sampled noise tensor.

        Returns:
            Noisy tensor x_t, shape (batch, seq_len, features).
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t][:, None, None]  # type: ignore[index]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]  # type: ignore[index]
        return sqrt_alpha_bar * x0 + sqrt_one_minus * noise

    def predict_x0(self, xt: Tensor, t: Tensor) -> Tensor:
        """Predict the clean signal x0 from a noisy input at timestep t."""
        return self.denoiser(xt, t)

    # ------------------------------------------------------------------
    # Training loss
    # ------------------------------------------------------------------

    def _error(self, pred: Tensor, target: Tensor) -> Tensor:
        """Elementwise absolute (L1) or squared (L2) error."""
        diff = pred - target
        return diff.abs() if self.loss_type == "l1" else diff**2

    def _reconstruction_loss(self, x0_pred: Tensor, x0: Tensor) -> Tensor:
        """Time-domain plus weighted Fourier-domain error per sample, shape (batch,).

        The FFT runs along the time axis and is divided by the sequence length. Its real
        and imaginary parts are compared, so both amplitude and phase count.
        """
        loss = self._error(x0_pred, x0)
        if self.fourier_loss_weight:
            fp = torch.fft.fft(x0_pred, dim=1, norm="forward")
            ft = torch.fft.fft(x0, dim=1, norm="forward")
            freq = self._error(fp.real, ft.real) + self._error(fp.imag, ft.imag)
            loss = loss + self.fourier_loss_weight * freq
        return loss.mean(dim=(1, 2))

    def training_loss(self, x0: Tensor) -> Tensor:
        """Timestep-weighted time- and Fourier-domain reconstruction loss.

        Args:
            x0: Clean sequences, shape (batch, seq_len, features).

        Returns:
            Scalar loss.
        """
        t = torch.randint(0, self.num_timesteps, (x0.shape[0],), device=x0.device)
        x0_pred = self.predict_x0(self.q_sample(x0, t), t)
        return (self.loss_weight[t] * self._reconstruction_loss(x0_pred, x0)).mean()

    def forward(self, x0: Tensor) -> Tensor:
        """Compute training loss (alias for ``training_loss``)."""
        return self.training_loss(x0)
