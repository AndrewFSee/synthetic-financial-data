"""Full VAE model with reparameterization trick and ELBO loss."""

from __future__ import annotations

import logging
import math
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from synfin.models.vae_copula.copula import get_copula
from synfin.models.vae_copula.decoder import Decoder
from synfin.models.vae_copula.encoder import Encoder

logger = logging.getLogger(__name__)


def _split_batch(batch, device: torch.device) -> Tuple[Tensor, Optional[Tensor]]:
    """``x``, ``(x,)`` or ``(x, group)`` from a DataLoader -> (x, group or None) on ``device``."""
    if isinstance(batch, (list, tuple)):
        return batch[0].to(device), batch[1].to(device) if len(batch) > 1 else None
    return batch.to(device), None


def _valid_correlation(corr: Tensor) -> Tensor:
    """Nearby valid correlation matrices: clip the eigenvalues, then restore the unit diagonal."""
    values, vectors = torch.linalg.eigh((corr + corr.mT) / 2)
    corr = (vectors * values.clamp(min=1e-3)[..., None, :]) @ vectors.mT
    scale = torch.sqrt(torch.diagonal(corr, dim1=-2, dim2=-1))
    return corr / scale[..., None] / scale[..., None, :]


class VAECopula(nn.Module):
    """Variational Autoencoder with optional Copula for financial time series.

    Supports:
      - Standard VAE training (ELBO = reconstruction + KL divergence)
      - Copula-based latent sampling at generation time: after training,
        :meth:`fit_copula` fits a Gaussian or Student-t copula to the encoder's
        posterior means of the training data, and :meth:`generate` samples
        latents from it instead of the N(0, I) prior. This matches the
        aggregate posterior the decoder was actually trained on. The fitted
        copula is stored in registered buffers, so it is saved and restored
        with the ``state_dict``.

    Args:
        input_dim: Number of features per timestep.
        hidden_dim: RNN hidden dimension for encoder/decoder.
        latent_dim: Dimensionality of the latent space.
        seq_length: Sequence length.
        num_layers: Number of RNN layers.
        rnn_type: "lstm" or "gru".
        dropout: Dropout rate.
        kl_weight: Beta parameter (1.0 = standard VAE, >1 = β-VAE).
        recon_loss: Observation model / reconstruction loss:

            * ``"gaussian"`` (default): the decoder predicts a mean and a
              log-variance per step; the loss is the Gaussian negative
              log-likelihood plus KL (a proper ELBO), and :meth:`generate`
              samples ``mean + sigma * eps``. Needed for return-like data,
              where most variance is step-to-step noise that a mean-only
              decoder cannot produce (its samples are smooth, strongly
              autocorrelated and far too calm).
            * ``"mse"`` / ``"mae"``: legacy mean-only decoder; generation
              returns the decoder mean.
        copula_type: "gaussian" or "student_t".
        copula_df: Degrees of freedom of the Student-t copula.
        ar_noise: With the Gaussian observation model, make the noise AR(1)
            with a learned per-feature persistence, so persistent features
            (e.g. relative volume) keep their step-to-step autocorrelation.
        noise: Innovation distribution of the Gaussian observation model's
            noise, "gaussian" or "student_t" (learned df per feature; gives
            fat tails within a window).
        correlated_noise: Learn a correlation matrix for each step's noise
            across features (same-day co-movement such as return vs overnight
            gap). Gaussian observation model only.
        regime_driver: Index of the return feature. If set, the decoder is
            conditioned on each window's volatility regime, r = log of the
            realized volatility of that feature over the window, alongside z.
            Generation reuses r from the training windows (with the posterior
            sampler, from the same window as z), so calm and crash-level
            windows appear at their real frequency. Without it the latent
            under-encodes the regime and the decoder shrinks it toward the
            middle, which thins tails (JPM: 99th-percentile window volatility
            3.7x the median vs 5.5x real). The likelihood is then conditional
            on r. Gaussian observation model only.
        power_features: ``[index, lower_bound, offset, lambda]`` per bounded,
            right-skewed feature (scaled units). The network models its Box-Cox
            transform ``((x - lower_bound + offset)^lambda - 1) / lambda``
            (log for lambda = 0). The candle wicks (HighRange, LowRange) are
            >= 0 and heavily skewed: as symmetric noise around a mean near 0,
            11-13% of generated wicks fell below 0 and were clipped to exactly
            0 (real: ~2%). A plain log over-corrects (log-wicks are left-skewed,
            so symmetric noise there gave wicks up to 7,000x the median); the
            maximum-likelihood lambda (~0.1-0.2) makes them nearly symmetric.
            The likelihood includes the Jacobian, so it stays a density of the
            scaled data. Gaussian observation model only.
        magnitude_driver: Index of the return feature; couples every other
            feature's noise to the size of the return shock (e.g. volume rises
            on big moves). Gaussian observation model only.
        garch_noise: Add GARCH(1,1) volatility feedback to the observation noise,
            so large moves cluster (Gaussian observation model only).
        num_groups: Number of groups (tickers) to condition on; 0 turns it off. A
            one-hot of each window's group is fed to the encoder at every step, and
            to the decoder's RNN and output heads. The noise parameters (AR, tails,
            GARCH, cross-feature mixing) are still shared by all groups.
    """

    # Training windows whose latents generate_at_volatility() reuses for one target.
    NEAR_FRACTION, MIN_NEAR = 0.05, 20
    # Joint generation: quantiles of the market's daily volatility that separate the day
    # states, and the days of data at which a pair's correlation counts as much as the average.
    # Without the split at 0.98, ordinary turbulence is as strongly linked as a crash.
    DAY_STATES = (0.2, 0.4, 0.6, 0.8, 0.95, 0.98)
    SHRINK_DAYS = 20
    MAX_STRETCH = 0.5  # bound of the volatility correction, about 0.1 in practice

    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 128,
        latent_dim: int = 32,
        seq_length: int = 30,
        num_layers: int = 2,
        rnn_type: str = "lstm",
        dropout: float = 0.1,
        kl_weight: float = 1.0,
        recon_loss: str = "gaussian",
        copula_type: str = "gaussian",
        copula_df: float = 4.0,
        ar_noise: bool = True,
        noise: str = "gaussian",
        garch_noise: bool = False,
        magnitude_driver: Optional[int] = None,
        correlated_noise: bool = False,
        regime_driver: Optional[int] = None,
        power_features: Optional[Sequence[Sequence[float]]] = None,
        regime_to_heads: bool = False,
        num_groups: int = 0,
    ) -> None:
        super().__init__()
        if recon_loss not in ("gaussian", "mse", "mae"):
            raise ValueError(f"Unknown recon_loss {recon_loss!r}; use 'gaussian', 'mse' or 'mae'.")
        if regime_driver is not None and not 0 <= regime_driver < input_dim:
            raise ValueError(f"regime_driver {regime_driver} out of range.")
        self.regime_driver = regime_driver if recon_loss == "gaussian" else None
        # The copula models z and, with regime conditioning, r jointly.
        sample_dim = latent_dim + (self.regime_driver is not None)
        get_copula(copula_type, sample_dim, df=copula_df)  # validates copula_type
        self.latent_dim = latent_dim
        self.num_groups = num_groups
        self.kl_weight = kl_weight
        self.recon_loss = recon_loss
        self.copula_type = copula_type
        self.copula_df = copula_df
        self.register_buffer("copula_fitted", torch.tensor(False))
        self.register_buffer("copula_corr", torch.eye(sample_dim))
        self.register_buffer("copula_mean", torch.zeros(sample_dim))
        self.register_buffer("copula_std", torch.ones(sample_dim))
        # Encoder posteriors of the training windows, for "posterior" latent sampling.
        # Sized by fit_latent_sampler(); resized on checkpoint load.
        self.register_buffer("posterior_mu", torch.empty(0, latent_dim))
        self.register_buffer("posterior_log_var", torch.empty(0, latent_dim))
        self.register_buffer("posterior_regime", torch.empty(0))
        # Which group (ticker) each stored window came from; empty if trained on one.
        self.register_buffer("posterior_group", torch.empty(0, dtype=torch.long))
        # Joint generation, see fit_joint_sampler(): the stored window of each group on each
        # date (-1: none), the state of each day, and the shock correlations per state.
        self.register_buffer("joint_index", torch.empty(0, 0, dtype=torch.long))
        self.register_buffer("joint_state", torch.empty(0, 0, dtype=torch.long))
        self.register_buffer("joint_corr", torch.empty(0, 0, 0))
        # Correction of the volatility on turbulent days, per feature; see _fit_stretch().
        self.register_buffer("joint_stretch", torch.empty(0))
        pf = [list(map(float, f)) for f in (power_features or [])]
        pf = pf if recon_loss == "gaussian" else []
        self.register_buffer(
            "power_feature_index", torch.tensor([int(f[0]) for f in pf], dtype=torch.long)
        )
        self.register_buffer("power_feature_bound", torch.tensor([f[1] for f in pf]))
        self.register_buffer("power_feature_offset", torch.tensor([f[2] for f in pf]))
        self.register_buffer("power_feature_lambda", torch.tensor([f[3] for f in pf]))

        self.encoder = Encoder(
            input_dim=input_dim + num_groups,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
        )
        self.decoder = Decoder(
            latent_dim=sample_dim + num_groups,
            hidden_dim=hidden_dim,
            output_dim=input_dim,
            seq_length=seq_length,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            heteroscedastic=recon_loss == "gaussian",
            ar_noise=ar_noise and recon_loss == "gaussian",
            noise=noise if recon_loss == "gaussian" else "gaussian",
            garch_noise=garch_noise and recon_loss == "gaussian",
            magnitude_driver=magnitude_driver if recon_loss == "gaussian" else None,
            correlated_noise=correlated_noise and recon_loss == "gaussian",
            head_inputs=num_groups + (self.regime_driver is not None and regime_to_heads),
        )

    def reparameterize(self, mu: Tensor, log_var: Tensor) -> Tensor:
        """Reparameterization trick: z = μ + ε·σ, ε ~ N(0, I).

        Args:
            mu: Mean of the latent distribution, shape (batch, latent_dim).
            log_var: Log variance, shape (batch, latent_dim).

        Returns:
            Sampled latent vector z, shape (batch, latent_dim).
        """
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def _shifted(self, x: Tensor) -> Tensor:
        """x - bound + offset for the power features (kept strictly positive)."""
        shifted = x[..., self.power_feature_index] - self.power_feature_bound
        return torch.clamp(
            shifted + self.power_feature_offset, min=1e-3 * self.power_feature_offset
        )

    def to_model_space(self, x: Tensor) -> Tensor:
        """Scaled data -> the space the network models (Box-Cox for ``power_features``)."""
        if len(self.power_feature_index) == 0:
            return x
        lam, s = self.power_feature_lambda, self._shifted(x)
        y = x.clone()
        small = lam.abs() < 1e-6
        safe = torch.where(small, torch.ones_like(lam), lam)
        y[..., self.power_feature_index] = torch.where(
            small, torch.log(s), (s.pow(safe) - 1.0) / safe
        )
        return y

    def from_model_space(self, y: Tensor) -> Tensor:
        """Inverse of :meth:`to_model_space`."""
        if len(self.power_feature_index) == 0:
            return y
        lam, yp = self.power_feature_lambda, y[..., self.power_feature_index]
        small = lam.abs() < 1e-6
        safe = torch.where(small, torch.ones_like(lam), lam)
        s = torch.where(
            small, torch.exp(yp), torch.clamp(safe * yp + 1.0, min=1e-12).pow(1.0 / safe)
        )
        x = y.clone()
        x[..., self.power_feature_index] = s - self.power_feature_offset + self.power_feature_bound
        return x

    def _log_jacobian(self, x: Tensor) -> Tensor:
        """Per-element mean of log|dy/dx| for y = to_model_space(x) (0 if no transform)."""
        if len(self.power_feature_index) == 0:
            return x.new_zeros(())
        # dy/dx = (x - bound + offset)^(lambda - 1)
        log_dydx = (self.power_feature_lambda - 1.0) * torch.log(self._shifted(x))
        return log_dydx.sum(dim=(1, 2)).mean() / (x.shape[1] * x.shape[2])

    def window_regime(self, x: Tensor) -> Tensor:
        """Volatility regime per window: log realized volatility of the driver, shape (batch,)."""
        return torch.log(x[..., self.regime_driver].std(dim=1, unbiased=False) + 1e-6)

    def _one_hot(self, group: Optional[Tensor]) -> Tensor:
        if group is None:
            raise ValueError(f"This model was built for {self.num_groups} groups; pass `group`.")
        return F.one_hot(group, self.num_groups)

    def encode(self, y: Tensor, group: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """Posterior (mu, log_var) of model-space windows ``y``, given their groups if used."""
        if self.num_groups:
            hot = self._one_hot(group).to(y)
            y = torch.cat([y, hot[:, None].expand(-1, y.shape[1], -1)], dim=2)
        return self.encoder(y)

    def _condition(
        self, z: Tensor, regime: Optional[Tensor], group: Optional[Tensor] = None
    ) -> Tensor:
        """Decoder input: z, plus the regime and the one-hot group when those are used."""
        parts = [z]
        if self.regime_driver is not None:
            parts.append(regime[:, None].to(z))
        if self.num_groups:  # last, next to the regime: Decoder.head_inputs takes the tail
            parts.append(self._one_hot(group).to(z))
        return torch.cat(parts, dim=1) if len(parts) > 1 else z

    def forward(self, x: Tensor, group: Optional[Tensor] = None) -> Tuple[Tensor, Tensor, Tensor]:
        """Forward pass through the VAE.

        Args:
            x: Input sequences, shape (batch, seq_len, input_dim).
            group: Group index per window, shape (batch,); needed if ``num_groups`` > 0.

        Returns:
            Tuple of (x_recon, mu, log_var).
        """
        y = self.to_model_space(x)
        mu, log_var = self.encode(y, group)
        z = self.reparameterize(mu, log_var)
        regime = self.window_regime(y) if self.regime_driver is not None else None
        x_recon = self.decoder(self._condition(z, regime, group))
        return x_recon, mu, log_var

    def elbo_loss(
        self,
        x: Tensor,
        x_recon: Tensor,
        mu: Tensor,
        log_var: Tensor,
        kl_weight: Optional[float] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Legacy loss for ``recon_loss`` "mse"/"mae": reconstruction + β·mean KL.

        For the Gaussian observation model use :meth:`negative_elbo`, which
        needs the decoder's log-variance.

        Args:
            x: Original sequences.
            x_recon: Reconstructed sequences.
            mu: Latent mean.
            log_var: Latent log variance.
            kl_weight: Optional override for beta (KL weight).

        Returns:
            Tuple of (total_loss, recon_loss, kl_loss).
        """
        if self.recon_loss == "gaussian":
            raise ValueError("Use negative_elbo() for the Gaussian observation model.")
        beta = kl_weight if kl_weight is not None else self.kl_weight
        if self.recon_loss == "mae":
            recon_loss = F.l1_loss(x_recon, x)
        else:
            recon_loss = F.mse_loss(x_recon, x)
        kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
        return recon_loss + beta * kl_loss, recon_loss, kl_loss

    def negative_elbo(
        self, x: Tensor, kl_weight: Optional[float] = None, group: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Training objective for any ``recon_loss``: (loss, recon, kl).

        For "gaussian" this is the negative ELBO per data element:
        Gaussian NLL averaged over all elements, plus β times the latent KL
        (summed over latent dims, averaged over the batch) divided by the
        number of elements per sample, so the reconstruction/KL balance is
        that of a true ELBO.

        Args:
            x: Sequences, shape (batch, seq_len, input_dim).
            kl_weight: Optional override for beta.
            group: Group index per window; needed if ``num_groups`` > 0.

        Returns:
            Tuple of (total_loss, recon_loss, kl_loss).
        """
        if self.recon_loss != "gaussian":
            x_recon, mu, log_var = self(x, group)
            return self.elbo_loss(x, x_recon, mu, log_var, kl_weight)
        beta = kl_weight if kl_weight is not None else self.kl_weight
        y = self.to_model_space(x)
        mu, log_var = self.encode(y, group)
        z = self.reparameterize(mu, log_var)
        regime = self.window_regime(y) if self.regime_driver is not None else None
        # NLL of x = NLL of y - log|dy/dx|.
        recon = self.decoder.nll(y, self._condition(z, regime, group)) - self._log_jacobian(x)
        elements = x.shape[1] * x.shape[2]
        kl = (-0.5 * (1 + log_var - mu.pow(2) - log_var.exp()).sum(dim=1)).mean() / elements
        return recon + beta * kl, recon, kl

    def training_step(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        epochs: int = 300,
        kl_weight: float = 1.0,
        kl_annealing: bool = True,
        kl_annealing_epochs: int = 50,
        device: torch.device = torch.device("cpu"),
    ) -> dict[str, list[float]]:
        """Train the VAE.

        Args:
            dataloader: DataLoader with real sequences.
            optimizer: Optimizer.
            epochs: Training epochs.
            kl_weight: Final KL weight (beta).
            kl_annealing: Whether to anneal KL weight from 0 to kl_weight.
            kl_annealing_epochs: Epochs to ramp up KL weight.
            device: Compute device.

        Returns:
            Training history dict.
        """
        histories: dict[str, list[float]] = {"loss": [], "recon_loss": [], "kl_loss": []}

        for epoch in range(epochs):
            # KL annealing
            if kl_annealing and epoch < kl_annealing_epochs:
                beta = kl_weight * (epoch / kl_annealing_epochs)
            else:
                beta = kl_weight

            epoch_loss = epoch_recon = epoch_kl = 0.0
            self.train()
            for batch in dataloader:
                x, group = _split_batch(batch, device)
                optimizer.zero_grad()
                loss, recon_loss, kl_loss = self.negative_elbo(x, beta, group)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                epoch_recon += recon_loss.item()
                epoch_kl += kl_loss.item()

            n = len(dataloader)
            histories["loss"].append(epoch_loss / n)
            histories["recon_loss"].append(epoch_recon / n)
            histories["kl_loss"].append(epoch_kl / n)

            if (epoch + 1) % 10 == 0:
                logger.info(
                    "[VAE] Epoch %d/%d  loss=%.4f  recon=%.4f  kl=%.4f",
                    epoch + 1,
                    epochs,
                    epoch_loss / n,
                    epoch_recon / n,
                    epoch_kl / n,
                )

        return histories

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # The stored posteriors are sized by the training set, so adopt the
        # checkpoint's shape before the default (shape-checking) load.
        names = ("posterior_mu", "posterior_log_var", "posterior_regime", "posterior_group")
        names += ("joint_index", "joint_state", "joint_corr", "joint_stretch")
        for name in names:
            key = prefix + name
            if key in state_dict:
                setattr(self, name, torch.empty_like(state_dict[key]))
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        # Checkpoints from before posterior or joint sampling (or log features) existed lack
        # these buffers: keep them empty ("auto" then uses the copula; no transform).
        power = ("index", "bound", "offset", "lambda")
        optional = names + tuple(f"power_feature_{p}" for p in power)
        for name in optional:
            if prefix + name in missing_keys:
                missing_keys.remove(prefix + name)

    def calibrate_cross_feature_noise(
        self,
        dataloader: DataLoader,
        steps: int = 300,
        lr: float = 1e-2,
        device: torch.device = torch.device("cpu"),
        chunk_size: int = 8192,
    ) -> Optional[float]:
        """Fit the cross-feature noise parameters to convergence, network frozen.

        The noise mixing (``correlated_noise``) and magnitude couplings are a
        handful of scalars that start neutral (identity, 0) and are still far
        from their optimum when early stopping ends joint training: on AAPL the
        volume coupling stops at ~0.35-0.45, while the model's own residuals
        give ~0.56, so the same-day volume-volatility link comes out too weak
        (0.35 vs 0.46 real). This runs full-batch Adam on the training NLL over
        just those parameters, with fresh posterior samples each step as in
        training and generation. Per-feature noise parameters (AR, tails,
        GARCH) are left alone: refit with the network frozen, GARCH collapses.

        Args:
            dataloader: DataLoader with (training) sequences.
            steps: Optimizer steps.
            lr: Adam learning rate.
            device: Compute device.
            chunk_size: Windows per forward pass. Each step still uses the gradient
                over all windows; this only limits memory (45,000 windows at once
                need over 16 GB).

        Returns:
            Final training NLL, or None if the model has no such parameters.
        """
        names = ("mix_lower", "mix_log_diag", "coupling_raw")
        params = [p for n, p in self.decoder.named_parameters() if n in names]
        if not params or steps <= 0:
            return None
        self.eval()
        batches = [_split_batch(b, device) for b in dataloader]
        x = self.to_model_space(torch.cat([b[0] for b in batches]))
        group = torch.cat([b[1] for b in batches]) if batches[0][1] is not None else None
        chunks = [slice(i, i + chunk_size) for i in range(0, len(x), chunk_size)]
        with torch.no_grad():
            encoded = [self.encode(x[c], None if group is None else group[c]) for c in chunks]
            mu, log_var = (torch.cat(parts) for parts in zip(*encoded))
            regime = self.window_regime(x) if self.regime_driver is not None else None
        trainable = {p: p.requires_grad for p in self.parameters()}
        for p in self.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        optimizer = torch.optim.Adam(params, lr=lr)
        try:
            for _ in range(steps):
                z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
                z = self._condition(z, regime, group)
                optimizer.zero_grad()
                total = 0.0
                for c in chunks:
                    loss = self.decoder.nll(x[c], z[c]) * (len(x[c]) / len(x))
                    loss.backward()
                    total += loss.detach()
                optimizer.step()
        finally:
            for p, flag in trainable.items():
                p.requires_grad_(flag)
        logger.info("Calibrated cross-feature noise (%d steps): NLL %.4f", steps, float(total))
        return float(total)

    @torch.no_grad()
    def fit_latent_sampler(
        self,
        dataloader: DataLoader,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        """Prepare latent sampling from the aggregate posterior of the training data.

        Stores every training window's encoder posterior (for the default
        ``"posterior"`` sampler) and fits the copula (for the ``"copula"``
        sampler). The copula uses one draw ``z = mu + sigma * eps`` per window
        rather than the posterior means alone, which would make sampled
        latents too concentrated.

        Note: the stored posteriors are a lossy encoding of the training
        windows and are saved with the checkpoint.

        Args:
            dataloader: DataLoader with (training) sequences. If it yields
                ``(x, group)``, each window's group (ticker) is stored too, so
                :meth:`generate` can sample one group.
            device: Compute device.
        """
        self.eval()
        mus, log_vars, regimes, groups = [], [], [], []
        for batch in dataloader:
            batch, group = _split_batch(batch, device)
            batch = self.to_model_space(batch)
            mu, log_var = self.encode(batch, group)
            if group is not None:
                groups.append(group.cpu())
            mus.append(mu.cpu())
            log_vars.append(log_var.cpu())
            if self.regime_driver is not None:
                regimes.append(self.window_regime(batch).cpu())
        mu, log_var = torch.cat(mus), torch.cat(log_vars)
        stored = torch.cat(groups) if groups else torch.empty(0, dtype=torch.long)
        self.posterior_group = stored.to(self.copula_mean.device)
        self.posterior_mu = mu.to(self.copula_mean.device)
        self.posterior_log_var = log_var.to(self.copula_mean.device)
        z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
        if regimes:
            regime = torch.cat(regimes)
            self.posterior_regime = regime.to(self.copula_mean.device)
            z = torch.cat([z, regime[:, None]], dim=1)
        z = z.numpy()
        copula = get_copula(self.copula_type, z.shape[1], df=self.copula_df).fit(z)
        self.copula_corr.copy_(torch.as_tensor(copula.corr_matrix, dtype=torch.float32))
        self.copula_mean.copy_(torch.as_tensor(copula.marginal_means, dtype=torch.float32))
        self.copula_std.copy_(torch.as_tensor(copula.marginal_stds, dtype=torch.float32))
        self.copula_fitted.fill_(True)
        logger.info("Fitted latent sampler on %d training windows.", len(z))

    def fit_copula(
        self, dataloader: DataLoader, device: torch.device = torch.device("cpu")
    ) -> None:
        """Alias of :meth:`fit_latent_sampler` (kept for backward compatibility)."""
        self.fit_latent_sampler(dataloader, device)

    @torch.no_grad()
    def fit_joint_sampler(
        self,
        windows: Tensor,
        dates: Tensor,
        device: torch.device = torch.device("cpu"),
        chunk_size: int = 4096,
        calibration_steps: int = 4,
    ) -> None:
        """Learn how the groups (tickers) move together, for :meth:`generate_joint`.

        The network models one ticker at a time. Two things tie the tickers together:

        * **The period.** Windows of the same dates share their market conditions, so the
          stored windows are lined up by date.
        * **The daily shocks.** Given z and the regime, the model's shocks are independent
          within a ticker, but in the data they are correlated between tickers. This measures
          those correlations from the training windows (:meth:`Decoder.innovations`).

        Correlations are higher on turbulent days (0.2 between the return shocks of 25 US
        stocks in calm markets, 0.55 in crises), so they are estimated separately per day
        state: days are grouped by the decoder's own volatility for that day, averaged over
        the tickers. Each pair's estimate is shrunk toward the average pair, more so with few
        shared days. Only shocks of the same feature are linked between tickers.

        The shocks' correlations alone leave the generated returns too weakly correlated in
        crises (0.53 against 0.68): there the few biggest days, on which stocks move together
        most, dominate the returns, but count no more than other days among the shocks. So
        the correlations are then calibrated: simulate the training dates, compare the
        correlations of the generated and the real windows per state, correct, and repeat.
        This doesn't change the distribution of any single ticker.

        The decoder also makes turbulent days too calm: its volatility for the return is right
        on average days, but 11-17% too low at five times that level, so the worst days came
        out too mild. One number, fitted before the calibration, corrects this in joint
        generation (:meth:`_fit_stretch`).

        Call it after :meth:`fit_latent_sampler`, with the windows in the same order.

        Args:
            windows: The (scaled) training windows, shape (n, seq_length, input_dim).
            dates: Position of each window's first day in a calendar shared by the groups, or
                -1 to leave it out, shape (n,).
            device: Compute device.
            chunk_size: Windows per forward pass.
            calibration_steps: Rounds of calibration; 0 uses the shocks' own correlations.
        """
        if self.regime_driver is None:
            raise ValueError("Joint generation needs a model with a regime_driver.")
        if not len(windows) == len(dates) == len(self.posterior_group):
            raise ValueError("Pass the windows given to fit_latent_sampler(), with their groups.")
        self.eval()
        group, n_groups = self.posterior_group.cpu(), int(self.posterior_group.max()) + 1
        n_steps, n_feat = windows.shape[1:]
        used = torch.nonzero(dates >= 0).squeeze(1)
        if len(used) == 0:
            logger.warning("The tickers share no complete window; no joint generation.")
            return
        calendar, day = torch.unique(dates[used], return_inverse=True)
        index = torch.full((n_groups, len(calendar)), -1, dtype=torch.long)
        index[group[used], day] = used

        real = torch.zeros(n_groups, len(calendar), n_steps, n_feat)  # in model space
        eps = torch.zeros_like(real)
        log_var = torch.zeros(n_groups, len(calendar), n_steps)
        predicted, squares = [], []  # the return's log-variance and squared residuals
        for c in torch.arange(len(used)).split(chunk_size):
            i = used[c]
            mu = self.posterior_mu[i].to(device)
            std = torch.exp(0.5 * self.posterior_log_var[i]).to(device)
            regime = self.posterior_regime[i].to(device)
            groups = group[i].to(device) if self.num_groups else None
            y = self.to_model_space(windows[i].to(device))
            z = self._condition(mu + std * torch.randn_like(mu), regime, groups)
            real[group[i], day[c]] = y.cpu()
            eps[group[i], day[c]] = self.decoder.innovations(y, z)[0].cpu()
            expected = self.decoder.forward_dist(self._condition(mu, regime, groups))[1]
            log_var[group[i], day[c]] = expected[..., self.regime_driver].cpu()
            mean, sampled = (p[..., self.regime_driver] for p in self.decoder.forward_dist(z))
            predicted.append(sampled.cpu())
            squares.append((y[..., self.regime_driver] - mean).pow(2).cpu())
        stretch = torch.zeros(n_feat)
        stretch[self.regime_driver] = self._fit_stretch(torch.cat(predicted), torch.cat(squares))
        self.joint_stretch = stretch.to(self.copula_mean.device)

        have = (index >= 0).float()  # (groups, dates)
        market = log_var.sum(dim=0) / have.sum(dim=0)[:, None]
        edges = torch.quantile(market.flatten(), torch.tensor(self.DAY_STATES))
        state = torch.searchsorted(edges, market.contiguous())
        have = have.bool()
        self.joint_index = index.to(self.copula_mean.device)
        self.joint_state = state.to(self.copula_mean.device)

        def per_state(x: Tensor, state: Tensor, have: Tensor) -> Tensor:
            days = have[:, :, None].expand(-1, -1, n_steps)
            return torch.stack(
                [
                    self._pair_correlation(x[:, state == s], days[:, state == s], n_steps)
                    for s in range(len(edges) + 1)
                ]
            )

        corr = _valid_correlation(per_state(eps, state, have))
        target = per_state(real, state, have)
        # The decoder mixes a ticker's own shocks (x_f = sum_a L_fa eps_a), so a feature's
        # correlation between tickers is the sum of L_fa^2 times those of the shocks.
        mixing = self.decoder.noise_mixing()
        mixing = torch.eye(n_feat) if mixing is None else mixing.cpu()
        unmix = torch.linalg.inv(mixing.double().pow(2))
        # Simulate short histories several times over, for a stable comparison.
        dates_used = torch.arange(len(calendar)).repeat(max(1, -(-2000 // len(calendar))))
        for _ in range(calibration_steps):
            self._store_joint_corr(corr)
            fake = self._simulate_dates(dates_used, device)
            made = per_state(fake, state[dates_used], have[:, dates_used])
            corr = corr + torch.einsum("fa,saij->sfij", unmix, target - made)
            corr = _valid_correlation(corr)
        self._store_joint_corr(corr)
        logger.info("Fitted joint sampler: %d tickers, %d dates.", n_groups, len(calendar))

    def _fit_stretch(self, log_var: Tensor, squares: Tensor) -> float:
        """How much too compressed the predicted log-variance is on turbulent days.

        Finds b such that ``log_var + b * max(log_var, 0)`` fits the squared residuals
        ``squares`` best (Gaussian maximum likelihood). Only days above the ticker's average
        volatility (0 in scaled units) count and are changed: also correcting the calm days,
        or other features, made single tickers slightly easier to tell from real ones.
        """
        turbulent = log_var > 0
        x, r2 = log_var[turbulent].double(), squares[turbulent].double()
        b = 0.0
        if len(x) == 0:
            return b
        for _ in range(50):  # Newton's method on a convex function
            u = r2 * torch.exp(-(1 + b) * x)
            step = float((x * (u - 1)).sum() / (x.pow(2) * u).sum().clamp(min=1e-12))
            b = min(max(b + step, -self.MAX_STRETCH), self.MAX_STRETCH)
            if abs(step) < 1e-6:
                break
        return b

    def _store_joint_corr(self, corr: Tensor) -> None:
        """Set ``joint_corr`` from matrices per state and feature, (states, F, groups, groups)."""
        n_states, n_feat, n_groups, _ = corr.shape
        full = torch.zeros(n_states, n_groups, n_feat, n_groups, n_feat)
        for f in range(n_feat):
            full[:, :, f, :, f] = corr[:, f].float()
        size = n_groups * n_feat
        self.joint_corr = full.view(n_states, size, size).to(self.copula_mean.device)

    def _simulate_dates(self, dates: Tensor, device: torch.device) -> Tensor:
        """Joint model-space windows of all groups for ``dates``; 0 where a group has none."""
        n_groups = len(self.joint_index)
        n_steps, n_feat = self.decoder.seq_length, self.decoder.output_proj.out_features
        out = torch.zeros(n_groups, len(dates), n_steps, n_feat)
        for c in torch.arange(len(dates)).split(max(1, 100_000 // n_groups)):
            shocks = self._joint_shocks(range(n_groups), self.joint_state[dates[c]].to(device))
            for k in range(n_groups):
                row = self.joint_index.cpu()[k, dates[c]]
                ok = row >= 0
                if ok.any():
                    y = self._sample_rows(row[ok], k, shocks[k][ok.to(device)], device)
                    out[k, c[ok]] = y.cpu()
        return out

    def _sample_rows(
        self,
        row: Tensor,
        group: int,
        eps: Tensor,
        device: torch.device,
        temperature: float = 1.0,
        sampler: str = "posterior",
        shift: Optional[Tensor] = None,
    ) -> Tensor:
        """Model-space windows of one group from its stored windows ``row`` and shocks ``eps``."""
        mu = self.posterior_mu[row].to(device)
        if sampler == "posterior":
            std = torch.exp(0.5 * self.posterior_log_var[row]).to(device)
            z = mu + temperature * std * torch.randn_like(mu)
        else:
            z = temperature * torch.randn_like(mu)
        regime = self.posterior_regime[row].to(device)
        if shift is not None:
            regime = regime + shift.to(device)
        hot = torch.full((len(row),), group, device=device) if self.num_groups else None
        stretch = self.joint_stretch if len(self.joint_stretch) else None  # older checkpoints
        return self.decoder.sample(self._condition(z, regime, hot), eps=eps, stretch=stretch)

    def _pair_correlation(self, x: Tensor, have: Tensor, n_steps: int) -> Tensor:
        """Correlation between groups per feature, shrunk toward the average pair.

        Args:
            x: Values, shape (groups, days, features).
            have: Whether the group has data, shape (groups, days).
            n_steps: Window length, i.e. how often each day occurs in overlapping windows.

        Returns:
            Matrices, shape (features, groups, groups), with ones on the diagonal.
        """
        mask = have.double()
        x = x.double().permute(2, 0, 1)  # (features, groups, days)
        mean = (x * mask).sum(dim=2) / mask.sum(dim=1).clamp(min=1)
        x = (x - mean[..., None]) * mask
        power = x.pow(2) @ mask.T  # sum of squares of row i over the days that j has too
        corr = (x @ x.mT) / torch.sqrt(power * power.mT).clamp(min=1e-12)
        days = mask @ mask.T / n_steps
        between = ~torch.eye(len(mask), dtype=torch.bool)
        total = days[between].sum().clamp(min=1e-12)
        average = (corr * days)[:, between].sum(dim=1) / total
        corr = days * corr + self.SHRINK_DAYS * average[:, None, None]
        corr = corr / (days + self.SHRINK_DAYS)
        return torch.where(between, corr, 1.0)

    def _copula(self):
        copula = get_copula(self.copula_type, len(self.copula_mean), df=self.copula_df)
        copula.corr_matrix = self.copula_corr.cpu().double().numpy()
        copula.marginal_means = self.copula_mean.cpu().double().numpy()
        copula.marginal_stds = self.copula_std.cpu().double().numpy()
        copula._fitted = True
        return copula

    def _resolve_sampler(self, sampler: str, use_copula: bool = True) -> str:
        """Turn "auto" into a concrete latent sampler and check that it has been fitted."""
        if sampler not in ("auto", "posterior", "copula", "prior"):
            raise ValueError(f"Unknown sampler {sampler!r}.")
        if not use_copula:
            sampler = "prior"
        has_posterior = len(self.posterior_mu) > 0
        if sampler == "auto":
            if has_posterior:
                sampler = "posterior"
            elif bool(self.copula_fitted):
                sampler = "copula"
            else:
                logger.warning("Latent sampler not fitted; sampling the N(0, I) prior.")
                sampler = "prior"
        if sampler == "posterior" and not has_posterior:
            raise RuntimeError("No stored posteriors; call fit_latent_sampler() first.")
        if sampler == "copula" and not bool(self.copula_fitted):
            raise RuntimeError("Copula not fitted; call fit_latent_sampler() first.")
        return sampler

    def _check_group(self, group: Optional[int]) -> None:
        if self.num_groups and len(self.posterior_group) == 0 and group is None:
            raise RuntimeError("No stored groups; pass `group` or call fit_latent_sampler().")
        if self.num_groups and group is not None and not 0 <= group < self.num_groups:
            raise ValueError(f"Unknown group {group}; the model has {self.num_groups}.")

    def _stored_windows(self, group: Optional[int]) -> Tensor:
        """Indices of the stored training windows, of one group (ticker) if given."""
        if group is None:
            return torch.arange(len(self.posterior_mu))
        members = torch.nonzero(self.posterior_group.cpu() == group).squeeze(1)
        if len(members) == 0:
            raise ValueError(f"No stored training windows for group {group}.")
        return members

    def training_volatility(self, group: Optional[int] = None) -> Tensor:
        """Return volatility of each stored training window (scaled units), shape (n,)."""
        if self.regime_driver is None:
            raise ValueError("This model has no volatility input; train with regime_conditioning.")
        if len(self.posterior_regime) == 0:
            raise RuntimeError("No stored regimes; call fit_latent_sampler() first.")
        return torch.exp(self.posterior_regime.cpu()[self._stored_windows(group)])

    @torch.no_grad()
    def generate_at_volatility(
        self,
        volatility: Tensor,
        device: torch.device = torch.device("cpu"),
        temperature: float = 1.0,
        sampler: str = "auto",
        group: Optional[int] = None,
        tolerance: float = 0.05,
    ) -> Tensor:
        """Generate one window per entry of ``volatility``, each with that realized volatility.

        The decoder takes the window's volatility as an input, but what comes out only
        roughly follows it: single windows scatter by 25-30%, and at the 98th percentile of
        the training volatility they are 12-14% too calm in the median. So this draws until
        every window is within ``tolerance`` of its target. Windows are never rescaled.
        Raising the input to make up for the shortfall would need fewer draws, but spreads
        the volatility too evenly over the days (kurtosis 0.6 instead of 0.9 around the 90th
        percentile; real windows 2.3).

        The posterior sampler takes z from the training windows closest in volatility
        (the nearest 5%, at least 20), since z also carries part of the regime.

        Args:
            volatility: Target per window: the standard deviation of the return feature
                over the window, in scaled units, shape (n,).
            device: Compute device.
            temperature: Scales the latent spread, as in :meth:`generate`.
            sampler: "auto", "posterior" or "prior". The copula models z and the regime
                jointly, so it can't take a chosen regime.
            group: Ticker, as in :meth:`generate`.
            tolerance: Largest relative error of a window's volatility.

        Returns:
            Synthetic sequences, shape (n, seq_length, input_dim).

        Raises:
            ValueError: If the model can't produce the requested volatility.
        """
        self.eval()
        stored = torch.log(self.training_volatility(group))
        self._check_group(group)
        sampler = self._resolve_sampler(sampler)
        if sampler == "copula":
            raise ValueError("The copula sampler can't take a volatility; use posterior or prior.")
        order = torch.argsort(stored)
        members, stored = self._stored_windows(group)[order], stored[order]

        def draw(target: Tensor) -> Tuple[Tensor, Tensor]:
            """One window per target (log volatility), and its log(achieved / requested)."""
            idx = members[self._pick_near(stored, target)]
            if sampler == "posterior":
                mu = self.posterior_mu[idx].to(device)
                std = torch.exp(0.5 * self.posterior_log_var[idx]).to(device)
                z = mu + temperature * std * torch.randn_like(mu)
            else:
                z = torch.randn(len(target), self.latent_dim, device=device) * temperature
            groups = None
            if self.num_groups:
                groups = self.posterior_group[idx].to(device)
            y = self.decoder.sample(self._condition(z, target.to(device), groups))
            return y, self.window_regime(y).cpu() - target

        target = torch.log(torch.as_tensor(volatility, dtype=torch.float32).cpu())
        return self.from_model_space(self._draw_until(draw, target, tolerance))

    def _pick_near(self, stored: Tensor, target: Tensor) -> Tensor:
        """For each target, a random index among the closest values of the sorted ``stored``."""
        n_near = min(len(stored), max(self.MIN_NEAR, int(self.NEAR_FRACTION * len(stored))))
        first = torch.searchsorted(stored, target) - n_near // 2
        first = first.clamp(0, len(stored) - n_near)
        return first + torch.randint(0, n_near, target.shape)

    @staticmethod
    def _draw_until(
        draw: Callable[[Tensor], Tuple[Tensor, Tensor]],
        target: Tensor,
        tolerance: float,
        batch: int = 4096,
    ) -> Tensor:
        """Redraw samples until each is close to its target.

        Args:
            draw: Maps log targets, shape (m,), to samples, shape (m, ...), and their log
                errors, shape (m,).
            target: Log target per sample, shape (n,).
            tolerance: Largest relative error to accept.
            batch: Draws per round once fewer than ``batch / 8`` samples are missing.

        Returns:
            Samples, shape (n, ...).
        """
        limit = math.log1p(tolerance)
        out, todo = None, torch.arange(len(target))
        for i in range(50):
            tries = min(max(batch // len(todo), 8), 256)  # more for the last few samples
            y, error = draw(target[todo].repeat_interleave(tries))
            if out is None:
                out = y.new_empty(len(target), *y.shape[1:])
            ok = (error.abs() <= limit).view(-1, tries)
            hit = ok.any(dim=1)
            chosen = torch.arange(len(todo)) * tries + ok.int().argmax(dim=1)
            out[todo[hit]] = y[chosen[hit].to(y.device)]
            todo = todo[~hit]
            if len(todo) == 0:
                return out
            if i == 9 and len(todo) == len(target):
                break  # not one success: out of reach
        raise ValueError(
            f"The model can't produce the requested volatility for {len(todo)} of {len(target)} "
            "windows; choose one closer to the training range."
        )

    def _shared_rows(self, groups: Sequence[int]) -> Tuple[Tensor, Tensor]:
        """Dates that all ``groups`` have, and their stored windows (len(groups), dates)."""
        if self.joint_index.numel() == 0:
            raise ValueError("The model has no joint sampler; retrain it on several tickers.")
        rows = self.joint_index.cpu()[list(groups)]
        shared = torch.nonzero((rows >= 0).all(dim=0)).squeeze(1)
        if len(shared) == 0:
            raise ValueError("These tickers have no training period in common.")
        return shared, rows[:, shared]

    def joint_training_volatility(self, groups: Sequence[int], scales: Tensor) -> Tensor:
        """Average volatility of ``groups`` in each training period they share, shape (dates,).

        Args:
            groups: Group indices.
            scales: Volatility of each group in the caller's units per scaled unit.
        """
        _, rows = self._shared_rows(groups)
        volatility = torch.exp(self.posterior_regime.cpu()[rows])
        return (torch.as_tensor(scales, dtype=torch.float32)[:, None] * volatility).mean(dim=0)

    @torch.no_grad()
    def generate_joint(
        self,
        num_samples: int,
        groups: Sequence[int],
        device: torch.device = torch.device("cpu"),
        temperature: float = 1.0,
        sampler: str = "auto",
        volatility: Optional[Tensor] = None,
        scales: Optional[Tensor] = None,
        tolerance: float = 0.05,
    ) -> Tensor:
        """Generate windows of several groups (tickers) that cover the same days.

        Each sample picks a random training period that all the groups have, takes every
        group's latent and regime from it, and draws the daily shocks jointly (see
        :meth:`fit_joint_sampler`). Each group's own windows follow the same distribution as
        with :meth:`generate`, except that only the shared periods are used and that turbulent
        days are more volatile, as in the data.

        With ``volatility``, the average volatility of the groups is chosen instead. Each
        sample then uses a training period of similar average volatility, with all regimes
        shifted by the same factor to match it exactly, and is redrawn until its realized
        average is within ``tolerance``. Calm and volatile tickers keep their differences.

        Args:
            num_samples: Number of joint samples.
            groups: Group indices, in the order of the output.
            device: Compute device.
            temperature: Scales the latent spread, as in :meth:`generate`.
            sampler: "auto", "posterior" or "prior" (z from N(0, I); the regimes and the
                shocks still move together). The copula has no dates, so it can't be used.
            volatility: Target per sample for the average over ``groups`` of ``scales`` times
                the standard deviation of the (scaled) returns, shape (num_samples,).
            scales: Volatility of each group in the units of ``volatility`` per scaled unit
                (default: 1), shape (len(groups),).
            tolerance: Largest relative error of a sample's average volatility.

        Returns:
            Windows, shape (len(groups), num_samples, seq_length, input_dim).

        Raises:
            ValueError: If the tickers share no training period, or the model can't produce
                the requested volatility.
        """
        self.eval()
        sampler = self._resolve_sampler(sampler)
        if sampler == "copula":
            raise ValueError("The copula sampler can't generate jointly; use posterior or prior.")
        shared, rows = self._shared_rows(groups)

        def windows(pick: Tensor, shift: Optional[Tensor] = None) -> Tensor:
            """Model-space windows from the shared periods ``pick``, regimes moved by ``shift``."""
            shocks = self._joint_shocks(groups, self.joint_state[shared[pick]].to(device))
            out = []
            for k, group in enumerate(groups):
                row = rows[k, pick]
                out.append(
                    self._sample_rows(row, group, shocks[k], device, temperature, sampler, shift)
                )
            return torch.stack(out)

        if volatility is None:
            y = windows(torch.randint(0, len(shared), (num_samples,)))
            return self.from_model_space(y)

        if len(volatility) != num_samples:
            raise ValueError(f"{len(volatility)} volatilities for {num_samples} samples.")
        scales = torch.ones(len(groups)) if scales is None else torch.as_tensor(scales)
        scales = scales.to(torch.float32)
        stored = torch.log(self.joint_training_volatility(groups, scales))
        order = torch.argsort(stored)

        def draw(target: Tensor) -> Tuple[Tensor, Tensor]:
            """One joint sample per target (log volatility), and log(achieved / requested)."""
            pick = order[self._pick_near(stored[order], target)]
            y = windows(pick, target - stored[pick])
            achieved = torch.exp(self.window_regime(y.flatten(0, 1))).view(len(groups), -1)
            average = (scales[:, None] * achieved.cpu()).mean(dim=0)
            return y.transpose(0, 1), torch.log(average) - target

        target = torch.log(torch.as_tensor(volatility, dtype=torch.float32).cpu())
        # A draw decodes a window per group, so make fewer of them for the last samples.
        batch = max(4096 // len(groups), 256)
        y = self._draw_until(draw, target, tolerance, batch)
        return self.from_model_space(y.transpose(0, 1))

    def _joint_shocks(self, groups: Sequence[int], state: Tensor) -> Tensor:
        """Shocks for :meth:`Decoder.sample`, correlated between groups.

        Args:
            groups: Group indices.
            state: State of each day, shape (n, seq_length).

        Returns:
            Shocks, shape (len(groups), n, seq_length, features). Each group's are distributed
            exactly like the decoder's own: independent over days and features, with the
            same tails.
        """
        n_feat = self.decoder.output_proj.out_features
        rows = torch.tensor([g * n_feat + f for g in groups for f in range(n_feat)])
        corr = self.joint_corr.cpu()[:, rows][:, :, rows]
        root = torch.linalg.cholesky(corr.double()).to(state.device, torch.float32)
        flat = state.flatten()
        eps = torch.randn(len(flat), len(rows), device=state.device)
        for s in range(len(root)):
            eps[flat == s] = eps[flat == s] @ root[s].T
        eps = eps.view(len(flat), len(groups), n_feat)
        df = self.decoder.noise_df()
        if df is not None:
            # A multivariate Student-t per feature: one chi-square per day for all tickers, so
            # extreme days tend to be shared.
            chi2 = torch.distributions.Chi2(df).sample((len(flat), 1))
            eps = eps * torch.sqrt((df - 2.0) / chi2)
        return eps.transpose(0, 1).reshape(len(groups), *state.shape, n_feat)

    @torch.no_grad()
    def generate(
        self,
        num_samples: int,
        device: torch.device = torch.device("cpu"),
        temperature: float = 1.0,
        use_copula: bool = True,
        sampler: str = "auto",
        group: Optional[int] = None,
    ) -> Tensor:
        """Generate synthetic sequences.

        Latent samplers:

        * ``"posterior"``: pick a training window at random and draw z from its
          encoder posterior N(mu_i, sigma_i^2), i.e. sample the aggregate
          posterior exactly. Reproduces rare regimes (e.g. crash-level
          volatility) at their training frequency; a fitted Gaussian copula
          smooths the non-Gaussian latent distribution and under-samples them.
        * ``"copula"``: the fitted Gaussian / Student-t copula.
        * ``"prior"``: N(0, I).
        * ``"auto"`` (default): posterior if fitted, else copula, else prior.

        Args:
            num_samples: Number of sequences to generate.
            device: Compute device.
            temperature: Scales the latent spread (>1 = more diverse). For the
                posterior sampler it scales each posterior's sigma. With regime
                conditioning it leaves the regime alone.
            use_copula: Legacy switch; False forces the prior sampler.
            sampler: "auto", "posterior", "copula" or "prior".
            group: Reuse only the stored windows of this group (ticker), see
                :meth:`fit_latent_sampler`. The posterior sampler then takes z and the
                regime from that group, the prior sampler only the regime. The copula
                is fitted to all groups together, so there it only sets the decoder's
                group input (if ``num_groups`` > 0). With None, windows come from all
                groups at their training frequency.

        Returns:
            Synthetic sequences, shape (num_samples, seq_length, input_dim).
        """
        self.eval()
        sampler = self._resolve_sampler(sampler, use_copula)
        self._check_group(group)
        members = None
        if group is not None and sampler != "copula":
            members = self._stored_windows(group)

        def pick(n_stored: int) -> Tensor:
            """Random indices of stored windows, from ``group`` only if given."""
            if members is None:
                return torch.randint(0, n_stored, (num_samples,))
            return members[torch.randint(0, len(members), (num_samples,))]

        regime = idx = None
        if self.regime_driver is not None and sampler != "copula":
            if len(self.posterior_regime) == 0:
                raise RuntimeError("No stored regimes; call fit_latent_sampler() first.")
        if sampler == "posterior":
            idx = pick(len(self.posterior_mu))
            mu = self.posterior_mu[idx].to(device)
            std = torch.exp(0.5 * self.posterior_log_var[idx]).to(device)
            z = mu + temperature * std * torch.randn_like(mu)
            if self.regime_driver is not None:
                regime = self.posterior_regime[idx].to(device)
        elif sampler == "copula":
            zr = self._copula().sample_tensor(num_samples, device=device)
            mean = self.copula_mean.to(device)
            z = (mean + (zr - mean) * temperature)[:, : self.latent_dim]
            if self.regime_driver is not None:
                regime = zr[:, -1]
        else:
            z = torch.randn(num_samples, self.latent_dim, device=device) * temperature
            if self.regime_driver is not None:
                idx = pick(len(self.posterior_regime))
                regime = self.posterior_regime[idx].to(device)
        groups = None
        if self.num_groups and group is not None:
            groups = torch.full((num_samples,), group, device=device)
        elif self.num_groups:  # the group of each reused window, else drawn at random
            idx = pick(len(self.posterior_group)) if idx is None else idx
            groups = self.posterior_group[idx].to(device)
        z = self._condition(z, regime, groups)
        if self.recon_loss != "gaussian":
            return self.decoder(z)
        return self.from_model_space(self.decoder.sample(z))
