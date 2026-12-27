"""Build models from config sections, and rebuild them from checkpoint kwargs.

Training resolves a ``model`` config section into explicit constructor kwargs
(:func:`model_kwargs_from_config`), which are stored in the checkpoint;
generation rebuilds the identical model with :func:`create_model`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch.nn as nn

# Bounded (>= 0), right-skewed features the VAE models after a Box-Cox transform.
POWER_FEATURES = ("HighRange", "LowRange")

MODEL_NAMES = ("timegan", "diffusion", "diffusion_ts", "vae_copula")


def model_kwargs_from_config(
    model_name: str,
    input_dim: int,
    seq_length: int,
    model_cfg: Dict[str, Any],
    feature_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Translate a ``model`` config section into constructor kwargs.

    Args:
        model_name: One of :data:`MODEL_NAMES`.
        input_dim: Number of features (taken from the data, not the config).
        seq_length: Window length (taken from the data).
        model_cfg: The ``model`` section of the merged config.
        feature_names: Feature names (used to locate ``LogReturn`` for the
            VAE's ``magnitude_coupling``).

    Returns:
        Keyword arguments for the model class.
    """
    c = model_cfg
    if model_name == "timegan":
        return {
            "input_dim": input_dim,
            "hidden_dim": c.get("hidden_dim", 24),
            "num_layers": c.get("num_layers", 3),
            "noise_dim": c.get("noise_dim", c.get("hidden_dim", 24)),
            "rnn_type": c.get("rnn_type", "gru"),
            "dropout": c.get("dropout", 0.0),
        }
    if model_name == "diffusion":
        unet = c.get("unet", {})
        return {
            "in_channels": input_dim,
            "seq_length": seq_length,
            "num_timesteps": c.get("num_timesteps", 1000),
            "noise_schedule": c.get("noise_schedule", "cosine"),
            "beta_start": c.get("beta_start", 1e-4),
            "beta_end": c.get("beta_end", 0.02),
            "hidden_dims": list(unet.get("hidden_dims", [64, 128, 256, 128, 64])),
            "time_embed_dim": unet.get("time_embed_dim", 128),
            "num_res_blocks": unet.get("num_res_blocks", 2),
            "dropout": unet.get("dropout", 0.1),
            "groups": unet.get("group_norm_groups", 8),
            "prediction": c.get("prediction", "eps"),
        }
    if model_name == "diffusion_ts":
        return {
            "in_channels": input_dim,
            "seq_length": seq_length,
            "num_timesteps": c.get("num_timesteps", 1000),
            "noise_schedule": c.get("noise_schedule", "cosine"),
            "beta_start": c.get("beta_start", 1e-4),
            "beta_end": c.get("beta_end", 0.02),
            "d_model": c.get("d_model", 128),
            "n_heads": c.get("n_heads", 8),
            "n_layers": c.get("n_layers", 3),
            "dim_feedforward": c.get("dim_feedforward", 256),
            "dropout": c.get("dropout", 0.1),
            "time_embed_dim": c.get("time_embed_dim", 128),
            "trend_degree": c.get("trend_degree", 3),
            "num_harmonics": c.get("num_harmonics", 6),
            "fourier_loss_weight": c.get("fourier_loss_weight"),
            "loss_type": c.get("loss_type", "l2"),
            "timestep_weighting": c.get("timestep_weighting", True),
        }
    if model_name == "vae_copula":
        copula = c.get("copula", {})
        return {
            "input_dim": input_dim,
            "hidden_dim": c.get("hidden_dim", 128),
            "latent_dim": c.get("latent_dim", 32),
            "seq_length": seq_length,
            "num_layers": c.get("num_layers", 2),
            "rnn_type": c.get("rnn_type", "lstm"),
            "dropout": c.get("dropout", 0.1),
            "recon_loss": c.get("reconstruction_loss", "gaussian"),
            "ar_noise": c.get("ar_noise", True),
            "noise": c.get("noise_distribution", "gaussian"),
            "garch_noise": c.get("garch_noise", False),
            "correlated_noise": c.get("correlated_noise", False),
            "magnitude_driver": (
                list(feature_names).index("LogReturn")
                if c.get("magnitude_coupling", False)
                and feature_names is not None
                and "LogReturn" in feature_names
                else None
            ),
            "regime_driver": (
                list(feature_names).index("LogReturn")
                if c.get("regime_conditioning", False)
                and feature_names is not None
                and "LogReturn" in feature_names
                else None
            ),
            "regime_to_heads": c.get("regime_to_heads", False),
            "copula_type": copula.get("type", "gaussian"),
            "copula_df": float(copula.get("df", 4.0)),
        }
    raise ValueError(f"Unknown model {model_name!r}; use one of {MODEL_NAMES}.")


def power_feature_params(
    train_windows: np.ndarray,
    feature_names: Sequence[str],
    scaler: Dict[str, Sequence[float]],
    offset_fraction: float = 0.1,
    lam: Optional[float] = None,
) -> List[List[float]]:
    """``[index, lower_bound, offset, lambda]`` (scaled units) for ``power_features``.

    The lower bound is raw 0 in scaled units; the offset is ``offset_fraction``
    times the median positive (shifted) value in the training windows, so exact
    zeros map to a finite value; lambda is ``lam`` if given, else the Box-Cox
    maximum-likelihood estimate on the shifted training values (invariant to
    the scaling).
    """
    from scipy.stats import boxcox

    out = []
    for name in POWER_FEATURES:
        if name not in feature_names:
            continue
        i = list(feature_names).index(name)
        bound = (0.0 - scaler["center"][i]) / scaler["scale"][i]
        shifted = train_windows[..., i] - bound
        offset = offset_fraction * float(np.median(shifted[shifted > 1e-9]))
        lam_i = lam if lam is not None else boxcox(np.clip(shifted, 0.0, None).ravel() + offset)[1]
        out.append([float(i), float(bound), offset, float(lam_i)])
    return out


def create_model(model_name: str, kwargs: Dict[str, Any]) -> nn.Module:
    """Instantiate a model by name with explicit kwargs."""
    if model_name == "timegan":
        from synfin.models.timegan import TimeGAN

        return TimeGAN(**kwargs)
    if model_name == "diffusion":
        from synfin.models.diffusion import DiffusionModel

        return DiffusionModel(**kwargs)
    if model_name == "diffusion_ts":
        from synfin.models.diffusion_ts import DiffusionTS

        return DiffusionTS(**kwargs)
    if model_name == "vae_copula":
        from synfin.models.vae_copula import VAECopula

        return VAECopula(**kwargs)
    raise ValueError(f"Unknown model {model_name!r}; use one of {MODEL_NAMES}.")
