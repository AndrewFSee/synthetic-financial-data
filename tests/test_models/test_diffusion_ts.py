"""Tests for the Diffusion-TS model."""

import math

import pytest
import torch

from synfin.models.diffusion_ts import DiffusionTS
from synfin.models.diffusion_ts.decomposition import DecompositionHead
from synfin.models.diffusion_ts.sampler import sample
from synfin.models.diffusion_ts.transformer_backbone import TransformerDenoiser


@pytest.fixture
def small_diffusion_ts():
    return DiffusionTS(
        in_channels=5,
        seq_length=10,
        num_timesteps=20,
        noise_schedule="linear",
        d_model=16,
        n_heads=2,
        n_layers=1,
        dim_feedforward=32,
        time_embed_dim=16,
        trend_degree=2,
        num_harmonics=3,
    )


def test_decomposition_head_shape():
    """DecompositionHead maps hidden states to (batch, seq_len, out_channels)."""
    head = DecompositionHead(d_model=16, out_channels=5, trend_degree=2, num_harmonics=3)
    h = torch.randn(4, 10, 16)
    out = head(h)
    assert out.shape == (4, 10, 5)


def test_transformer_denoiser_predicts_x0_shape():
    """Backbone predicts a clean signal with the same shape as the input."""
    net = TransformerDenoiser(
        in_channels=5, seq_length=10, d_model=16, n_heads=2, n_layers=1, time_embed_dim=16
    )
    x = torch.randn(4, 10, 5)
    t = torch.randint(0, 20, (4,))
    out = net(x, t)
    assert out.shape == x.shape


def test_diffusion_ts_q_sample(small_diffusion_ts):
    """q_sample produces correct shape."""
    x0 = torch.randn(4, 10, 5)
    t = torch.randint(0, 20, (4,))
    xt = small_diffusion_ts.q_sample(x0, t)
    assert xt.shape == x0.shape


def test_diffusion_ts_training_loss(small_diffusion_ts):
    """training_loss returns a finite positive scalar."""
    x0 = torch.randn(4, 10, 5)
    loss = small_diffusion_ts.training_loss(x0)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0


def test_diffusion_ts_loss_backward(small_diffusion_ts):
    """The combined loss is differentiable end-to-end."""
    x0 = torch.randn(4, 10, 5)
    loss = small_diffusion_ts.training_loss(x0)
    loss.backward()
    grads = [p.grad for p in small_diffusion_ts.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("loss_type", ["l1", "l2"])
def test_loss_matches_authors_formula(loss_type):
    """Same value as the paper's published code: weighted error over time and over the FFT."""
    model = DiffusionTS(
        in_channels=2, seq_length=10, num_timesteps=50, d_model=8, n_heads=2, loss_type=loss_type
    ).eval()
    x0 = torch.randn(6, 10, 2)
    torch.manual_seed(1)
    loss = model.training_loss(x0)

    torch.manual_seed(1)
    t = torch.randint(0, 50, (6,))
    pred = model.predict_x0(model.q_sample(x0, t, torch.randn_like(x0)), t)
    error = torch.nn.functional.l1_loss if loss_type == "l1" else torch.nn.functional.mse_loss
    fp, ft = (torch.fft.fft(v.transpose(1, 2), norm="forward") for v in (pred, x0))
    freq = error(fp.real, ft.real, reduction="none") + error(fp.imag, ft.imag, reduction="none")
    loss_t = error(pred, x0, reduction="none") + math.sqrt(10) / 5 * freq.transpose(1, 2)
    abar = model.alphas_cumprod
    weight = torch.sqrt(model.alphas) * torch.sqrt(1 - abar) / model.betas / 100
    expected = (loss_t.mean(dim=(1, 2)) * weight[t]).mean()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)


def test_loss_options():
    """Plain L1 or L2 when the weighting and the Fourier term are off; bad names are refused."""
    kwargs = dict(in_channels=2, seq_length=10, d_model=8, n_heads=2)
    pred, x0 = torch.randn(3, 10, 2), torch.randn(3, 10, 2)
    for loss_type, power in (("l1", 1), ("l2", 2)):
        model = DiffusionTS(
            loss_type=loss_type, fourier_loss_weight=0, timestep_weighting=False, **kwargs
        )
        expected = ((pred - x0).abs() ** power).mean(dim=(1, 2))
        assert torch.allclose(model._reconstruction_loss(pred, x0), expected)
        assert torch.equal(model.loss_weight, torch.ones(1000))
    with pytest.raises(ValueError, match="loss_type"):
        DiffusionTS(loss_type="huber", **kwargs)


def test_loss_weight_is_not_saved(small_diffusion_ts):
    """Checkpoints from before the timestep weighting existed must still load."""
    assert "loss_weight" not in small_diffusion_ts.state_dict()


def test_diffusion_ts_ddim_sample(small_diffusion_ts):
    """DDIM sampler produces correct shape."""
    samples = sample(small_diffusion_ts, num_samples=4, seq_length=10, method="ddim", ddim_steps=5)
    assert samples.shape == (4, 10, 5)


def test_diffusion_ts_ddpm_sample(small_diffusion_ts):
    """DDPM sampler produces correct shape."""
    samples = sample(small_diffusion_ts, num_samples=2, seq_length=10, method="ddpm")
    assert samples.shape == (2, 10, 5)


@pytest.mark.parametrize("ddim_steps", [50, 300, 600])
def test_ddim_spread_does_not_depend_on_step_count(ddim_steps):
    """With the ideal denoiser for N(0, 1) data, samples have std ~1 (was 0.80 at 600 steps)."""
    model = DiffusionTS(in_channels=2, d_model=8, n_heads=2, n_layers=1)
    model.predict_x0 = lambda x, t: model.sqrt_alphas_cumprod[t][:, None, None] * x
    torch.manual_seed(0)
    out = sample(model, num_samples=300, seq_length=30, method="ddim", ddim_steps=ddim_steps)
    assert out.std().item() == pytest.approx(1.0, abs=0.04)
