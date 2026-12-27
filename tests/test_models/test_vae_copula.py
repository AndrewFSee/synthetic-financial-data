"""Tests for VAE+Copula model."""

import numpy as np
import pytest
import torch

from synfin.models.vae_copula import VAECopula
from synfin.models.vae_copula.copula import GaussianCopula, StudentTCopula, get_copula
from synfin.models.vae_copula.decoder import Decoder
from synfin.models.vae_copula.encoder import Encoder


@pytest.fixture
def small_vae():
    return VAECopula(
        input_dim=5,
        hidden_dim=16,
        latent_dim=8,
        seq_length=10,
        num_layers=1,
    )


def test_encoder_shape():
    """Encoder produces mu and log_var of correct shape."""
    enc = Encoder(input_dim=5, hidden_dim=16, latent_dim=8, num_layers=1)
    x = torch.randn(4, 10, 5)
    mu, log_var = enc(x)
    assert mu.shape == (4, 8)
    assert log_var.shape == (4, 8)


def test_decoder_shape():
    """Decoder produces output of correct shape."""
    dec = Decoder(latent_dim=8, hidden_dim=16, output_dim=5, seq_length=10, num_layers=1)
    z = torch.randn(4, 8)
    out = dec(z)
    assert out.shape == (4, 10, 5)


def test_vae_forward(small_vae):
    """VAE forward pass returns (x_recon, mu, log_var) of correct shapes."""
    x = torch.randn(4, 10, 5)
    x_recon, mu, log_var = small_vae(x)
    assert x_recon.shape == x.shape
    assert mu.shape == (4, 8)
    assert log_var.shape == (4, 8)


def test_vae_negative_elbo(small_vae):
    """The Gaussian negative ELBO returns scalars with a non-negative KL."""
    x = torch.randn(4, 10, 5)
    loss, recon, kl = small_vae.negative_elbo(x)
    assert loss.ndim == 0
    assert torch.isfinite(recon)
    assert kl.item() >= 0
    with pytest.raises(ValueError, match="negative_elbo"):
        small_vae.elbo_loss(x, *small_vae(x))


def test_vae_legacy_mse_elbo_loss():
    """The legacy mean-only decoder keeps the old elbo_loss API."""
    vae = VAECopula(
        input_dim=5, hidden_dim=16, latent_dim=8, seq_length=10, num_layers=1, recon_loss="mse"
    )
    vae.eval()  # deterministic latent (z = mu) so both paths see the same z
    x = torch.randn(4, 10, 5)
    loss, recon, kl = vae.elbo_loss(x, *vae(x))
    assert recon.item() >= 0 and kl.item() >= 0
    assert torch.isclose(vae.negative_elbo(x)[0], loss)


def test_ar_noise_nll_matches_exact_gaussian_density():
    """The AR(1) likelihood equals the multivariate normal with cov sigma_i sigma_j rho^|i-j|."""
    from scipy.stats import multivariate_normal

    torch.manual_seed(0)
    dec = Decoder(
        latent_dim=3,
        hidden_dim=8,
        output_dim=1,
        seq_length=6,
        num_layers=1,
        heteroscedastic=True,
        ar_noise=True,
    )
    with torch.no_grad():
        dec.noise_rho_raw.fill_(0.8)
    z = torch.randn(1, 3)
    x = torch.randn(1, 6, 1)
    with torch.no_grad():
        mean, log_var = dec.forward_dist(z)
        nll = dec.nll(x, z).item() * 6  # per-element mean -> total
        rho = dec.noise_rho().item()
    sd = np.exp(0.5 * log_var[0, :, 0].numpy())
    lags = np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
    cov = np.outer(sd, sd) * rho**lags
    exact = -multivariate_normal(mean[0, :, 0].numpy(), cov).logpdf(x[0, :, 0].numpy())
    assert nll + 3 * np.log(2 * np.pi) == pytest.approx(exact, rel=1e-4)


def test_ar_noise_learns_persistence_where_it_exists():
    """Feature 0 is AR(1) with rho=0.7, feature 1 is white noise."""
    torch.manual_seed(0)
    n, t = 512, 20
    eps = torch.randn(n, t, 2)
    data = eps.clone()
    for k in range(1, t):
        data[:, k, 0] = 0.7 * data[:, k - 1, 0] + (1 - 0.49) ** 0.5 * eps[:, k, 0]
    loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=True)
    vae = VAECopula(input_dim=2, hidden_dim=16, latent_dim=2, seq_length=t, num_layers=1)
    opt = torch.optim.Adam(vae.parameters(), lr=1e-2)
    vae.training_step(loader, opt, epochs=40, kl_annealing=False)
    vae.fit_copula(loader)
    rho = vae.decoder.noise_rho().detach()
    assert rho[0] > 0.3 and abs(rho[1]) < 0.2

    samples = vae.generate(512)
    x = samples - samples.mean(dim=1, keepdim=True)
    acf1 = ((x[:, 1:] * x[:, :-1]).sum(dim=(0, 1)) / (x * x).sum(dim=(0, 1))).numpy()
    assert acf1[0] > 0.45  # real within-window lag-1 ACF of an AR(0.7) is ~0.6
    assert abs(acf1[1]) < 0.2


def test_student_t_nll_matches_scipy_density():
    """Without AR, the NLL is the standardized-t log density (constant-matched)."""
    from scipy.stats import t as student_t

    torch.manual_seed(1)
    dec = Decoder(
        latent_dim=3,
        hidden_dim=8,
        output_dim=2,
        seq_length=7,
        num_layers=1,
        heteroscedastic=True,
        noise="student_t",
    )
    z, x = torch.randn(4, 3), torch.randn(4, 7, 2) * 2
    with torch.no_grad():
        total = dec.nll(x, z).item() * x.numel()
        mean, log_var = dec.forward_dist(z)
        df = dec.noise_df().numpy()
    sd = np.exp(0.5 * log_var.numpy())
    c = np.sqrt((df - 2) / df)
    e = (x.numpy() - mean.numpy()) / sd
    exact = -(student_t.logpdf(e / c, df) - np.log(c) - np.log(sd)).sum()
    assert total + 0.5 * np.log(2 * np.pi) * x.numel() == pytest.approx(exact, rel=1e-5)


def test_student_t_noise_learns_fat_tails_where_they_exist():
    """Feature 0 has t(3) shocks, feature 1 Gaussian: df(0) ends well below df(1)."""
    torch.manual_seed(0)
    n, t = 512, 20
    data = torch.randn(n, t, 2)
    fat = torch.distributions.StudentT(torch.tensor(3.0)).sample((n, t))
    data[:, :, 0] = fat / np.sqrt(3.0)  # unit variance
    loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=True)
    vae = VAECopula(
        input_dim=2, hidden_dim=16, latent_dim=2, seq_length=t, num_layers=1, noise="student_t"
    )
    opt = torch.optim.Adam(vae.parameters(), lr=1e-2)
    vae.training_step(loader, opt, epochs=80, kl_annealing=False)
    df = vae.decoder.noise_df().detach()
    assert df[0] < 5.0 < df[1]
    vae.fit_copula(loader)
    s = vae.generate(1024)
    tail = lambda v: float(v.abs().quantile(0.999) / v.std())  # noqa: E731
    assert tail(s[:, :, 0]) > 4.5 > tail(s[:, :, 1])  # Gaussian ~3.3, unit t(3) ~7.4


def test_garch_nll_matches_reference_recursion():
    """GARCH(1,1) likelihood (Gaussian innovations, no AR) against a direct numpy version."""
    torch.manual_seed(2)
    dec = Decoder(
        latent_dim=3,
        hidden_dim=8,
        output_dim=1,
        seq_length=8,
        num_layers=1,
        heteroscedastic=True,
        garch_noise=True,
    )
    z, x = torch.randn(2, 3), torch.randn(2, 8, 1) * 1.5
    with torch.no_grad():
        total = dec.nll(x, z).item() * x.numel()
        mean, log_var = dec.forward_dist(z)
        alpha, beta = (p.item() for p in dec.garch_params())
    e = ((x - mean) * torch.exp(-0.5 * log_var)).numpy()[:, :, 0]
    lv = log_var.numpy()[:, :, 0]
    expected = 0.0
    for b in range(e.shape[0]):
        g = 1.0
        for t in range(e.shape[1]):
            if t > 0:
                g = (1 - alpha - beta) + alpha * e[b, t - 1] ** 2 + beta * g
            expected += 0.5 * lv[b, t] + 0.5 * np.log(g) + 0.5 * e[b, t] ** 2 / g
    assert total == pytest.approx(expected, rel=1e-5)


def test_garch_noise_learns_volatility_feedback():
    """On GARCH data the learned alpha grows and samples show |x| autocorrelation."""
    rng = np.random.default_rng(0)
    n, t, a, b = 512, 30, 0.2, 0.75
    data = np.empty((n, t, 1))
    for i in range(n):
        g, x_prev = 1.0, 0.0
        for k in range(t):
            if k > 0:
                g = (1 - a - b) + a * x_prev**2 + b * g
            x_prev = np.sqrt(g) * rng.standard_normal()
            data[i, k, 0] = x_prev
    loader = torch.utils.data.DataLoader(
        torch.tensor(data, dtype=torch.float32), batch_size=64, shuffle=True
    )
    torch.manual_seed(0)
    vae = VAECopula(
        input_dim=1, hidden_dim=16, latent_dim=2, seq_length=t, num_layers=1, garch_noise=True
    )
    opt = torch.optim.Adam(vae.parameters(), lr=1e-2)
    vae.training_step(loader, opt, epochs=40, kl_annealing=False)
    alpha, _ = vae.decoder.garch_params()
    assert alpha.item() > 0.1  # started at 0.05
    vae.fit_copula(loader)
    s = vae.generate(512)[:, :, 0].abs()
    s = s - s.mean(dim=1, keepdim=True)
    assert ((s[:, 1:] * s[:, :-1]).sum() / (s * s).sum()).item() > 0.05


def _fitted_small_vae():
    torch.manual_seed(0)
    data = torch.randn(96, 10, 3)
    loader = torch.utils.data.DataLoader(data, batch_size=32)
    vae = VAECopula(input_dim=3, hidden_dim=8, latent_dim=4, seq_length=10, num_layers=1)
    vae.training_step(loader, torch.optim.Adam(vae.parameters(), lr=1e-2), epochs=3)
    vae.fit_latent_sampler(loader)
    return vae, data


def test_posterior_sampler_stores_and_samples_aggregate_posterior():
    vae, data = _fitted_small_vae()
    assert vae.posterior_mu.shape == (96, 4)
    with torch.no_grad():
        mu, log_var = vae.encoder(data)
    assert torch.allclose(vae.posterior_mu, mu)
    # Latents sampled with temperature 0 are exactly stored posterior means.
    torch.manual_seed(1)
    out = vae.generate(16, sampler="posterior", temperature=0.0)
    assert out.shape == (16, 10, 3)
    for name in ("posterior", "copula", "prior", "auto"):
        assert vae.generate(4, sampler=name).shape == (4, 10, 3)
    with pytest.raises(ValueError):
        vae.generate(4, sampler="nope")


def test_posterior_buffers_survive_checkpoint_roundtrip(tmp_path):
    from synfin.training.checkpoint import load_checkpoint, save_checkpoint

    vae, _ = _fitted_small_vae()
    kwargs = {"input_dim": 3, "hidden_dim": 8, "latent_dim": 4, "seq_length": 10, "num_layers": 1}
    path = save_checkpoint(tmp_path / "v.pt", vae, model_name="vae_copula", model_kwargs=kwargs)
    loaded, _ = load_checkpoint(path)  # fresh model has empty (0, 4) buffers
    assert torch.equal(loaded.posterior_mu, vae.posterior_mu)
    assert torch.equal(loaded.posterior_log_var, vae.posterior_log_var)
    assert loaded.generate(4).shape == (4, 10, 3)


def test_loads_checkpoint_saved_before_posterior_sampling():
    """State dicts without posterior buffers (older checkpoints) still load."""
    vae, _ = _fitted_small_vae()
    legacy = {k: v for k, v in vae.state_dict().items() if not k.startswith("posterior_")}
    fresh = VAECopula(input_dim=3, hidden_dim=8, latent_dim=4, seq_length=10, num_layers=1)
    fresh.load_state_dict(legacy)  # strict
    assert len(fresh.posterior_mu) == 0
    assert bool(fresh.copula_fitted)
    assert fresh.generate(4).shape == (4, 10, 3)  # auto -> copula
    with pytest.raises(RuntimeError):
        fresh.load_state_dict({"not_a_key": torch.zeros(1)})  # other errors still raised


def test_unfitted_sampler_errors_and_auto_falls_back():
    vae = VAECopula(input_dim=3, hidden_dim=8, latent_dim=4, seq_length=10, num_layers=1)
    with pytest.raises(RuntimeError):
        vae.generate(2, sampler="posterior")
    with pytest.raises(RuntimeError):
        vae.generate(2, sampler="copula")
    assert vae.generate(2).shape == (2, 10, 3)  # auto -> prior


def test_magnitude_coupling_nll_matches_manual_computation():
    """Gaussian, no AR/GARCH: the coupled feature's density is N(c h, 1 - c^2) in eta space."""
    torch.manual_seed(3)
    dec = Decoder(
        latent_dim=3,
        hidden_dim=8,
        output_dim=2,
        seq_length=5,
        num_layers=1,
        heteroscedastic=True,
        magnitude_driver=0,
    )
    with torch.no_grad():
        dec.coupling_raw.fill_(0.8)
    z, x = torch.randn(3, 3), torch.randn(3, 5, 2)
    with torch.no_grad():
        total = dec.nll(x, z).item() * x.numel()
        mean, log_var = dec.forward_dist(z)
        c = dec.magnitude_coupling()[1].item()
    e = ((x - mean) * torch.exp(-0.5 * log_var)).numpy()
    lv = log_var.numpy()
    m = np.sqrt(2 / np.pi)
    h = (np.abs(e[..., 0]) - m) / np.sqrt(1 - m**2)
    s = np.sqrt(1 - c**2)
    eps1 = (e[..., 1] - c * h) / s
    expected = (0.5 * lv[..., 0] + 0.5 * e[..., 0] ** 2).sum() + (
        0.5 * lv[..., 1] + np.log(s) + 0.5 * eps1**2
    ).sum()
    assert total == pytest.approx(expected, rel=1e-5)


def test_magnitude_coupling_learns_volume_volatility_link():
    """Feature 1 rises with |shock of feature 0| (c=0.6); feature 2 is unrelated."""
    rng = np.random.default_rng(0)
    n, t, c_true = 512, 20, 0.6
    r = rng.standard_normal((n, t))
    m = np.sqrt(2 / np.pi)
    h = (np.abs(r) - m) / np.sqrt(1 - m**2)
    vol = c_true * h + np.sqrt(1 - c_true**2) * rng.standard_normal((n, t))
    data = np.stack([r, vol, rng.standard_normal((n, t))], axis=-1)
    loader = torch.utils.data.DataLoader(
        torch.tensor(data, dtype=torch.float32), batch_size=64, shuffle=True
    )
    torch.manual_seed(0)
    vae = VAECopula(
        input_dim=3, hidden_dim=16, latent_dim=2, seq_length=t, num_layers=1, magnitude_driver=0
    )
    vae.training_step(loader, torch.optim.Adam(vae.parameters(), lr=1e-2), epochs=30)
    c = vae.decoder.magnitude_coupling().detach()
    assert c[0] == 0 and c[1] > 0.4 and abs(c[2]) < 0.15
    vae.fit_latent_sampler(loader)
    s = vae.generate(512).numpy()
    corr = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]  # noqa: E731
    assert corr(s[..., 1], np.abs(s[..., 0])) > 0.3
    assert abs(corr(s[..., 2], np.abs(s[..., 0]))) < 0.1


def test_factory_wires_magnitude_coupling():
    from synfin.models.factory import model_kwargs_from_config

    cfg = {"magnitude_coupling": True}
    names = ["OpenGap", "LogReturn", "LogVolumeRel"]
    assert model_kwargs_from_config("vae_copula", 3, 10, cfg, names)["magnitude_driver"] == 1
    assert model_kwargs_from_config("vae_copula", 3, 10, cfg)["magnitude_driver"] is None
    assert model_kwargs_from_config("vae_copula", 3, 10, {}, names)["magnitude_driver"] is None


def test_factory_wires_regime_conditioning():
    from synfin.models.factory import model_kwargs_from_config

    names = ["OpenGap", "LogReturn", "LogVolumeRel"]
    kw = model_kwargs_from_config("vae_copula", 3, 10, {"regime_conditioning": True}, names)
    assert kw["regime_driver"] == 1
    assert model_kwargs_from_config("vae_copula", 3, 10, {}, names)["regime_driver"] is None


def test_correlated_noise_nll_matches_multivariate_normal():
    """Gaussian + mixing: each step is N(mean_t, D_t L L^T D_t) exactly."""
    from scipy.stats import multivariate_normal

    torch.manual_seed(5)
    dec = Decoder(
        latent_dim=3,
        hidden_dim=8,
        output_dim=3,
        seq_length=4,
        num_layers=1,
        heteroscedastic=True,
        correlated_noise=True,
    )
    with torch.no_grad():
        dec.mix_lower.normal_()
    z, x = torch.randn(2, 3), torch.randn(2, 4, 3)
    with torch.no_grad():
        total = dec.nll(x, z).item() * x.numel()
        mean, log_var = dec.forward_dist(z)
        C = dec.noise_correlation().numpy()
    sd = np.exp(0.5 * log_var.numpy())
    exact = 0.0
    for b in range(2):
        for t in range(4):
            cov = np.outer(sd[b, t], sd[b, t]) * C
            exact -= multivariate_normal(mean[b, t].numpy(), cov).logpdf(x[b, t].numpy())
    assert total + 0.5 * np.log(2 * np.pi) * x.numel() == pytest.approx(exact, rel=1e-5)


def test_correlated_noise_learns_same_day_correlation():
    """f1 = 0.7 f0 + noise (corr 0.7), f2 independent."""
    rng = np.random.default_rng(0)
    n, t = 512, 20
    f0 = rng.standard_normal((n, t))
    f1 = 0.7 * f0 + np.sqrt(1 - 0.49) * rng.standard_normal((n, t))
    data = np.stack([f0, f1, rng.standard_normal((n, t))], axis=-1)
    loader = torch.utils.data.DataLoader(
        torch.tensor(data, dtype=torch.float32), batch_size=64, shuffle=True
    )
    torch.manual_seed(0)
    vae = VAECopula(
        input_dim=3,
        hidden_dim=16,
        latent_dim=2,
        seq_length=t,
        num_layers=1,
        correlated_noise=True,
    )
    vae.training_step(loader, torch.optim.Adam(vae.parameters(), lr=1e-2), epochs=30)
    C = vae.decoder.noise_correlation().detach().numpy()
    assert C[1, 0] > 0.55 and abs(C[2, 0]) < 0.15 and abs(C[2, 1]) < 0.15
    vae.fit_latent_sampler(loader)
    s = vae.generate(512).numpy().reshape(-1, 3)
    assert np.corrcoef(s.T)[0, 1] > 0.5


def test_mixing_and_coupling_keep_unit_variance():
    """With mixing + magnitude coupling, standardized noise keeps variance 1 per feature."""
    torch.manual_seed(6)
    dec = Decoder(
        latent_dim=2,
        hidden_dim=8,
        output_dim=3,
        seq_length=50,
        num_layers=1,
        heteroscedastic=True,
        noise="student_t",
        correlated_noise=True,
        magnitude_driver=0,
    )
    with torch.no_grad():
        dec.mix_lower.normal_()
        dec.coupling_raw.fill_(1.0)
        z = torch.randn(1, 2).expand(4000, 2)
        mean, log_var = dec.forward_dist(z)
        u = (dec.sample(z) - mean) * torch.exp(-0.5 * log_var)
    var = u.reshape(-1, 3).var(dim=0).numpy()
    np.testing.assert_allclose(var, 1.0, atol=0.06)


def test_noise_option_validation():
    with pytest.raises(ValueError):
        Decoder(latent_dim=2, output_dim=3, noise="laplace", heteroscedastic=True)
    with pytest.raises(ValueError):
        Decoder(latent_dim=2, output_dim=3, noise="student_t")


def test_ar_noise_disabled_gives_zero_rho():
    vae = VAECopula(input_dim=3, hidden_dim=8, latent_dim=2, seq_length=5, ar_noise=False)
    assert torch.equal(vae.decoder.noise_rho(), torch.zeros(3))
    with pytest.raises(ValueError):
        Decoder(latent_dim=2, output_dim=3, ar_noise=True)


def test_gaussian_vae_generates_noise_not_smooth_curves():
    """Regression: a mean-only decoder produced smooth, near-flat samples on returns.

    Trained on white noise, the Gaussian VAE must reproduce the noise level
    and leave little step-to-step autocorrelation.
    """
    torch.manual_seed(0)
    data = torch.randn(256, 20, 2)
    loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=True)
    vae = VAECopula(input_dim=2, hidden_dim=16, latent_dim=4, seq_length=20, num_layers=1)
    opt = torch.optim.Adam(vae.parameters(), lr=1e-2)
    vae.training_step(loader, opt, epochs=30, kl_annealing=False)
    vae.fit_copula(loader)
    samples = vae.generate(256)
    assert 0.6 < samples.std().item() < 1.5
    x = samples - samples.mean(dim=1, keepdim=True)
    acf1 = ((x[:, 1:] * x[:, :-1]).sum() / (x * x).sum()).item()
    assert abs(acf1) < 0.3


def test_vae_generate(small_vae):
    """VAE.generate produces correct shape."""
    samples = small_vae.generate(num_samples=8)
    assert samples.shape == (8, 10, 5)


def test_gaussian_copula():
    """GaussianCopula fit and sample work correctly."""
    z = np.random.randn(100, 8)
    copula = GaussianCopula(latent_dim=8)
    copula.fit(z)
    samples = copula.sample(50)
    assert samples.shape == (50, 8)


def test_student_t_copula():
    """StudentTCopula fit and sample work correctly."""
    z = np.random.randn(100, 8)
    copula = StudentTCopula(latent_dim=8, df=4.0)
    copula.fit(z)
    samples = copula.sample(50)
    assert samples.shape == (50, 8)


def test_copula_factory():
    """get_copula returns correct copula type."""
    g = get_copula("gaussian", 8)
    assert isinstance(g, GaussianCopula)
    t = get_copula("student_t", 8)
    assert isinstance(t, StudentTCopula)
    with pytest.raises(ValueError):
        get_copula("unknown", 8)


@pytest.mark.parametrize("sampler", ["posterior", "copula", "prior"])
def test_regime_conditioning_reproduces_volatility_regimes(sampler):
    """Window volatility varies 3x+ between windows; a useless latent can't carry it."""
    rng = np.random.default_rng(2)
    n, t = 512, 20
    scale = np.exp(rng.normal(0.0, 0.5, n))[:, None, None]
    data = torch.tensor(scale * rng.standard_normal((n, t, 2)), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=True)
    torch.manual_seed(0)
    vae = VAECopula(
        input_dim=2,
        hidden_dim=16,
        latent_dim=3,
        seq_length=t,
        num_layers=1,
        regime_driver=0,
        kl_weight=5.0,  # keep the regime out of the latent
    )
    vae.training_step(
        loader, torch.optim.Adam(vae.parameters(), lr=1e-2), epochs=25, kl_annealing=False
    )
    vae.fit_latent_sampler(loader)
    assert vae.posterior_regime.shape == (n,)
    real = np.log(data[:, :, 0].std(dim=1).numpy()).std()
    synth = np.log(vae.generate(2000, sampler=sampler)[:, :, 0].std(dim=1).numpy()).std()
    assert abs(synth / real - 1.0) < 0.15


def test_regime_conditioning_state_round_trip():
    """Stored regimes and the joint (z, r) copula survive a state_dict round trip."""
    kwargs = dict(input_dim=2, hidden_dim=8, latent_dim=3, seq_length=10, num_layers=1)
    vae = VAECopula(regime_driver=0, **kwargs)
    loader = torch.utils.data.DataLoader(torch.randn(40, 10, 2), batch_size=16)
    vae.fit_latent_sampler(loader)
    assert vae.copula_mean.shape == (4,)
    other = VAECopula(regime_driver=0, **kwargs)
    other.load_state_dict(vae.state_dict())
    assert torch.equal(other.posterior_regime, vae.posterior_regime)
    assert other.generate(5).shape == (5, 10, 2)
    with pytest.raises(ValueError):
        VAECopula(regime_driver=2, **kwargs)


def test_cross_feature_noise_calibration_reaches_true_coupling():
    """Volume noise = 0.6 * standardized |return shock| + noise; a short run under-learns it."""
    rng = np.random.default_rng(3)
    n, t = 512, 20
    r = rng.standard_normal((n, t))
    h = (np.abs(r) - np.sqrt(2 / np.pi)) / np.sqrt(1 - 2 / np.pi)
    v = 0.6 * h + 0.8 * rng.standard_normal((n, t))
    data = torch.tensor(np.stack([r, v], axis=-1), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=True)
    torch.manual_seed(0)
    vae = VAECopula(
        input_dim=2,
        hidden_dim=8,
        latent_dim=2,
        seq_length=t,
        num_layers=1,
        ar_noise=False,
        correlated_noise=True,
        magnitude_driver=0,
    )
    vae.training_step(loader, torch.optim.Adam(vae.parameters(), lr=1e-3), epochs=2)
    before = vae.decoder.magnitude_coupling()[1].item()
    rho_before = vae.decoder.noise_rho().clone()
    vae.calibrate_cross_feature_noise(loader, steps=200)
    after = vae.decoder.magnitude_coupling()[1].item()
    assert before < 0.4 and abs(after - 0.6) < 0.08
    assert torch.equal(vae.decoder.noise_rho(), rho_before)
    assert all(p.requires_grad for p in vae.parameters())
    assert (
        VAECopula(
            input_dim=2, hidden_dim=8, latent_dim=2, seq_length=t, num_layers=1
        ).calibrate_cross_feature_noise(loader)
        is None
    )


def test_power_features_change_of_variables():
    """Reconstruction NLL of x = NLL of the Box-Cox y minus log|dy/dx|; exact inverse."""
    torch.manual_seed(8)
    lam = 0.2
    vae = VAECopula(
        input_dim=2,
        hidden_dim=8,
        latent_dim=2,
        seq_length=6,
        num_layers=1,
        power_features=[[1, -0.5, 0.1, lam]],
    ).eval()
    x = torch.randn(4, 6, 2)
    x[..., 1] = torch.rand(4, 6) * 2.0 - 0.5
    shifted = x[..., 1] + 0.5 + 0.1
    y = vae.to_model_space(x)
    assert torch.allclose(y[..., 1], (shifted**lam - 1) / lam)
    assert torch.allclose(y[..., 0], x[..., 0])
    assert torch.allclose(vae.from_model_space(y), x, atol=1e-5)
    _, recon, _ = vae.negative_elbo(x)
    mu, _ = vae.encoder(y)
    expected = vae.decoder.nll(y, mu) - (lam - 1) * torch.log(shifted).sum() / x.numel()
    assert recon.item() == pytest.approx(expected.item(), rel=1e-5)
    log_vae = VAECopula(
        input_dim=2,
        hidden_dim=8,
        latent_dim=2,
        seq_length=6,
        num_layers=1,
        power_features=[[1, -0.5, 0.1, 0.0]],
    )
    assert torch.allclose(log_vae.to_model_space(x)[..., 1], torch.log(shifted))


def test_power_features_keep_generated_wicks_positive_and_skewed():
    """Exponential 'wicks' scaled by a per-step volatility: few zeros, right skew, sane tails."""
    from scipy.stats import skew

    from synfin.models.factory import power_feature_params

    rng = np.random.default_rng(9)
    n, t = 512, 20
    vol = np.exp(rng.normal(0, 0.3, (n, t)))
    wick = rng.exponential(1.0, (n, t)) * vol
    data = np.stack([rng.standard_normal((n, t)) * vol, wick], axis=-1)
    mean, sd = data.reshape(-1, 2).mean(0), data.reshape(-1, 2).std(0)
    scaled = torch.tensor((data - mean) / sd, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(scaled, batch_size=64, shuffle=True)
    params = power_feature_params(
        scaled.numpy(), ["LogReturn", "HighRange"], {"center": mean, "scale": sd}
    )
    assert params[0][0] == 1.0 and params[0][1] == pytest.approx(-mean[1] / sd[1])
    assert 0.0 < params[0][3] < 0.6  # maximum-likelihood lambda: close to a log
    params = power_feature_params(
        scaled.numpy(), ["LogReturn", "HighRange"], {"center": mean, "scale": sd}, lam=0.4
    )

    def generated_wicks(power_features):
        torch.manual_seed(0)
        vae = VAECopula(
            input_dim=2,
            hidden_dim=16,
            latent_dim=2,
            seq_length=t,
            num_layers=1,
            noise="student_t",
            power_features=power_features,
        )
        vae.training_step(loader, torch.optim.Adam(vae.parameters(), lr=1e-2), epochs=20)
        vae.fit_latent_sampler(loader)
        return vae.generate(1000).numpy()[..., 1] * sd[1] + mean[1]

    gen, plain = generated_wicks(params), generated_wicks(None)
    assert np.mean(gen < 0) < 0.5 * np.mean(plain < 0)
    assert skew(gen.ravel()) > 1.0
    assert np.median(gen) == pytest.approx(np.median(wick), rel=0.2)
    ratio = np.quantile(gen, 0.999) / np.median(gen)
    assert ratio < 2.0 * np.quantile(wick, 0.999) / np.median(wick)


def test_regime_to_heads_feeds_regime_into_output_heads():
    """With regime_to_heads, the regime reaches the mean and log-variance heads directly."""
    kwargs = dict(input_dim=2, hidden_dim=8, latent_dim=3, seq_length=6, num_layers=1)
    vae = VAECopula(regime_driver=0, regime_to_heads=True, **kwargs)
    assert vae.decoder.head_inputs == 1
    assert vae.decoder.log_var_proj.in_features == 8 + 1
    z = torch.zeros(2, 4)
    z[1, -1] = 1.0  # same latent, different regime
    with torch.no_grad():
        # Cut the regime's paths into the RNN (input and initial state): only the heads see it.
        vae.decoder.rnn.weight_ih_l0.zero_()
        vae.decoder.fc_hidden.weight[:, -1] = 0.0
        mean, log_var = vae.decoder.forward_dist(z)
    w = vae.decoder.log_var_proj.weight[:, -1].detach()
    assert torch.allclose(log_var[1] - log_var[0], w.expand_as(log_var[0]), atol=1e-5)
    assert VAECopula(regime_driver=0, **kwargs).decoder.head_inputs == 0
    assert VAECopula(regime_to_heads=True, **kwargs).decoder.head_inputs == 0


def _grouped_loader(groups, data=None, **kwargs):
    data = torch.randn(len(groups), 10, 2) if data is None else data
    dataset = torch.utils.data.TensorDataset(data, torch.tensor(groups))
    return torch.utils.data.DataLoader(dataset, batch_size=16, **kwargs)


@pytest.mark.parametrize("sampler", ["posterior", "prior"])
def test_generate_from_one_group(sampler):
    """``group`` limits the reused training windows to that ticker's."""
    vae = VAECopula(
        input_dim=2, hidden_dim=8, latent_dim=3, seq_length=10, num_layers=1, regime_driver=0
    )
    groups = [0] * 30 + [1] * 10
    vae.fit_latent_sampler(_grouped_loader(groups))
    vae.posterior_regime = torch.tensor(groups, dtype=torch.float32)
    seen = []
    condition = vae._condition
    vae._condition = lambda z, regime, g: seen.append(regime) or condition(z, regime, g)
    for group in (0, 1):
        assert vae.generate(200, sampler=sampler, group=group).shape == (200, 10, 2)
        assert (seen[-1] == group).all()
    vae.generate(200, sampler=sampler)
    assert set(seen[-1].tolist()) == {0.0, 1.0}
    with pytest.raises(ValueError, match="group 2"):
        vae.generate(5, sampler=sampler, group=2)


def test_groups_round_trip_and_older_state_dict():
    kwargs = dict(input_dim=2, hidden_dim=8, latent_dim=3, seq_length=10, num_layers=1)
    vae = VAECopula(**kwargs)
    vae.fit_latent_sampler(_grouped_loader([0] * 25 + [1] * 15))
    other = VAECopula(**kwargs)
    other.load_state_dict(vae.state_dict())
    assert torch.equal(other.posterior_group, vae.posterior_group)
    # Checkpoints from before multi-ticker training have no posterior_group.
    old = {k: v for k, v in vae.state_dict().items() if k != "posterior_group"}
    fresh = VAECopula(**kwargs)
    fresh.load_state_dict(old)
    assert len(fresh.posterior_group) == 0
    assert fresh.generate(5).shape == (5, 10, 2)


@pytest.mark.parametrize("sampler", ["posterior", "copula", "prior"])
def test_group_conditioning_learns_group_differences(sampler):
    """Two groups with opposite means: samples follow ``group``, even from pooled latents."""
    torch.manual_seed(0)
    groups = [0] * 200 + [1] * 200
    sign = torch.tensor([1.0, -1.0]).repeat_interleave(200)[:, None, None]
    data = 0.3 * torch.randn(400, 10, 2) + sign
    loader = _grouped_loader(groups, data, shuffle=True)
    vae = VAECopula(
        input_dim=2,
        hidden_dim=16,
        latent_dim=3,
        seq_length=10,
        num_layers=1,
        dropout=0.0,
        regime_driver=0,
        regime_to_heads=True,
        correlated_noise=True,
        kl_weight=5.0,
        num_groups=2,
    )
    vae.training_step(
        loader,
        torch.optim.Adam(vae.parameters(), lr=1e-2),
        epochs=20,
        kl_weight=5.0,  # keep the group out of the latent
        kl_annealing=False,
    )
    assert vae.calibrate_cross_feature_noise(loader, steps=5) is not None
    vae.fit_latent_sampler(loader)
    assert vae.generate(300, sampler=sampler, group=0).mean() > 0.7
    assert vae.generate(300, sampler=sampler, group=1).mean() < -0.7
    means = vae.generate(300, sampler=sampler).mean(dim=(1, 2))  # no group: a mix of both
    assert 0.3 < (means > 0).float().mean() < 0.7
    with pytest.raises(ValueError):
        vae.generate(5, sampler=sampler, group=2)


def test_group_conditioning_needs_the_group():
    vae = VAECopula(
        input_dim=2, hidden_dim=8, latent_dim=3, seq_length=10, num_layers=1, num_groups=2
    )
    x = torch.randn(4, 10, 2)
    with pytest.raises(ValueError, match="pass `group`"):
        vae.negative_elbo(x)
    assert vae.negative_elbo(x, group=torch.tensor([0, 1, 1, 0]))[0].isfinite()
    with pytest.raises(RuntimeError, match="No stored groups"):
        vae.generate(5, sampler="prior")


def test_noise_calibration_in_chunks_matches_full_batch():
    """Regression: large ticker pools ran out of GPU memory in one full-batch pass."""
    data = torch.randn(50, 10, 3)
    loader = torch.utils.data.DataLoader(data, batch_size=16)
    results = []
    for chunk_size in (8192, 13):
        torch.manual_seed(0)
        vae = VAECopula(
            input_dim=3,
            hidden_dim=8,
            latent_dim=3,
            seq_length=10,
            num_layers=1,
            regime_driver=0,
            magnitude_driver=0,
            correlated_noise=True,
        )
        nll = vae.calibrate_cross_feature_noise(loader, steps=20, chunk_size=chunk_size)
        results.append((nll, vae.decoder.mix_lower.detach(), vae.decoder.coupling_raw.detach()))
    assert results[0][1].abs().max() > 0
    for full, chunked in zip(*results):
        torch.testing.assert_close(
            torch.as_tensor(chunked), torch.as_tensor(full), atol=1e-4, rtol=1e-4
        )


def _volatility_vae(**kwargs):
    """Untrained VAE with 200 stored windows whose volatility runs from about 0.5 to 2."""
    torch.manual_seed(0)
    vae = VAECopula(input_dim=2, hidden_dim=8, latent_dim=3, seq_length=20, num_layers=1, **kwargs)
    data = torch.linspace(0.5, 2.0, 200)[:, None, None] * torch.randn(200, 20, 2)
    vae.fit_latent_sampler(torch.utils.data.DataLoader(data, batch_size=50))
    return vae


@pytest.mark.parametrize("sampler", ["posterior", "prior"])
def test_generate_at_volatility_hits_each_target(sampler):
    vae = _volatility_vae(regime_driver=0)
    target = torch.linspace(0.8, 1.3, 60)
    x = vae.generate_at_volatility(target, sampler=sampler)
    assert x.shape == (60, 20, 2)
    achieved = x[:, :, 0].std(dim=1, unbiased=False)
    assert (achieved / target - 1).abs().max() < 0.051


def test_generate_at_volatility_reuses_windows_of_similar_volatility():
    """Latents come from the nearest training windows, and only from the chosen group."""
    vae = _volatility_vae(regime_driver=0)
    vae.posterior_group = torch.arange(200) % 2
    vae.posterior_log_var = torch.full_like(vae.posterior_log_var, -50.0)  # z = mu exactly
    vae.posterior_mu = torch.arange(200.0)[:, None].expand(-1, 3).clone()
    seen, condition = [], vae._condition
    vae._condition = lambda z, r, g: seen.append(z[:, 0].round()) or condition(z, r, g)
    vae.generate_at_volatility(torch.full((50,), 1.0), group=1)
    used = torch.cat(seen).long().unique()
    assert (used % 2 == 1).all() and len(used) == vae.MIN_NEAR
    order = torch.argsort((vae.posterior_regime[1::2]).abs())
    nearest = (order[: 2 * vae.MIN_NEAR] * 2 + 1).tolist()
    assert set(used.tolist()) <= set(nearest)


def test_generate_at_volatility_errors():
    vae = _volatility_vae(regime_driver=0)
    with pytest.raises(ValueError, match="can't produce"):
        vae.generate_at_volatility(torch.full((5,), 1e4))
    with pytest.raises(ValueError, match="copula"):
        vae.generate_at_volatility(torch.ones(5), sampler="copula")
    with pytest.raises(ValueError, match="regime_conditioning"):
        _volatility_vae().generate_at_volatility(torch.ones(5))


def _joint_data(n_days=400, t=10, rho=0.8, first_day=(0, 0, 150)):
    """Three tickers whose returns share a common factor; the third starts later."""
    rng = np.random.default_rng(0)
    common = rng.standard_normal((n_days, 1))
    returns = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal((n_days, 3))
    windows, groups, dates = [], [], []
    for k, first in enumerate(first_day):
        for start in range(first, n_days - t + 1):
            x = np.stack([returns[start : start + t, k], rng.standard_normal(t)], axis=1)
            windows.append(x)
            groups.append(k)
            dates.append(start)
    return torch.tensor(np.array(windows), dtype=torch.float32), groups, torch.tensor(dates)


def _joint_vae(**kwargs):
    torch.manual_seed(0)
    windows, groups, dates = _joint_data()
    vae = VAECopula(
        input_dim=2,
        hidden_dim=8,
        latent_dim=3,
        seq_length=10,
        num_layers=1,
        regime_driver=0,
        num_groups=3,
        **kwargs,
    )
    dataset = torch.utils.data.TensorDataset(windows, torch.tensor(groups))
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)
    optimizer = torch.optim.Adam(vae.parameters(), lr=1e-2)
    vae.training_step(loader, optimizer, epochs=8, kl_annealing=False)
    vae.fit_latent_sampler(torch.utils.data.DataLoader(dataset, batch_size=128))
    vae.fit_joint_sampler(windows, dates)
    return vae


@pytest.mark.parametrize("noise", ["gaussian", "student_t"])
def test_innovations_undo_sampling(noise):
    """Decoder.innovations recovers the shocks that Decoder.sample was given."""
    torch.manual_seed(0)
    vae = VAECopula(
        input_dim=3,
        hidden_dim=8,
        latent_dim=4,
        seq_length=12,
        num_layers=1,
        noise=noise,
        garch_noise=True,
        correlated_noise=True,
        magnitude_driver=0,
    ).double()
    with torch.no_grad():
        vae.decoder.mix_lower.normal_(0, 0.5)
        vae.decoder.coupling_raw.normal_(0, 0.5)
        vae.decoder.noise_rho_raw.normal_(0, 0.5)
        z, eps = torch.randn(6, 4).double(), torch.randn(6, 12, 3).double()
        recovered, _ = vae.decoder.innovations(vae.decoder.sample(z, eps=eps), z)
    torch.testing.assert_close(recovered, eps)


def test_generate_joint_reproduces_the_correlation():
    vae = _joint_vae(noise="student_t")
    x = vae.generate_joint(1500, [2, 0])
    assert x.shape == (2, 1500, 10, 2)
    joint = np.corrcoef(x[..., 0].reshape(2, -1).numpy())[0, 1]
    noise = np.corrcoef(x[..., 1].reshape(2, -1).numpy())[0, 1]
    assert 0.65 < joint < 0.9  # 0.8 in the data
    assert abs(noise) < 0.1  # the second feature is independent
    # Each ticker on its own is distributed as without joint generation.
    alone = vae.generate(1500, group=0)[..., 0]
    assert abs(x[1, ..., 0].std() / alone.std() - 1) < 0.05


def test_joint_sampler_uses_shared_dates_only():
    vae = _joint_vae()
    for k in range(3):  # a ticker's own shocks stay independent
        block = vae.joint_corr[:, 2 * k : 2 * k + 2, 2 * k : 2 * k + 2]
        torch.testing.assert_close(block, torch.eye(2).expand_as(block), atol=1e-5, rtol=0)
    assert (vae.joint_index[2, :150] == -1).all() and (vae.joint_index[2, 150:] >= 0).all()
    used, condition = [], vae._condition
    vae._condition = lambda z, r, g: used.append(r) or condition(z, r, g)
    vae.generate_joint(300, [0, 2])
    late = vae.posterior_regime[vae.joint_index[0, 150:]]
    assert torch.isin(used[0], late).all()
    vae.joint_index[0, 150:] = -1
    with pytest.raises(ValueError, match="in common"):
        vae.generate_joint(5, [0, 2])


def test_joint_sampler_state_round_trip():
    vae = _joint_vae()
    kwargs = dict(input_dim=2, hidden_dim=8, latent_dim=3, seq_length=10, num_layers=1)
    other = VAECopula(regime_driver=0, num_groups=3, **kwargs)
    with pytest.raises(ValueError, match="retrain"):
        other.generate_joint(5, [0, 1], sampler="prior")
    other.load_state_dict(vae.state_dict())
    assert torch.equal(other.joint_corr, vae.joint_corr)
    assert other.generate_joint(5, [0, 1]).shape == (2, 5, 10, 2)
    with pytest.raises(ValueError, match="copula"):
        other.generate_joint(5, [0, 1], sampler="copula")
    # Checkpoints from before joint generation lack its buffers.
    old = {k: v for k, v in vae.state_dict().items() if not k.startswith("joint_")}
    VAECopula(regime_driver=0, num_groups=3, **kwargs).load_state_dict(old)


def test_generate_joint_at_volatility():
    """The scaled average over the tickers hits each target; the links stay."""
    vae = _joint_vae()
    scales = torch.tensor([10.0, 30.0])
    seen = vae.joint_training_volatility([0, 2], scales)
    assert len(seen) == (vae.joint_index[2] >= 0).sum()
    target = torch.linspace(float(seen.quantile(0.2)), float(seen.quantile(0.8)), 80)
    x = vae.generate_joint(80, [0, 2], volatility=target, scales=scales)
    assert x.shape == (2, 80, 10, 2)
    achieved = x[..., 0].std(dim=2, unbiased=False)
    average = (scales[:, None] * achieved).mean(dim=0)
    assert (average / target - 1).abs().max() < 0.051
    assert np.corrcoef(x[..., 0].reshape(2, -1).numpy())[0, 1] > 0.6
    with pytest.raises(ValueError, match="can't produce"):
        vae.generate_joint(5, [0, 2], volatility=torch.full((5,), 1e5), scales=scales)
    with pytest.raises(ValueError, match="80 volatilities"):
        vae.generate_joint(5, [0, 2], volatility=target)


def test_joint_calibration_matches_the_real_correlation(monkeypatch):
    """Calibration recovers the returns' correlation even from useless shock estimates."""
    vae = _joint_vae(noise="student_t", correlated_noise=True)
    windows, _, dates = _joint_data()
    noise = lambda y, z: (torch.randn_like(y), torch.zeros_like(y))  # noqa: E731
    monkeypatch.setattr(vae.decoder, "innovations", noise)
    correlation = {}
    for steps in (0, 4):
        vae.fit_joint_sampler(windows, dates, calibration_steps=steps)
        x = vae.generate_joint(1500, [0, 1])[..., 0]
        correlation[steps] = np.corrcoef(x.reshape(2, -1).numpy())[0, 1]
    assert correlation[0] < 0.3
    assert abs(correlation[4] - 0.8) < 0.06


def test_joint_shocks_link_only_the_same_feature():
    corr = _joint_vae(correlated_noise=True).joint_corr
    different = torch.arange(6)[:, None] % 2 != torch.arange(6) % 2
    assert (corr[:, different] == 0).all()
    assert torch.linalg.eigvalsh(corr).min() > 0


def test_joint_stretch_corrects_turbulent_days():
    """The fit finds how far the volatility is compressed on turbulent days, and undoes it."""
    vae = _joint_vae()
    log_var = torch.randn(200_000) * 1.5
    true = log_var + 0.2 * log_var.clamp(min=0)
    squares = torch.exp(true) * torch.randn_like(true).pow(2)
    assert abs(vae._fit_stretch(log_var, squares) - 0.2) < 0.02
    assert abs(vae._fit_stretch(true, squares)) < 0.02  # already right
    assert vae._fit_stretch(-log_var.abs(), squares) == 0.0  # no turbulent day
    assert vae._fit_stretch(log_var, squares * 1e6) == vae.MAX_STRETCH

    # Only turbulent days of the chosen feature change.
    z = vae._condition(torch.randn(500, vae.latent_dim), torch.randn(500), torch.zeros(500).long())
    eps = torch.randn(500, 10, 2)
    with torch.no_grad():
        mean, log_var = vae.decoder.forward_dist(z)
        before = vae.decoder.sample(z, eps=eps) - mean
        after = vae.decoder.sample(z, eps=eps, stretch=torch.tensor([0.2, 0.0])) - mean
    ratio = after / before
    assert torch.allclose(ratio[..., 1], torch.ones(500, 10), atol=1e-3)
    expected = torch.exp(0.1 * log_var[..., 0].clamp(min=0))
    assert (log_var[..., 0] > 0).any() and (log_var[..., 0] < 0).any()
    assert torch.allclose(ratio[..., 0], expected, atol=1e-2)


def test_joint_checkpoint_without_stretch_still_loads():
    """Joint models from before the correction generate as they did, without it."""
    vae = _joint_vae()
    old = {k: v for k, v in vae.state_dict().items() if k != "joint_stretch"}
    other = _joint_vae()
    other.joint_stretch = torch.empty(0)
    other.load_state_dict(old)
    vae.joint_stretch = torch.zeros(2)
    torch.manual_seed(0)
    x = other.generate_joint(20, [0, 1])
    torch.manual_seed(0)
    assert torch.equal(x, vae.generate_joint(20, [0, 1]))
