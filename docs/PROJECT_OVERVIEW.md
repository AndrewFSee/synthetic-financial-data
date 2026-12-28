# synfin — Synthetic Financial Data Generation

> A layered walkthrough of this project: **Part 1** is plain-language and works for any
> interviewer; **Part 2** is the technical deep-dive for an ML/quant audience. Read Part 1 to
> understand *what* and *why*; read Part 2 for *how*.

---

# Part 1 — The high-level story

## The problem: why generate *fake* financial data?

Real market data is scarce, sensitive, and biased toward the one history that actually happened.
That creates four concrete pain points this project addresses:

1. **Privacy / sharing.** Banks and funds can't freely share customer or proprietary trading data.
   A good *synthetic* dataset keeps the statistical character of the real data without copying any
   real record. That has to be checked, not assumed, so the evaluation includes a memorization test.
2. **Data augmentation.** Deep models for forecasting, trading, or risk are data-hungry, but we
   only have ~250 trading days a year. Synthetic data expands the training set.
3. **Backtesting & stress testing.** We can generate many *plausible alternative histories* —
   including rare crash-like scenarios — to test a strategy or a risk model against more than the
   single path the market happened to take.
4. **Benchmarking.** Synthetic data with known properties is a controlled test-bed for evaluating
   models.

The hard part is that financial time series have a stubborn statistical fingerprint — the
**"stylized facts"** — that naive models fail to reproduce: returns have **fat tails** (extreme
moves happen far more often than a normal distribution predicts), **volatility clusters** (calm
periods and turbulent periods bunch together), and there's a **leverage effect** (prices tend to
get more volatile after they fall). A generator that gets the averages right but misses these is
useless for risk work.

## What this project does, end to end

```
 Download real OHLCV        Preprocess                    Train a generative model
 (yfinance: AAPL, ...)  ->  return features, scaling, ->  (VAE + Copula / Diffusion-TS /
                            30-day sliding windows         DDPM / TimeGAN)
                                                                      |
                                                                      v
 Evaluate realism           Rebuild valid price bars      Generate synthetic windows
 (stylized facts, TSTR, <-  (High >= Open/Close, etc.) <- (sample from the model)
  discriminator, privacy)
```

The pipeline is fully scripted: `synfin-download`, `synfin-train`, `synfin-generate`,
`synfin-evaluate` (plus `scripts/smoke_test.py` to exercise the whole chain on dummy data).
A model can be trained on one ticker or on several at once.

## The four models, in one paragraph each

- **VAE + Copula** *(recommended default)* — A *variational autoencoder* compresses each 30-day
  window into a short code and learns to rebuild the window from it. Rebuilding only the average path
  would give smooth, unrealistic prices, so the model also learns the *noise* around it: fat-tailed
  shocks, big moves that come in clusters, and features that move together on the same day. It is
  also told how volatile each window is, so calm and crisis periods both appear about as often as in
  real data.

- **Diffusion (DDPM)** — Learn to *denoise*. Start from a real sequence, gradually add random noise
  until it's pure static, and train a network to reverse that process. To generate, start from pure
  noise and run the learned denoiser repeatedly until a realistic sequence emerges. This is the same
  family of method behind modern image generators.

- **Diffusion-TS** — A diffusion model built for time series. It uses a **Transformer** instead of a
  convolutional network, and builds its output from an interpretable **trend + seasonal cycle +
  residual**.

- **TimeGAN** *(baseline only)* — Two neural nets play a game: a *generator* invents fake sequences
  and a *discriminator* tries to spot the fakes. TimeGAN adds an autoencoder and a "supervisor" so
  the fakes also respect the *time order* of the data. On daily returns it partly collapses, so it is
  kept as a reference point.

## How we know it worked

We don't just eyeball charts. The evaluation suite scores synthetic data on:
- **Stylized facts** — does it reproduce fat tails, volatility clustering and the link between volume
  and volatility? Each gap is compared with the noise expected from a sample of that size.
- **Distributional distance** — KS tests per feature, and **MMD** (a kernel measure of how far two
  distributions are).
- **Usefulness (TSTR)** — *Train on Synthetic, Test on Real*: train a classifier purely on synthetic
  data and see how well it does on real data. A small gap means the synthetic data carries the real
  signal.
- **Discrimination** — can a classifier tell real windows from synthetic ones?
- **Privacy** — nearest-neighbour checks that the model *generalized* rather than *memorized* real
  records.

## What we found

- **The VAE and Diffusion-TS give the most realistic data.** Trained in full on Apple, Microsoft and
  JPMorgan, they are level on overall realism. The VAE reproduces the financial patterns best and stays
  further from the real records, so it is the default. Diffusion-TS windows are harder to tell from
  real ones.
- **The plain diffusion model comes third.** Its single windows look very real, but calm and turbulent
  periods don't cluster enough and extreme days are too rare.
- **Usefulness is hard to measure here.** Even a classifier trained on real data barely beats chance on
  the volatility test, so the scores on it are noisy for every model.
- **One model for many stocks helps when a stock has little history.** For recently listed companies
  with under about 300 training windows (SNOW, PLTR, ABNB), a model trained on 30 stocks was more
  realistic than one trained on that stock alone. For stocks with a full ten years of data, a
  separate model is as good or better.
- **Realism and privacy pull against each other.** The 30-stock model's samples sit closer to real
  records. A different sampling method fixes that, but gives milder extremes.

The numbers behind these are in the [README](../README.md).

---

# Part 2 — Technical deep-dive

## Repository architecture

```
src/synfin/
  data/          download (yfinance) -> preprocess (return features, scaling, windowing) -> Dataset
  models/
    vae_copula/  encoder, decoder with the noise model, Gaussian/Student-t copula
    diffusion/   DDPM: UNet1D denoiser, noise schedules, DDPM/DDIM samplers
    diffusion_ts/ Diffusion-TS: transformer backbone, seasonal-trend decomposition, samplers
    timegan/     embedder, recovery, generator, supervisor, discriminator
    factory.py   build models from configs and rebuild them from checkpoints
  training/      Trainer (grad clip, EMA, LR schedules, early stopping, best-val restore), checkpoints
  evaluation/    statistical tests, stylized facts, TSTR, privacy, discriminators, metrics aggregator
  structural_breaks/ labeled structural-break data generator + detector evaluation
  cli/           synfin-download / -train / -generate / -evaluate / -structural-breaks
  constraints/   optional helpers that repair invalid OHLCV bars
  visualization/ candlestick, distributions, correlations, time-series, PCA/t-SNE projections
  utils/         config (YAML merge + `defaults:`), device, logging, seed
configs/         default.yaml + one YAML per model (plus a quick Diffusion-TS run)
scripts/         thin wrappers around synfin.cli, plus smoke_test
tests/           pytest suite per module + end-to-end CLI pipeline test
```

Data convention everywhere: tensors are `(batch, seq_len, features)`, default window = 30 days,
5 stationary features (LogReturn, OpenGap, HighRange, LowRange, LogVolumeRel) that map back to
valid OHLCV bars. Rows are split **chronologically** (train→val→test) *before* the scaler is fit
on training rows only, and each split is windowed separately, so nothing leaks across splits.
Models predict these features, not prices, so rebuilt bars always satisfy High ≥ Open/Close ≥ Low.

## Model 1 — VAE + Copula (recommended default)

A sequence VAE: an LSTM encoder gives `μ, log σ²`, and an LSTM decoder turns the latent `z` into the
parameters of an observation model. It is trained on the ELBO, with the KL weight ramped up over the
first 50 epochs. Most of the design is in the observation model
([decoder.py](../src/synfin/models/vae_copula/decoder.py)), because daily returns are mostly noise
and a mean-only decoder produces smooth, far too calm paths:

- **Mean and variance per step and feature**, with AR(1) noise, so persistent features such as
  relative volume keep their autocorrelation.
- **Student-t shocks with GARCH(1,1) feedback**: fat tails, and large moves that cluster.
- **Correlated shocks**: a learned correlation matrix mixes each day's shocks across features. Without
  it, the return and the overnight gap were uncorrelated in samples (+0.67 in real AAPL data).
- **Magnitude coupling**: the size of the return shock drives the other features' shocks, so big moves
  come with high volume.
- **Regime conditioning**: the decoder also gets each window's log realized volatility, so crash-level
  windows appear at about their real frequency.
- **Box-Cox wicks**: the candle wicks are ≥ 0 and heavily skewed, so they are modeled on a transformed
  scale, with the Jacobian in the likelihood.

The likelihood stays exact, given the regime. After training, the cross-feature noise parameters are
fitted to convergence with the network frozen.

**Sampling.** There are three latent samplers ([vae.py](../src/synfin/models/vae_copula/vae.py)):

| Sampler | How it draws | Trade-off |
|---|---|---|
| `posterior` (default) | Picks a training window and samples its encoder posterior | Most realistic; can sit closer to training data |
| `copula` | Gaussian or Student-t copula fitted to all training latents | Less memorization; loses extremes and clustering |
| `prior` | `z ~ N(0, I)`, with the regime of a training window | Same trade-off as `copula` |

The copula was the model's original sampler, hence the name.

**Choosing the volatility.** `synfin-generate --volatility 40` makes every window's realized volatility
40% a year (within 5%), and `--volatility 20 60` spreads the windows over that range. The decoder gets
the chosen volatility in place of a training window's, with a latent from training windows of similar
volatility, and windows are redrawn until they match. It doesn't work with the `copula` sampler.

## Model 2 — Diffusion / DDPM (Ho et al., NeurIPS 2020)

The forward process adds Gaussian noise on a schedule: `x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε`. By default the
network predicts the **velocity** `v = √ᾱ_t·ε − √(1−ᾱ_t)·x_0` with an MSE loss. The original
noise-prediction target is still available, but recovering `x_0` from it divides by `√ᾱ_t`, which is
near 0 at the last steps and made samples far too dispersed.
- **Backbone**: `UNet1D` over the time axis, GroupNorm + SiLU, residual blocks, sinusoidal timestep
  embedding ([unet.py](../src/synfin/models/diffusion/unet.py)).
- **Schedules**: linear and cosine (Nichol & Dhariwal) with precomputed constants
  ([noise_schedule.py](../src/synfin/models/diffusion/noise_schedule.py)).
- **Sampling**: full **DDPM** reverse chain *and* accelerated **DDIM**
  ([sampler.py](../src/synfin/models/diffusion/sampler.py)).

Trained in full, single windows are hard to tell from real ones, but volatility clustering is less than
half as strong as in real data, tails are thin and returns vary about 18% too little. Average realism on
AAPL, MSFT and JPM is 0.847, the lowest of the three main models.

## Model 3 — Diffusion-TS (Yuan & Qiao, ICLR 2024)

Three differences from the DDPM:

1. **Transformer encoder–decoder backbone** instead of a conv U-Net
   ([transformer_backbone.py](../src/synfin/models/diffusion_ts/transformer_backbone.py)). The
   diffusion timestep is added at every position, and sinusoidal positional encoding handles order.

2. **x0-prediction via seasonal–trend decomposition**
   ([decomposition.py](../src/synfin/models/diffusion_ts/decomposition.py)). The network predicts the
   *clean* signal `x̂_0 = trend + seasonality + residual`, where **trend** is a low-order polynomial in
   time, **seasonality** is a learned bank of Fourier (sin/cos) harmonics, and **residual** is a free
   linear projection.

3. **Timestep-weighted time + frequency objective**:
   `L = w_t · [MSE(x̂_0, x_0) + λ · MSE(FFT(x̂_0), FFT(x_0))]`, the paper's Eqs. 9–10 with the scaling of
   the authors' code, set in [configs/diffusion_ts.yaml](../configs/diffusion_ts.yaml). By Parseval's
   theorem the squared error on the spectrum is proportional to the squared error over time, so the
   weighting `w_t` is what makes the difference.
   **L1 is worse here:** the authors' code uses absolute errors (`loss_type: "l1"`). That teaches the
   network the median of `x_0`, while the sampler needs its mean, and returns come out with about a
   third too little spread.

Sampling reuses the schedule constants but is derived for an **x0-parameterized** model: the DDPM step
uses the closed-form posterior mean of `q(x_{t-1} | x_t, x̂_0)`, and DDIM recovers the implied noise
from `x̂_0` before re-noising ([sampler.py](../src/synfin/models/diffusion_ts/sampler.py)).

Trained in full (500 epochs), it is level with the VAE: average realism on AAPL, MSFT and JPM is 0.891
against 0.882, within the noise. Its stylized facts are weaker, mainly because it links volume to
volatility too strongly. It is slow to train.

## Model 4 — TimeGAN (Yoon et al., NeurIPS 2019)

> **Status: baseline only.** On AAPL returns it produces smooth paths, partially collapses and
> exaggerates the leverage effect (see the README's model comparison).

Five RNN modules operating in a learned latent space: **Embedder** `X→H`, **Recovery** `H→X`,
**Generator** `Z→Ê`, **Supervisor** (predicts the next latent state), **Discriminator** `H→[0,1]`.
Three-phase training:
1. **Autoencoder** — train Embedder+Recovery to reconstruct (`10·√MSE`).
2. **Supervised** — train Supervisor to predict `h_t` from `h_{t-1}` in latent space.
3. **Joint adversarial** — generator minimizes adversarial losses on both the supervised latents
   `Ĥ` and the raw generator output `Ê` (weighted by `gamma`), plus supervised + moment-matching
   losses; the discriminator is trained against both kinds of fakes (with a `loss > 0.15` guard
   to keep it from overpowering G).

## Results on real data

Daily data, 2015–2024, trained in full: averages over AAPL, MSFT and JPM, 3 seeds each and 8 samples per
model. The [README](../README.md) has the full table and the caveats.

| | VAE + Copula | DDPM | Diffusion-TS |
|---|---|---|---|
| Realism score | 0.882 | 0.847 | **0.891** |
| Stylized-facts score | **0.861** | 0.591 | 0.764 |
| Discriminative score (1 = indistinguishable) | 0.901 | **0.981** | 0.964 |
| TSTR component | 0.594 | 0.607 | **0.713** |

The VAE and Diffusion-TS are level on realism (difference 0.009, standard error 0.011). TimeGAN was only
run briefly on AAPL, where it scored 0.456.

No model passes TSTR on AAPL: the average gap is 2 to 3 standard errors for all three.

## Training on several tickers

`synfin-train --tickers A B C` trains one model on the windows of every ticker listed:

- **The split is by date**, shared by all tickers. Splitting each ticker by its own row count could put
  one ticker's training rows in another's test period, and stocks move together.
- **Each ticker is scaled by its own volatility**, with a shared center, so raw 0 maps to the same
  scaled value for all of them. The wick transform needs that.
- **The VAE gets the ticker as an input** to its encoder and decoder, and by default samples only from
  that ticker's training windows. The other models don't know the ticker.
- **The network sees one ticker at a time.** For the VAE, `synfin-generate --joint` ties the tickers
  together afterwards: they share the same training period, and their daily shocks are correlated, separately
  for calm, turbulent and crash days. The correlations are calibrated by simulation until the generated
  returns match the training data. On 25 US stocks the average return correlation is 0.41 (real 0.41;
  0 without it) and 0.67 in the most turbulent windows (real 0.68), and each stock stays as realistic
  on its own. A second correction makes turbulent days as volatile as in the data: the worst day of a
  simulated 7-year history is typically −7.2 (real −7.3, in daily standard deviations of one stock).
  These extremes rest on March 2020 alone. With `--volatility`, the average volatility of the tickers
  is chosen, and correlations rise and fall with it.

VAE, one model per ticker against one model trained on 30 tickers (mean of 3 seeds, 8 samples
per model):

| | Realism, own model | Realism, shared model | Memorization, own | Memorization, shared |
|---|---|---|---|---|
| 3 tickers with 221–281 training windows | 0.840 | **0.907** | 1.4% | 4.0% |
| 2 tickers with about 600 | **0.919** | 0.913 | 1.0% | 4.1% |
| 8 full histories (1,717) | **0.907** | 0.901 | 4.1% | 8.1% |

About 5% is expected without memorization. From about 600 windows up, the shared model
is no more realistic and fits held-out data worse.

## Evaluation methodology (and why each metric matters for finance)

`compute_all_metrics` ([metrics.py](../src/synfin/evaluation/metrics.py)) aggregates:

| Metric | What it checks | Why it matters here |
|---|---|---|
| **KS statistic** (per feature, one timestep per window) | Marginal distribution match | Basic distributional fidelity |
| **MMD²** (RBF, median-heuristic bandwidth) | Joint window distribution distance | Single scalar for overall closeness |
| **TSTR** (next-step volatility task) | Train-on-synthetic / test-on-real AUC gap, in bootstrap standard errors | Shows whether the synthetic data is *useful*, not just close |
| **Privacy** (d1/d2 memorization rate, vs. an unseen real holdout) | Whether samples sit on one specific training record | Guards against copying real records |
| **Discriminative score** | Cross-validated AUC of a real-vs-synthetic classifier on window dynamics | Catches i.i.d. noise with the right moments |
| **Stylized-facts score** (on unscaled returns) | Tails, clustering, regime spread and volume–volatility, each judged against its sampling noise | The financial fingerprint a model must reproduce |

These six components average into `realism_score ∈ [0,1]`. Columns are located by name, and distance
metrics use real-standardized features. The report also includes, outside the score:

- **ACF comparison**, the leverage effect and size-matched extreme moves.
- **Collapse diagnostics** (spread, nearest-record coverage), which separate mode collapse from
  memorization, and a verdict: `ok`, `collapse` or `memorization`.
- **Post-hoc LSTM scores** from the TimeGAN paper (`--rnn-metrics`) and PCA/t-SNE plots
  (`--plot-projections`).

All of this judges one ticker at a time. For jointly generated tickers, `synfin-evaluate --joint`
([joint_score.py](../src/synfin/evaluation/joint_score.py)) scores how they move together: correlations
in calm and turbulent markets, which pairs are linked, shared crash days, volatility, volume and
portfolio losses. The 30-ticker VAE scores 0.93 on 25 US stocks; the same windows without links, 0.04.

## Structural-break datasets

`synfin.structural_breaks` is a separate generator for testing change-point detectors. It produces
labeled return series (AR-GARCH with Student-t shocks) whose mean, variance, autocorrelation, tails or
clustering changes at a known point, in the file layouts of the ADIA Lab competitions. The README covers
its calibration and a test with a real competition detector.

## Related work and next steps

Much recent research on this problem uses diffusion models. In this project, though, a VAE with an
explicit financial noise model is level with the best diffusion model and reproduces the stylized facts
better. Work to compare with:

- **Diffusion-TS** (ICLR 2024) — interpretable transformer diffusion with a Fourier objective.
  *Implemented here*, with squared instead of absolute errors. — https://arxiv.org/abs/2403.01742
- **Wavelet-image DDPMs** (Takahashi & Mizuno, 2024) — turn price, volume and spread series into images
  with a wavelet transform, aiming at fat tails, clustering and seasonality. — https://arxiv.org/abs/2410.18897
- **CoFinDiff** (IJCAI 2025) — *controllable* diffusion: condition generation on a target trend or
  volatility. A natural next step for scenario / stress generation. — https://www.ijcai.org/proceedings/2025/1040
- **GBM-noise diffusion** (2025) — inject noise *proportional to price* (geometric Brownian motion)
  so heteroskedasticity is baked into the forward process; sharpens fat tails, clustering, and the
  leverage effect. — https://arxiv.org/pdf/2507.19003
- **Signature / MMD-kernel methods** (Sig-WGAN, Math. Finance 2024) — use the *path signature* as a
  principled feature map for time series, turning the GAN min-max into supervised learning. —
  https://onlinelibrary.wiley.com/doi/abs/10.1111/mafi.12423

**Next steps for this repo:**
- **More controllable generation** (CoFinDiff-style). The VAE's volatility and ticker can be chosen;
  the trend can't yet, and neither can anything in the diffusion models.

## How to run

```bash
pip install -e ".[dev]"                 # CPU-only torch is plenty: --index-url .../whl/cpu
pytest -q                               # unit tests plus the end-to-end CLI pipeline
python scripts/smoke_test.py            # train->generate->evaluate on dummy data

# Real-data path (needs network):
synfin-download --tickers AAPL MSFT --start 2015-01-01 --end 2024-12-31
synfin-train    --model vae_copula --ticker AAPL
synfin-generate --checkpoint checkpoints/vae_copula_AAPL.pt
synfin-evaluate --real-data data/processed/AAPL_windows.npz \
                --synthetic-data data/synthetic/vae_copula_AAPL.npz

# One model for several tickers:
synfin-train    --model vae_copula --tickers AAPL MSFT
synfin-generate --checkpoint checkpoints/vae_copula_AAPL+MSFT.pt
```
