"""End-to-end: synfin-train -> synfin-generate -> synfin-evaluate on fake OHLCV data."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from synfin.cli import evaluate, generate, train
from synfin.models.factory import MODEL_NAMES
from synfin.training.checkpoint import load_checkpoint

MODEL_OVERRIDES = {
    "timegan": {
        "model": {"hidden_dim": 8, "num_layers": 1},
        "training": {"autoencoder_epochs": 1, "supervisor_epochs": 1, "joint_epochs": 1},
    },
    "diffusion": {
        "model": {
            "num_timesteps": 20,
            "unet": {"hidden_dims": [8, 16, 8], "time_embed_dim": 8, "num_res_blocks": 1},
        },
        "training": {"epochs": 2, "lr_scheduler": "cosine", "warmup_steps": 2, "ema_decay": 0.99},
        "generation": {"ddim_steps": 5},
    },
    "diffusion_ts": {
        "model": {
            "num_timesteps": 20,
            "d_model": 8,
            "n_heads": 2,
            "n_layers": 1,
            "dim_feedforward": 16,
            "time_embed_dim": 8,
        },
        "training": {"epochs": 2, "gradient_clip": 1.0},
        "generation": {"ddim_steps": 5},
    },
    "vae_copula": {
        "model": {"hidden_dim": 8, "latent_dim": 4, "num_layers": 1},
        "training": {"epochs": 2, "kl_annealing": True, "kl_annealing_epochs": 2},
    },
}


def _write_config(tmp_path, model, tickers=("FAKE",), **data):
    """Write fake raw data and a small config for ``model``; returns the config path."""
    raw = tmp_path / "raw"
    raw.mkdir()
    for seed, ticker in enumerate(tickers):
        _fake_ohlcv(seed=seed).to_parquet(raw / f"{ticker}_1d.parquet")
    cfg = {
        "data": {
            "tickers": list(tickers),
            "raw_dir": str(raw),
            "processed_dir": str(tmp_path / "processed"),
            "window_size": 16,
            **data,
        },
        "training": {
            "seed": 0,
            "device": "cpu",
            "batch_size": 32,
            "checkpoint_dir": str(tmp_path / "ckpt"),
            "log_dir": str(tmp_path / "logs"),
            "use_tensorboard": False,
        },
        "evaluation": {"output_dir": str(tmp_path / "reports")},
    }
    for section, values in MODEL_OVERRIDES[model].items():
        cfg.setdefault(section, {}).update(values)
    (tmp_path / "default.yaml").write_text(
        yaml.safe_dump(yaml.safe_load(open("configs/default.yaml")))
    )
    cfg["defaults"] = ["default"]
    config_path = tmp_path / f"{model}.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    return config_path


def _fake_ohlcv(n: int = 420, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01))
    open_ = close * np.exp(rng.standard_normal(n) * 0.003)
    high = np.maximum(open_, close) * np.exp(np.abs(rng.standard_normal(n)) * 0.005)
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.standard_normal(n)) * 0.005)
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.date_range("2020-01-01", periods=n, freq="B", name="Date")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=idx
    )


def test_train_rejects_mismatched_config():
    """configs/timegan.yaml declares model.name: timegan, so --model diffusion is refused."""
    with pytest.raises(SystemExit):
        train.main(["--model", "diffusion", "--config", "configs/timegan.yaml"])


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_train_generate_evaluate(model, tmp_path):
    config_path = _write_config(tmp_path, model)

    train.main(["--model", model, "--config", str(config_path)])
    ckpt = tmp_path / "ckpt" / f"{model}_FAKE.pt"
    bundle = tmp_path / "processed" / "FAKE_windows.npz"
    assert ckpt.exists() and bundle.exists()

    out_dir = tmp_path / "synthetic"
    generate.main(["--checkpoint", str(ckpt), "--num-samples", "60", "--output-dir", str(out_dir)])
    synth_path = out_dir / f"{model}_FAKE.npz"
    with np.load(synth_path) as z:
        windows, names, ohlcv = z["windows"], list(z["feature_names"]), z["ohlcv"]
    assert windows.shape == (60, 16, 5)
    assert names[0] == "LogReturn"
    assert ohlcv.shape == (60, 16, 5)
    assert (ohlcv[..., 2] <= ohlcv[..., 1]).all()  # Low <= High

    report_dir = tmp_path / "reports" / model
    evaluate.main(
        [
            "--real-data",
            str(bundle),
            "--synthetic-data",
            str(synth_path),
            "--config",
            str(config_path),
            "--output",
            str(report_dir),
        ]
    )
    report = json.loads((report_dir / "evaluation_report.json").read_text())
    assert 0.0 <= report["realism_score"] <= 1.0
    assert "stylized_facts_synthetic" in report
    # Barely-trained generators may emit one-class TSTR labels; then TSTR scores 0.
    assert "auc" in report["tstr"]["trtr"]
    assert "tstr" in report["realism_components"]


def test_feature_subset_trains_and_generates(tmp_path):
    """Regression: generation crashed rebuilding OHLCV bars from a data.features subset."""
    config = _write_config(tmp_path, "vae_copula", features=["LogReturn", "LogVolumeRel"])
    train.main(["--model", "vae_copula", "--config", str(config)])
    ckpt = tmp_path / "ckpt" / "vae_copula_FAKE.pt"
    generate.main(["--checkpoint", str(ckpt), "--num-samples", "10", "--output-dir", str(tmp_path)])
    with np.load(tmp_path / "vae_copula_FAKE.npz") as z:
        assert z["windows"].shape == (10, 16, 2)
        assert "ohlcv" not in z.files


def test_train_rejects_misspelled_feature(tmp_path):
    config = _write_config(tmp_path, "vae_copula", features=["LogReturn", "LogVolRel"])
    with pytest.raises(SystemExit):
        train.main(["--model", "vae_copula", "--config", str(config)])


def test_each_ticker_keeps_its_own_checkpoint(tmp_path):
    """Regression: training a second ticker overwrote the first one's checkpoint."""
    config = _write_config(tmp_path, "vae_copula", tickers=("AAA", "BBB"))
    for ticker in ("AAA", "BBB"):
        train.main(["--model", "vae_copula", "--config", str(config), "--ticker", ticker])
    for ticker in ("AAA", "BBB"):
        payload = torch.load(tmp_path / "ckpt" / f"vae_copula_{ticker}.pt", weights_only=True)
        assert payload["data"]["ticker"] == ticker


@pytest.mark.parametrize("patience,expected_epochs", [(2, 3), (None, 6)])
def test_early_stopping_patience_setting(tmp_path, patience, expected_epochs):
    """With a zero learning rate nothing improves after epoch 1, so patience decides the length."""
    config = _write_config(tmp_path, "diffusion")
    cfg = yaml.safe_load(config.read_text())
    cfg["training"].update(epochs=6, lr=0.0, ema_decay=None, early_stopping_patience=patience)
    config.write_text(yaml.safe_dump(cfg))
    train.main(["--model", "diffusion", "--config", str(config)])
    payload = torch.load(tmp_path / "ckpt" / "diffusion_FAKE.pt", weights_only=True)
    assert len(payload["history"]["val_loss"]) == expected_epochs


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_train_on_several_tickers(model, tmp_path):
    """One checkpoint for all tickers, then one synthetic file per ticker in its own units."""
    config = _write_config(tmp_path, model, tickers=("AAA", "BBB"))
    raw = tmp_path / "raw" / "BBB_1d.parquet"
    df = pd.read_parquet(raw)
    df["Volume"] *= 1000  # tells the tickers' volume baselines apart
    df.to_parquet(raw)
    train.main(["--model", model, "--config", str(config), "--tickers", "AAA", "BBB", "AAA"])
    ckpt = tmp_path / "ckpt" / f"{model}_AAA+BBB.pt"
    trained = torch.load(ckpt, weights_only=True)["data"]["tickers"]
    assert list(trained) == ["AAA", "BBB"]
    for ticker in trained:
        with np.load(tmp_path / "processed" / "AAA+BBB" / f"{ticker}_windows.npz") as z:
            assert z["scaler_scale"].tolist() == trained[ticker]["scaler"]["scale"]
    assert not (tmp_path / "processed" / "AAA_windows.npz").exists()

    out = tmp_path / "all"
    generate.main(["--checkpoint", str(ckpt), "--num-samples", "20", "--output-dir", str(out)])
    volume = {}
    for ticker in trained:
        with np.load(out / f"{model}_AAA+BBB_{ticker}.npz") as z:
            assert z["windows"].shape == (20, 16, 5)
            volume[ticker] = np.median(z["ohlcv"][..., 4])
    assert volume["BBB"] > 50 * volume["AAA"]

    out = tmp_path / "one"
    argv = ["--checkpoint", str(ckpt), "--num-samples", "5", "--output-dir", str(out)]
    generate.main(argv + ["--tickers", "BBB"])
    assert [p.name for p in out.iterdir()] == [f"{model}_AAA+BBB_BBB.npz"]
    with pytest.raises(SystemExit):
        generate.main(argv + ["--tickers", "CCC"])


def test_vae_groups_follow_the_ticker_order(tmp_path):
    """Stored windows are labelled with the ticker they came from, and re-encode the same."""
    config = _write_config(tmp_path, "vae_copula", tickers=("AAA", "BBB"))
    cfg = yaml.safe_load(config.read_text())
    cfg["model"]["ticker_conditioning"] = True
    config.write_text(yaml.safe_dump(cfg))
    train.main(["--model", "vae_copula", "--config", str(config), "--tickers", "AAA", "BBB"])
    payload = torch.load(tmp_path / "ckpt" / "vae_copula_AAA+BBB.pt", weights_only=True)
    state = payload["model_state_dict"]
    assert payload["model_kwargs"]["num_groups"] == 2
    model, _ = load_checkpoint(tmp_path / "ckpt" / "vae_copula_AAA+BBB.pt")
    for i, ticker in enumerate(("AAA", "BBB")):
        with np.load(tmp_path / "processed" / "AAA+BBB" / f"{ticker}_windows.npz") as z:
            windows = torch.tensor(z["train"])
        with torch.no_grad():
            group = torch.full((len(windows),), i)
            mu, _ = model.encode(model.to_model_space(windows), group)
        stored = state["posterior_mu"][state["posterior_group"] == i]
        assert len(stored) == len(mu)  # stored in shuffled order
        exact = "donot_use_mm_for_euclid_dist"
        nearest = torch.cdist(mu, stored, compute_mode=exact).min(dim=1).values
        assert nearest.max() < 1e-3 * mu.std()


def test_generate_from_checkpoint_without_tickers_entry(tmp_path):
    """Checkpoints written before multi-ticker training hold one scaler at the top level."""
    config = _write_config(tmp_path, "vae_copula")
    train.main(["--model", "vae_copula", "--config", str(config)])
    ckpt = tmp_path / "ckpt" / "vae_copula_FAKE.pt"
    payload = torch.load(ckpt, weights_only=True)
    payload["data"].update(payload["data"].pop("tickers")["FAKE"])
    del payload["model_state_dict"]["posterior_group"]
    old = tmp_path / "old.pt"
    torch.save(payload, old)
    files = []
    for name, path in (("new", ckpt), ("old", old)):
        argv = ["--checkpoint", str(path), "--num-samples", "8", "--output-dir", str(tmp_path)]
        generate.main(argv + ["--output-name", name, "--seed", "0"])
        with np.load(tmp_path / f"{name}.npz") as z:
            files.append((z["windows"], z["ohlcv"]))
    np.testing.assert_array_equal(files[0][0], files[1][0])
    np.testing.assert_array_equal(files[0][1], files[1][1])


def test_generate_with_chosen_volatility(tmp_path):
    """--volatility is annualized percent in each ticker's own units, whatever its scaling."""
    config = _write_config(tmp_path, "vae_copula", tickers=("AAA", "BBB"))
    raw = tmp_path / "raw" / "BBB_1d.parquet"
    df = pd.read_parquet(raw)
    df[["Open", "High", "Low", "Close"]] **= 1.2  # 1.2x the volatility of AAA
    df.to_parquet(raw)
    cfg = yaml.safe_load(config.read_text())
    cfg["model"].update(regime_conditioning=True, ticker_conditioning=True)
    config.write_text(yaml.safe_dump(cfg))
    train.main(["--model", "vae_copula", "--config", str(config), "--tickers", "AAA", "BBB"])
    ckpt = tmp_path / "ckpt" / "vae_copula_AAA+BBB.pt"

    def run(name, *args):
        argv = ["--checkpoint", str(ckpt), "--num-samples", "30", "--output-dir", str(tmp_path)]
        generate.main(argv + ["--output-name", name, "--batch-size", "20", *args])
        out = []
        for ticker in ("AAA", "BBB"):
            with np.load(tmp_path / f"{name}_{ticker}.npz") as z:
                out.append(z["windows"][..., 0].std(axis=1) * np.sqrt(252) * 100)
        return out

    for vol in run("one", "--volatility", "17"):
        assert vol.shape == (30,)
        np.testing.assert_allclose(vol, 17, rtol=0.051)
    for vol in run("range", "--volatility", "14", "20"):
        assert 13 < vol.min() < 15.5 and 18.5 < vol.max() < 21.1
    bad = (["20", "14"], ["0"], ["14", "17", "20"], ["17", "--latent-sampler", "copula"])
    for args in bad + (["100000"],):
        with pytest.raises(SystemExit):
            run("bad", "--volatility", *args)
    assert not list(tmp_path.glob("bad*"))


def test_generate_jointly(tmp_path):
    """With --joint, window i of every ticker's file covers the same days."""
    config = _write_config(tmp_path, "vae_copula", tickers=("AAA", "BBB"))
    a = pd.read_parquet(tmp_path / "raw" / "AAA_1d.parquet")
    b = pd.read_parquet(tmp_path / "raw" / "BBB_1d.parquet")
    prices = ["Open", "High", "Low", "Close"]
    ratio = (a["Close"] ** 0.8).to_numpy()[:, None]
    b[prices] = b[prices].to_numpy() ** 0.6 * ratio  # BBB now follows AAA
    b.to_parquet(tmp_path / "raw" / "BBB_1d.parquet")
    cfg = yaml.safe_load(config.read_text())
    cfg["model"].update(regime_conditioning=True, ticker_conditioning=True)
    config.write_text(yaml.safe_dump(cfg))
    train.main(["--model", "vae_copula", "--config", str(config), "--tickers", "AAA", "BBB"])
    ckpt = str(tmp_path / "ckpt" / "vae_copula_AAA+BBB.pt")

    def correlation(stem, *args):
        out = ["--output-dir", str(tmp_path), "--num-samples", "250", "--batch-size", "100"]
        generate.main(["--checkpoint", ckpt, *out, *args])
        returns = []
        for ticker in ("AAA", "BBB"):
            with np.load(tmp_path / f"{stem}_{ticker}.npz") as z:
                assert z["windows"].shape == (250, 16, 5)
                returns.append(z["windows"][..., 0].ravel())
        return np.corrcoef(returns)[0, 1]

    assert abs(correlation("vae_copula_AAA+BBB")) < 0.1
    assert correlation("vae_copula_AAA+BBB_joint", "--joint") > 0.4
    # With --volatility, the average of the two tickers' volatilities is chosen.
    name = ["--output-name", "chosen", "--joint"]
    assert correlation("chosen", *name, "--volatility", "15") > 0.4
    volatility = []
    for ticker in ("AAA", "BBB"):
        with np.load(tmp_path / f"chosen_{ticker}.npz") as z:
            volatility.append(z["windows"][..., 0].std(axis=1) * np.sqrt(252) * 100)
    np.testing.assert_allclose(np.mean(volatility, axis=0), 15, rtol=0.051)
    assert np.std(volatility[0] / volatility[1]) > 0.02  # not each ticker at 15%
    base = ["--checkpoint", ckpt, "--output-dir", str(tmp_path / "bad"), "--joint"]
    for args in (["--tickers", "AAA"], ["--volatility", "9999"], ["--latent-sampler", "copula"]):
        with pytest.raises(SystemExit):
            generate.main(base + args)

    # synfin-evaluate --joint scores the linked files.
    report = tmp_path / "reports" / "joint_evaluation_report.json"
    real, stem = str(tmp_path / "processed" / "AAA+BBB"), str(tmp_path / "vae_copula_AAA+BBB")
    score = ["--joint", "--output", str(report.parent), "--real-data", real, "--synthetic-data"]
    evaluate.main(score + [stem + "_joint"])
    result = json.loads(report.read_text())
    assert result["tickers"] == ["AAA", "BBB"] and result["n_synthetic"] == 250
    assert result["score"] > result["score_if_separate"]
    for bad in ([stem], [stem + "_joint", "--tickers", "AAA"], [stem + "_nothing"]):
        with pytest.raises(SystemExit):
            evaluate.main(score + bad)


def test_joint_evaluation_lines_up_the_days(tmp_path):
    """Real windows of the same dates are paired, whatever each ticker is missing."""
    days = np.arange(60)
    windows = np.lib.stride_tricks.sliding_window_view(days, 5).astype(np.float32)
    dates = {"AAA": windows[:, 0].astype(int), "BBB": windows[10:, 0].astype(int)}
    dates["AAA"][20:24] = -1  # a gap in AAA's data; BBB starts 10 days later

    def write(ticker, seed=1, joint=("AAA", "BBB"), **extra):
        start = 10 if ticker == "BBB" else 0
        bundle = dict(train=windows[start:, :, None], test=np.empty((0, 5, 1)))
        bundle.update(scaler_center=[0.0], scaler_scale=[1.0], feature_cols=["LogReturn"])
        np.savez(tmp_path / f"{ticker}_windows.npz", **bundle, **extra)
        made = dict(windows=np.zeros((30, 5, 1)), feature_names=["LogReturn"])
        np.savez(tmp_path / f"x_{ticker}.npz", **made, joint_tickers=list(joint), joint_seed=seed)

    for ticker in dates:
        write(ticker, train_dates=dates[ticker])
    tickers, real, synthetic, names = evaluate.load_joint(str(tmp_path), str(tmp_path / "x"))
    assert tickers == ["AAA", "BBB"] and names == ["LogReturn"]
    np.testing.assert_array_equal(real[0], real[1])
    np.testing.assert_array_equal(real[0, :, 0, 0], [*range(10, 20), *range(24, 56)])
    assert synthetic.shape == (2, 30, 5, 1)

    write("BBB", seed=2, train_dates=dates["BBB"])
    with pytest.raises(ValueError, match="different runs"):
        evaluate.load_joint(str(tmp_path), str(tmp_path / "x"))
    write("BBB")
    with pytest.raises(ValueError, match="no dates"):
        evaluate.load_joint(str(tmp_path), str(tmp_path / "x"))


def test_volatility_needs_a_vae(tmp_path):
    config = _write_config(tmp_path, "diffusion")
    train.main(["--model", "diffusion", "--config", str(config)])
    argv = ["--checkpoint", str(tmp_path / "ckpt" / "diffusion_FAKE.pt"), "--volatility", "20"]
    with pytest.raises(SystemExit):
        generate.main(argv + ["--output-dir", str(tmp_path / "out")])


def test_several_tickers_need_zscore(tmp_path):
    config = _write_config(tmp_path, "vae_copula", tickers=("A", "B"), normalization="minmax")
    with pytest.raises(SystemExit):
        train.main(["--model", "vae_copula", "--config", str(config), "--tickers", "A", "B"])


def test_run_name():
    assert train.run_name(["AAPL"]) == "AAPL"
    assert train.run_name(["AAPL", "MSFT"]) == "AAPL+MSFT"
    many = list("ABCDEFG")
    assert train.run_name(many).startswith("A+6more-")
    assert train.run_name(many) != train.run_name(many[:-1] + ["H"])
