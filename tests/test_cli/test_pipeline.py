"""End-to-end: synfin-train -> synfin-generate -> synfin-evaluate on fake OHLCV data."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from synfin.cli import evaluate, generate, train
from synfin.models.factory import MODEL_NAMES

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
