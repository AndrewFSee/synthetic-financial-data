"""Train a generative model: ``synfin-train`` / ``python scripts/train.py``.

Outputs:
    <processed_dir>/<TICKER>_windows.npz   scaled train/val/test windows + scaler + feature names
    <checkpoint_dir>/<model>_<TICKER>.pt   self-describing checkpoint (synfin.training.checkpoint)

``--tickers AAPL MSFT JPM`` trains one model on several tickers. Its run name is the
tickers joined by "+" (see :func:`run_name`): the checkpoint is
``<model>_AAPL+MSFT+JPM.pt`` and the bundles go to ``<processed_dir>/AAPL+MSFT+JPM/``,
since their scaling and split dates are shared.

For models trained with a validation split the checkpoint holds the weights
with the lowest validation loss (EMA weights when EMA is enabled); TimeGAN has
no validation objective, so it holds the final weights.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from synfin.data.dataset import OHLCVDataset
from synfin.data.download import load_ohlcv
from synfin.data.preprocess import preprocess, preprocess_many
from synfin.models.factory import (
    MODEL_NAMES,
    create_model,
    model_kwargs_from_config,
    power_feature_params,
)
from synfin.training.callbacks import EarlyStopping
from synfin.training.checkpoint import save_checkpoint
from synfin.training.trainer import Trainer, build_scheduler
from synfin.utils.config import load_config
from synfin.utils.device import get_device
from synfin.utils.logging import setup_logging
from synfin.utils.seed import seed_everything

logger = logging.getLogger(__name__)

_INDICATOR_FLAGS = {
    "use_rsi": "rsi",
    "use_macd": "macd",
    "use_bollinger": "bollinger",
    "use_atr": "atr",
}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a generative model for synthetic financial data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument(
        "--config", default=None, help="Model config YAML (default: configs/<model>.yaml)"
    )
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--ticker", default=None, help="Default: first of data.tickers")
    which.add_argument("--tickers", nargs="+", default=None, help="Train one model on all of these")
    parser.add_argument("--checkpoint-dir", default=None, help="Default: training.checkpoint_dir")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def run_name(tickers: Sequence[str]) -> str:
    """Name for files of a run: ``AAPL``, ``AAPL+MSFT``, or a short form for > 5 tickers."""
    if len(tickers) <= 5:
        return "+".join(tickers)
    digest = hashlib.sha256(" ".join(tickers).encode()).hexdigest()[:6]
    return f"{tickers[0]}+{len(tickers) - 1}more-{digest}"


def prepare_data(cfg: Dict[str, Any], tickers: Sequence[str]) -> Dict[str, Any]:
    """Load raw OHLCV, preprocess it and save one window bundle per ticker.

    Returns:
        Dict with ``feature_cols``, ``feature_set`` and ``tickers`` (see
        :func:`~synfin.data.preprocess.preprocess_many`).
    """
    data_cfg = cfg.get("data", {})
    raw_dir = data_cfg.get("raw_dir", "data/raw")
    interval = data_cfg.get("interval", "1d")
    frames = {t: load_ohlcv(t, interval=interval, data_dir=raw_dir) for t in tickers}
    absent = " ".join(t for t, df in frames.items() if df is None)
    if absent:
        raise FileNotFoundError(
            f"No raw data for {absent} in {raw_dir}. "
            f"Run `synfin-download --tickers {absent}` first."
        )
    indicators = [name for flag, name in _INDICATOR_FLAGS.items() if data_cfg.get(flag, False)]
    normalization = data_cfg.get("normalization", "zscore")
    kwargs: Dict[str, Any] = dict(
        window_size=data_cfg.get("window_size", 30),
        feature_cols=data_cfg.get("features"),
        train_ratio=data_cfg.get("train_ratio", 0.7),
        val_ratio=data_cfg.get("val_ratio", 0.15),
        feature_set=data_cfg.get("feature_set", "returns"),
        indicators=indicators,
        volume_window=data_cfg.get("volume_window", 20),
    )
    out_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    if len(tickers) == 1:
        single = preprocess(frames[tickers[0]], normalization=normalization, **kwargs)
        result = {
            "tickers": {tickers[0]: single},
            "feature_cols": single["feature_cols"],
            "feature_set": single["feature_set"],
        }
    else:
        if normalization != "zscore":
            raise ValueError("Training on several tickers needs data.normalization: zscore.")
        result = preprocess_many(frames, **kwargs)
        out_dir = out_dir / run_name(tickers)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ticker, d in result["tickers"].items():
        # Which windows of different tickers cover the same days, for synfin-evaluate --joint.
        dates = {"train_dates": d["train_dates"]} if "train_dates" in d else {}
        out = out_dir / f"{ticker}_windows.npz"
        np.savez(
            out,
            train=d["train"],
            val=d["val"],
            test=d["test"],
            feature_cols=np.array(result["feature_cols"]),
            feature_set=np.array(result["feature_set"]),
            scaler_center=np.array(d["scaler_params"]["center"]),
            scaler_scale=np.array(d["scaler_params"]["scale"]),
            log_volume_base=np.array(d["log_volume_base"]),
            **dates,
        )
        logger.info("Saved window bundle to %s", out)
    return result


def main(argv=None) -> None:
    args = parse_args(argv)
    setup_logging(level=args.log_level)

    cfg = load_config(args.config or f"configs/{args.model}.yaml")
    cfg_model = cfg.get("model", {}).get("name")
    if cfg_model and cfg_model != args.model:
        logger.error("Config is for model %r but --model is %r.", cfg_model, args.model)
        sys.exit(1)
    train_cfg = cfg.get("training", {})
    data_cfg = cfg.get("data", {})
    tickers = args.tickers or [args.ticker or (data_cfg.get("tickers") or ["AAPL"])[0]]
    tickers = list(dict.fromkeys(tickers))  # drop repeats, keep order
    checkpoint_dir = Path(args.checkpoint_dir or train_cfg.get("checkpoint_dir", "checkpoints"))

    seed_everything(train_cfg.get("seed", 42))
    device = get_device(train_cfg.get("device", "auto"))
    logger.info("Using device: %s", device)

    try:
        data = prepare_data(cfg, tickers)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    per_ticker = data["tickers"]
    train_windows = np.concatenate([d["train"] for d in per_ticker.values()])
    val_windows = np.concatenate([d["val"] for d in per_ticker.values()])
    batch_size = train_cfg.get("batch_size", 64)
    num_workers = train_cfg.get("num_workers", 0)
    # Only the VAE uses the ticker; the other models train on plain windows.
    with_groups = args.model == "vae_copula" and len(tickers) > 1

    def dataset(windows: np.ndarray, split: str) -> OHLCVDataset:
        sizes = [len(d[split]) for d in per_ticker.values()]
        return OHLCVDataset(
            windows, groups=np.repeat(np.arange(len(sizes)), sizes) if with_groups else None
        )

    train_loader = DataLoader(
        dataset(train_windows, "train"),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = (
        DataLoader(dataset(val_windows, "val"), batch_size=batch_size, num_workers=num_workers)
        if len(val_windows)
        else None
    )
    seq_length, input_dim = train_windows.shape[1], train_windows.shape[2]
    logger.info(
        "Data: %s, %d train / %d val windows, seq_len=%d, features=%s",
        ", ".join(tickers),
        len(train_windows),
        len(val_windows),
        seq_length,
        data["feature_cols"],
    )

    model_kwargs = model_kwargs_from_config(
        args.model, input_dim, seq_length, cfg.get("model", {}), data["feature_cols"]
    )
    if args.model == "vae_copula" and cfg.get("model", {}).get("wick_transform", False):
        model_kwargs["power_features"] = power_feature_params(
            train_windows,
            data["feature_cols"],
            per_ticker[tickers[0]]["scaler_params"],  # raw 0 is the same scaled value for all
            lam=cfg["model"].get("wick_lambda"),
        )
    if with_groups and cfg.get("model", {}).get("ticker_conditioning", False):
        model_kwargs["num_groups"] = len(tickers)
    model = create_model(args.model, model_kwargs).to(device)
    logger.info("Model: %s (%d parameters)", args.model, sum(p.numel() for p in model.parameters()))

    log_dir = str(Path(train_cfg.get("log_dir", "logs")) / args.model)
    if args.model == "timegan":
        history = _train_timegan(model, train_loader, train_cfg, device)
    elif args.model == "vae_copula":
        history = _train_vae(model, train_loader, val_loader, train_cfg, device, log_dir)
        if with_groups:  # in ticker and date order, to line up the windows of the same days
            ordered = DataLoader(dataset(train_windows, "train"), batch_size=1024)
            model.fit_latent_sampler(ordered, device=device)
            if model.regime_driver is not None:
                dates = np.concatenate([d["train_dates"] for d in per_ticker.values()])
                model.fit_joint_sampler(
                    torch.from_numpy(train_windows), torch.from_numpy(dates), device=device
                )
        else:
            model.fit_latent_sampler(train_loader, device=device)
    else:
        history = _train_diffusion(model, train_loader, val_loader, train_cfg, device, log_dir)

    save_checkpoint(
        checkpoint_dir / f"{args.model}_{run_name(tickers)}.pt",
        model,
        model_name=args.model,
        model_kwargs=model_kwargs,
        config=cfg,
        data={
            "ticker": run_name(tickers),
            "tickers": {
                t: {"scaler": d["scaler_params"], "log_volume_base": d["log_volume_base"]}
                for t, d in per_ticker.items()
            },
            "feature_cols": list(data["feature_cols"]),
            "feature_set": data["feature_set"],
            "seq_length": int(seq_length),
        },
        history=history,
    )
    logger.info("Training complete.")


def _make_trainer(model, optimizer, train_loader, val_loader, cfg, device, log_dir) -> Trainer:
    scheduler, interval = build_scheduler(optimizer, cfg, len(train_loader))
    callbacks = []
    patience = cfg.get("early_stopping_patience")
    if patience and val_loader is not None:
        # min_delta=0: any new best counts, exactly as in the Trainer's best-weights tracking.
        callbacks.append(EarlyStopping(patience=patience, min_delta=0.0))
    return Trainer(
        model,
        optimizer,
        device=device,
        log_dir=log_dir,
        use_tensorboard=cfg.get("use_tensorboard", False),
        grad_clip=cfg.get("gradient_clip"),
        ema_decay=cfg.get("ema_decay"),
        scheduler=scheduler,
        scheduler_interval=interval,
        callbacks=callbacks,
    )


def _train_diffusion(model, train_loader, val_loader, cfg, device, log_dir):
    """Train DiffusionModel / DiffusionTS with the generic Trainer."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 2e-4))
    trainer = _make_trainer(model, optimizer, train_loader, val_loader, cfg, device, log_dir)
    return trainer.train(
        train_loader,
        epochs=cfg.get("epochs", 500),
        val_loader=val_loader,
        log_interval=cfg.get("log_interval", 10),
    )


def _train_vae(model, train_loader, val_loader, cfg, device, log_dir):
    """Train VAE+Copula (ELBO with optional KL annealing), then calibrate its noise."""
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3))
    trainer = _make_trainer(model, optimizer, train_loader, val_loader, cfg, device, log_dir)
    kl_weight = cfg.get("kl_weight", 1.0)
    anneal = cfg.get("kl_annealing", False)
    anneal_epochs = max(1, cfg.get("kl_annealing_epochs", 50))

    def vae_loss_fn(m, batch):
        beta = kl_weight * min(1.0, trainer.epoch / anneal_epochs) if anneal else kl_weight
        if not m.training:
            beta = kl_weight  # validate on the full objective so epochs are comparable
        x, group = batch if isinstance(batch, tuple) else (batch, None)
        return m.negative_elbo(x, kl_weight=beta, group=group)[0]

    history = trainer.train(
        train_loader,
        epochs=cfg.get("epochs", 300),
        val_loader=val_loader,
        loss_fn=vae_loss_fn,
        log_interval=cfg.get("log_interval", 10),
    )
    model.calibrate_cross_feature_noise(
        train_loader, steps=cfg.get("noise_calibration_steps", 0), device=device
    )
    return history


def _train_timegan(model, train_loader, cfg, device):
    """Run TimeGAN's three training phases."""
    clip = cfg.get("gradient_clip")
    ae_opt = torch.optim.Adam(
        list(model.embedder.parameters()) + list(model.recovery.parameters()),
        lr=cfg.get("autoencoder_lr", 1e-3),
    )
    logger.info("Phase 1: Autoencoder training (%d epochs)", cfg.get("autoencoder_epochs", 200))
    ae = model.train_autoencoder(
        train_loader, ae_opt, cfg.get("autoencoder_epochs", 200), device, grad_clip=clip
    )

    sv_opt = torch.optim.Adam(model.supervisor.parameters(), lr=cfg.get("supervisor_lr", 1e-3))
    logger.info("Phase 2: Supervisor training (%d epochs)", cfg.get("supervisor_epochs", 200))
    sv = model.train_supervisor_phase(
        train_loader, sv_opt, cfg.get("supervisor_epochs", 200), device, grad_clip=clip
    )

    g_opt = torch.optim.Adam(
        list(model.generator.parameters()) + list(model.supervisor.parameters()),
        lr=cfg.get("generator_lr", 1e-4),
    )
    d_opt = torch.optim.Adam(model.discriminator.parameters(), lr=cfg.get("discriminator_lr", 1e-4))
    e_opt = torch.optim.Adam(
        list(model.embedder.parameters()) + list(model.recovery.parameters()),
        lr=cfg.get("joint_lr", 1e-4),
    )
    logger.info("Phase 3: Joint training (%d epochs)", cfg.get("joint_epochs", 300))
    joint = model.train_joint(
        train_loader,
        g_opt,
        d_opt,
        e_opt,
        cfg.get("joint_epochs", 300),
        lambda_e=cfg.get("lambda_e", 10.0),
        lambda_s=cfg.get("lambda_s", 10.0),
        gamma=cfg.get("gamma", 1.0),
        device=device,
        grad_clip=clip,
    )
    return {"autoencoder_loss": ae, "supervisor_loss": sv, **joint}


if __name__ == "__main__":
    main()
