"""Generate synthetic windows from a checkpoint: ``synfin-generate``.

The model is rebuilt from the checkpoint's stored constructor kwargs, samples
are mapped back to original feature units with the stored scaler, and the
result is written as ``<output-dir>/<model>_<TICKER>.npz`` with keys
``windows`` (N, seq_len, F), ``feature_names`` and, for the ``returns``
feature set, ``ohlcv`` (N, seq_len, 5) rebuilt bars (skipped if ``data.features``
left out a column they need).

A checkpoint trained on several tickers gets one file per ticker,
``<model>_<run>_<TICKER>.npz``, each with ``--num-samples`` windows un-scaled with
that ticker's scaler. The VAE takes the ticker as an input (``model.ticker_conditioning``)
and its default sampler draws only from that ticker's training windows; the other
models don't know tickers, so their files differ only in scale.

``--volatility 40`` (VAE only) makes windows whose realized volatility is 40% a year, and
``--volatility 20 60`` spreads them evenly over that range. By default each window takes
the volatility of a random training window.

``--joint`` (VAE trained on several tickers) makes the tickers move together: window ``i`` of
every file covers the same synthetic days. The files are named
``<model>_<run>_joint_<TICKER>.npz``. With ``--joint``, ``--volatility`` sets the average
volatility of the generated tickers, so calm and volatile stocks keep their differences.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from synfin.data.preprocess import RETURN_FEATURES, invert_scaling, windows_to_ohlcv
from synfin.training.checkpoint import load_checkpoint
from synfin.utils.device import get_device
from synfin.utils.logging import setup_logging
from synfin.utils.seed import seed_everything

logger = logging.getLogger(__name__)

BARS_PER_YEAR = {"1d": 252, "1wk": 52, "1mo": 12}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic financial data from a trained model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="Checkpoint written by synfin-train")
    parser.add_argument("--num-samples", type=int, default=None, help="Default: config value")
    parser.add_argument("--output-dir", default=None, help="Default: config data.synthetic_dir")
    parser.add_argument("--output-name", default=None, help="Default: <model>_<run name>")
    parser.add_argument(
        "--tickers", nargs="+", default=None, help="Default: every ticker the model was trained on"
    )
    parser.add_argument("--sampler", choices=["ddpm", "ddim"], default=None)
    parser.add_argument("--ddim-steps", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None, help="VAE latent temperature")
    parser.add_argument("--no-copula", action="store_true", help="VAE: sample the N(0, I) prior")
    parser.add_argument(
        "--latent-sampler",
        choices=["auto", "posterior", "copula", "prior"],
        default=None,
        help="VAE latent sampler (default: config generation.latent_sampler)",
    )
    parser.add_argument(
        "--volatility",
        type=float,
        nargs="+",
        default=None,
        metavar="PERCENT",
        help="VAE: annualized volatility of the windows in percent, one value or LOW HIGH "
        "(default: as in the training windows); with --joint, the tickers' average",
    )
    parser.add_argument(
        "--joint",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="VAE: make the tickers move together (window i of every file covers the same days)",
    )
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


@torch.no_grad()
def sample_model(
    model,
    name: str,
    n: int,
    seq_length: int,
    gen_cfg: dict,
    device,
    group: Optional[int] = None,
    volatility: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Draw ``n`` scaled windows from a model.

    VAE only: ``group`` is the ticker's index, ``volatility`` each window's scaled volatility.
    """
    if name == "timegan":
        return model.generate(n, seq_length, device)
    if volatility is not None:
        return model.generate_at_volatility(
            volatility,
            device,
            temperature=gen_cfg.get("temperature", 1.0),
            sampler=latent_sampler(gen_cfg),
            group=group,
        )
    if name == "vae_copula":
        return model.generate(
            n,
            device,
            temperature=gen_cfg.get("temperature", 1.0),
            use_copula=gen_cfg.get("use_copula", True),
            sampler=gen_cfg.get("latent_sampler", "auto"),
            group=group,
        )
    if name == "diffusion":
        from synfin.models.diffusion.sampler import sample
    else:
        from synfin.models.diffusion_ts.sampler import sample
    return sample(
        model,
        n,
        seq_length,
        method=gen_cfg.get("sampler", "ddim"),
        ddim_steps=gen_cfg.get("ddim_steps", 50),
        device=device,
    )


def latent_sampler(gen_cfg: dict) -> str:
    """The VAE's latent sampler; the older ``use_copula: false`` means "prior"."""
    return gen_cfg.get("latent_sampler", "auto") if gen_cfg.get("use_copula", True) else "prior"


def percent_per_unit(model, ticker_data: dict, interval: str) -> float:
    """Annualized volatility in percent of a ticker whose scaled returns have volatility 1."""
    if getattr(model, "regime_driver", None) is None:
        raise ValueError("Only a VAE trained with regime_conditioning can take a volatility.")
    if interval not in BARS_PER_YEAR:
        raise ValueError(f"Can't annualize {interval} bars; use one of {list(BARS_PER_YEAR)}.")
    scale = ticker_data["scaler"]["scale"][model.regime_driver]
    return 100 * BARS_PER_YEAR[interval] ** 0.5 * scale


def volatility_targets(percent: Sequence[float], n: int, trained: torch.Tensor) -> torch.Tensor:
    """Volatility of each of ``n`` windows, from one value or (low, high).

    ``trained`` holds the training windows' volatilities, in the same units, and is used to
    tell the user about the range the model has seen.
    """
    low, high = percent[0], percent[-1]
    if len(percent) > 2 or not 0 < low <= high:
        raise ValueError("Give one positive volatility, or a low and a high one.")
    lo, mid, hi = trained.min(), trained.median(), trained.max()
    logger.info("Volatility in training: %.0f%% to %.0f%%, median %.0f%%", lo, hi, mid)
    if low < lo or high > hi:
        logger.warning(
            "A volatility of %g%% is outside the training range (%.0f%% to %.0f%%): the model "
            "has never seen it, so treat these windows with caution.",
            low if low < lo else high,
            lo,
            hi,
        )
    return low + (high - low) * torch.rand(n)


def sample_joint(
    model,
    tickers: Sequence[str],
    trained: Sequence[str],
    n: int,
    gen_cfg: dict,
    device,
    batch_size: int,
    percent: Optional[Sequence[float]] = None,
    scales: Optional[torch.Tensor] = None,
) -> dict:
    """Draw ``n`` scaled windows per ticker that cover the same synthetic days.

    ``percent`` (one value, or low and high) chooses the tickers' average volatility;
    ``scales`` holds each ticker's :func:`percent_per_unit`.
    """
    if len(tickers) < 2 or not hasattr(model, "generate_joint"):
        raise ValueError(
            "--joint needs a VAE trained on several tickers, and at least two of them."
        )
    groups = [trained.index(t) for t in tickers]
    targets = None
    if percent is not None:
        logger.info("Choosing the average volatility of the %d tickers.", len(tickers))
        targets = volatility_targets(percent, n, model.joint_training_volatility(groups, scales))
    chunks = [
        model.generate_joint(
            min(batch_size, n - start),
            groups,
            device,
            temperature=gen_cfg.get("temperature", 1.0),
            sampler=latent_sampler(gen_cfg),
            volatility=None if targets is None else targets[start : start + batch_size],
            scales=scales,
        ).cpu()
        for start in range(0, n, batch_size)
    ]
    windows = torch.cat(chunks, dim=1).numpy()
    if model.regime_driver is not None:
        returns = windows[..., model.regime_driver].reshape(len(tickers), -1)
        between = ~np.eye(len(tickers), dtype=bool)
        average = np.corrcoef(returns)[between].mean()
        logger.info("Average correlation between the tickers' returns: %.2f", average)
    return dict(zip(tickers, windows))


def main(argv=None) -> None:
    args = parse_args(argv)
    setup_logging(level=args.log_level)
    seed_everything(args.seed)
    device = get_device(args.device)

    model, payload = load_checkpoint(args.checkpoint, device=device)
    name, data = payload["model_name"], payload["data"]
    gen_cfg = dict(payload["config"].get("generation", {}))
    overrides = {
        "sampler": args.sampler,
        "ddim_steps": args.ddim_steps,
        "temperature": args.temperature,
        "latent_sampler": args.latent_sampler,
        "volatility": args.volatility,
        "joint": args.joint,
    }
    gen_cfg.update({k: v for k, v in overrides.items() if v is not None})
    if args.no_copula:
        gen_cfg["use_copula"] = False
    num_samples = args.num_samples or gen_cfg.get("num_samples", 1000)
    seq_length = data["seq_length"]
    # Checkpoints from before multi-ticker training keep one scaler at the top level.
    trained = data.get("tickers") or {data.get("ticker", "synthetic"): data}
    tickers = list(dict.fromkeys(args.tickers or trained))
    unknown = [t for t in tickers if t not in trained]
    if unknown:
        logger.error("%s was trained on %s, not %s.", args.checkpoint, list(trained), unknown)
        sys.exit(1)
    logger.info(
        "Loaded %s from %s; generating %d windows for %s",
        name,
        args.checkpoint,
        num_samples,
        ", ".join(tickers),
    )

    data_cfg = payload["config"].get("data", {})
    output_dir = Path(args.output_dir or data_cfg.get("synthetic_dir", "data/synthetic"))
    output_dir.mkdir(parents=True, exist_ok=True)
    joint = gen_cfg.get("joint", False)
    stem = args.output_name or "{}_{}{}".format(
        name, data.get("ticker", "synthetic"), "_joint" if joint else ""
    )
    several = len(trained) > 1
    percent = gen_cfg.get("volatility")
    if isinstance(percent, (int, float)):
        percent = [percent]
    interval = data_cfg.get("interval", "1d")
    joint_windows = {}
    if joint:
        try:
            scales = None
            if percent is not None:
                scales = torch.tensor(
                    [percent_per_unit(model, trained[t], interval) for t in tickers]
                )
            joint_windows = sample_joint(
                model,
                tickers,
                list(trained),
                num_samples,
                gen_cfg,
                device,
                args.batch_size,
                percent,
                scales,
            )
        except ValueError as exc:
            logger.error("%s", exc)
            sys.exit(1)
    for ticker in tickers:
        group = list(trained).index(ticker) if several else None
        chunks = [joint_windows[ticker]] if joint else []
        try:
            targets = None
            if percent is not None and not joint:
                unit = percent_per_unit(model, trained[ticker], interval)
                seen = model.training_volatility(group) * unit
                targets = volatility_targets(percent, num_samples, seen) / unit
            for start in range(0, 0 if joint else num_samples, args.batch_size):
                n = min(args.batch_size, num_samples - start)
                vol = None if targets is None else targets[start : start + n]
                sample = sample_model(model, name, n, seq_length, gen_cfg, device, group, vol)
                chunks.append(sample.cpu().numpy())
        except ValueError as exc:
            logger.error("%s: %s", ticker, exc)
            sys.exit(1)
        out = _to_output(np.concatenate(chunks), trained[ticker], data)
        if joint:  # lets synfin-evaluate --joint notice files of different runs
            out["joint_tickers"] = np.array(tickers)
            out["joint_seed"] = np.array(args.seed)
        path = output_dir / (f"{stem}_{ticker}.npz" if several else f"{stem}.npz")
        np.savez(path, **out)
        logger.info("Saved %s windows to %s", out["windows"].shape, path)


def _to_output(scaled: np.ndarray, ticker_data: dict, data: dict) -> dict:
    """Un-scale windows with one ticker's scaler and rebuild its OHLCV bars if possible."""
    windows = invert_scaling(scaled, ticker_data["scaler"]).astype(np.float32)
    feature_names = list(data["feature_cols"])
    out = {"windows": windows, "feature_names": np.array(feature_names)}
    if data.get("feature_set") == "returns":
        for col in ("HighRange", "LowRange"):
            if col in feature_names:
                i = feature_names.index(col)
                windows[..., i] = np.clip(windows[..., i], 0.0, None)
        missing = [c for c in RETURN_FEATURES if c not in feature_names]
        if missing:
            logger.warning("Not writing 'ohlcv' bars: the model was trained without %s.", missing)
        else:
            out["ohlcv"] = windows_to_ohlcv(
                windows, feature_names, log_volume_base=ticker_data.get("log_volume_base", 0.0)
            ).astype(np.float32)
    return out


if __name__ == "__main__":
    main()
