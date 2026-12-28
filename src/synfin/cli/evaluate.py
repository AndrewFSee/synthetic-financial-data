"""Evaluate synthetic windows against real data: ``synfin-evaluate``.

Inputs:
    --real-data       the ``<TICKER>_windows.npz`` bundle written by synfin-train
                      (its train split is the reference, its test split the holdout),
                      or a raw ``.npy`` window array
    --synthetic-data  the ``.npz`` written by synfin-generate, or a ``.npy`` array

Both sides are compared in original feature units (the bundle's windows are
un-scaled with its stored scaler).

``--joint`` scores how several tickers move together instead (see
:mod:`synfin.evaluation.joint_score`), for the files of ``synfin-generate --joint``:

    --real-data       the folder with the run's ``<TICKER>_windows.npz`` bundles
    --synthetic-data  the generated files without their ``_<TICKER>.npz`` ending
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from synfin.data.preprocess import invert_scaling
from synfin.evaluation.joint_score import joint_agreement
from synfin.evaluation.metrics import (
    RETURN_COLUMNS,
    VOLUME_COLUMNS,
    compute_all_metrics,
    find_column,
    save_report,
)
from synfin.utils.config import load_config
from synfin.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate synthetic financial data quality",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--real-data", required=True, help="Window bundle (.npz) or .npy")
    parser.add_argument("--synthetic-data", required=True, help="Generated .npz or .npy")
    parser.add_argument("--config", default="configs/default.yaml", help="Uses `evaluation:`")
    parser.add_argument("--output", default=None, help="Default: evaluation.output_dir")
    parser.add_argument("--feature-names", nargs="+", default=None, help="For .npy inputs")
    parser.add_argument(
        "--joint",
        action="store_true",
        help="Score how the tickers of `synfin-generate --joint` move together: give the "
        "folder of the real bundles, and the synthetic files without _<TICKER>.npz",
    )
    parser.add_argument(
        "--tickers", nargs="+", default=None, help="With --joint (default: all with a file)"
    )
    parser.add_argument("--no-tstr", action="store_true", help="Skip TSTR benchmark")
    parser.add_argument(
        "--rnn-metrics",
        action="store_true",
        help="Also run the TimeGAN paper's post-hoc LSTM discriminative/predictive scores",
    )
    parser.add_argument(
        "--plot-projections", default=None, help="Save PCA/t-SNE projection plot to this path"
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def load_real(path: str) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[List[str]]]:
    """Return (reference windows, holdout windows or None, feature names or None)."""
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p), None, None
    with np.load(p) as z:
        params = {"center": z["scaler_center"], "scale": z["scaler_scale"]}
        train = invert_scaling(z["train"], params)
        test = invert_scaling(z["test"], params) if len(z["test"]) else None
        return train, test, [str(c) for c in z["feature_cols"]]


def load_synthetic(path: str) -> Tuple[np.ndarray, Optional[List[str]]]:
    """Return (synthetic windows, feature names or None)."""
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p), None
    with np.load(p) as z:
        return z["windows"], [str(c) for c in z["feature_names"]]


def load_joint(
    real_dir: str, synthetic_stem: str, tickers: Optional[Sequence[str]] = None
) -> Tuple[List[str], np.ndarray, np.ndarray, List[str]]:
    """Real windows of the same days and jointly generated windows of several tickers.

    Args:
        real_dir: Folder with a ``<TICKER>_windows.npz`` per ticker, from one training run.
        synthetic_stem: Path of the generated files without ``_<TICKER>.npz``.
        tickers: Tickers to use (default: every bundle that has a generated file).

    Returns:
        Tickers, real windows and synthetic windows, both of shape
        (tickers, windows, seq_len, features), and the feature names.
    """
    bundles = {p.name[: -len("_windows.npz")]: p for p in Path(real_dir).glob("*_windows.npz")}
    if not bundles:
        raise ValueError(f"No <TICKER>_windows.npz bundles in {real_dir}.")
    files = {t: Path(f"{synthetic_stem}_{t}.npz") for t in tickers or sorted(bundles)}
    if tickers is None:
        files = {t: p for t, p in files.items() if p.exists()}
    missing = [t for t, p in files.items() if t not in bundles or not p.exists()]
    if missing:
        raise ValueError(f"No bundle or no generated file for {', '.join(missing)}.")
    if len(files) < 2:
        raise ValueError(f"Found {len(files)} files {synthetic_stem}_<TICKER>.npz; need two.")

    real, dates, synthetic, names, runs = {}, {}, {}, {}, set()
    for t, path in files.items():
        real[t], _, names[t] = load_real(str(bundles[t]))
        synthetic[t], synthetic_names = load_synthetic(str(path))
        if synthetic_names != names[t]:
            raise ValueError(
                f"{t}: features {names[t]} in the bundle, {synthetic_names} in {path}."
            )
        with np.load(bundles[t]) as z:
            if "train_dates" not in z:
                raise ValueError(f"{bundles[t]} has no dates; train again to write a new one.")
            dates[t] = z["train_dates"]
        with np.load(path) as z:
            if "joint_tickers" not in z:
                raise ValueError(f"{path} was not generated with --joint, or by an older version.")
            runs.add((tuple(z["joint_tickers"].tolist()), int(z["joint_seed"]), len(z["windows"])))
    if len(runs) > 1:
        raise ValueError(
            f"The files {synthetic_stem}_<TICKER>.npz come from different runs. Generate them "
            "again, or choose those of one run with --tickers."
        )
    if len({tuple(n) for n in names.values()}) > 1:
        raise ValueError("The tickers don't have the same features.")

    shared = None
    for d in dates.values():
        complete = d[d >= 0]
        shared = complete if shared is None else np.intersect1d(shared, complete)
    if len(shared) == 0:
        raise ValueError("These tickers have no training windows of the same days.")
    order = list(files)
    # A ticker's dates are ascending, so its shared windows come out in the same order.
    aligned = [real[t][np.isin(dates[t], shared)] for t in order]
    return order, np.stack(aligned), np.stack([synthetic[t] for t in order]), names[order[0]]


def evaluate_joint(args: argparse.Namespace, output_dir: str) -> None:
    """``--joint``: score how the tickers move together, print and save the report."""
    tickers, real, synthetic, names = load_joint(args.real_data, args.synthetic_data, args.tickers)
    if real.shape[2:] != synthetic.shape[2:]:
        raise ValueError(f"Shape mismatch: real {real.shape} vs synthetic {synthetic.shape}")
    returns, volume = find_column(names, RETURN_COLUMNS), find_column(names, VOLUME_COLUMNS)
    if returns is None:
        raise ValueError(f"--joint needs the feature {RETURN_COLUMNS[0]}, got {names}.")
    logger.info(
        "%d tickers, %d real windows of the same days, %d synthetic",
        len(tickers),
        real.shape[1],
        synthetic.shape[1],
    )
    report = joint_agreement(
        real[..., returns],
        synthetic[..., returns],
        real[..., volume] if volume is not None else None,
        synthetic[..., volume] if volume is not None else None,
        tickers=tickers,
    )
    report = {
        "tickers": tickers,
        "n_real": real.shape[1],
        "n_synthetic": synthetic.shape[1],
    } | report
    save_report(report, output_dir, "joint_evaluation_report.json")

    print("\n" + "=" * 60)
    print(f"  HOW {len(tickers)} TICKERS MOVE TOGETHER")
    print("=" * 60)
    print(f"  Joint score: {report['score']:.3f} / 1.000")
    print(f"    same windows, tickers not linked: {report['score_if_separate']:.3f}")
    print("    an independent sample of the same market: about 0.75 (the real data is noisy;")
    print("    a model fitted to these very windows can score higher)")
    print("  Terms (term, z = gap in standard errors):")
    for name, t in report["terms"].items():
        print(
            f"    {name:22s} {t['term']:.2f}  z={t['z']:+5.1f}  "
            f"(real {t['real']:.3f}, synthetic {t['synthetic']:.3f})"
        )
    day = report["worst_portfolio_day"]
    print(f"  Worst day of an equal-weight portfolio in {day['days']} days (not scored):")
    print(
        f"    real {day['real']:.2f}, synthetic {day['synthetic_median']:.2f} "
        f"[{day['synthetic_p5']:.2f}, {day['synthetic_p95']:.2f}], in units of one ticker's "
        "daily standard deviation"
    )
    print("  Largest gaps in return correlation:")
    for pair in report["pairs"][:3]:
        print(
            f"    {' - '.join(pair['tickers']):14s} real {pair['real']:.2f}, "
            f"synthetic {pair['synthetic']:.2f}"
        )
    print("=" * 60)


def main(argv=None) -> None:
    args = parse_args(argv)
    setup_logging(level=args.log_level)
    eval_cfg = load_config(args.config).get("evaluation", {}) if Path(args.config).exists() else {}
    if args.joint:
        try:
            evaluate_joint(args, args.output or eval_cfg.get("output_dir", "reports"))
        except ValueError as exc:
            logger.error("%s", exc)
            sys.exit(1)
        return

    real, holdout, real_names = load_real(args.real_data)
    synthetic, synth_names = load_synthetic(args.synthetic_data)
    if real_names and synth_names and real_names != synth_names:
        raise ValueError(f"Feature mismatch: real {real_names} vs synthetic {synth_names}")
    if real.shape[1:] != synthetic.shape[1:]:
        raise ValueError(f"Shape mismatch: real {real.shape} vs synthetic {synthetic.shape}")
    names = args.feature_names or real_names or synth_names
    logger.info(
        "Real %s (holdout %s), synthetic %s",
        real.shape,
        None if holdout is None else holdout.shape,
        synthetic.shape,
    )

    report = compute_all_metrics(
        real=real,
        synthetic=synthetic,
        feature_names=names,
        output_dir=args.output or eval_cfg.get("output_dir", "reports"),
        run_tstr=not args.no_tstr,
        real_holdout=holdout,
        ks_alpha=eval_cfg.get("ks_alpha", 0.05),
        mmd_bandwidth=eval_cfg.get("mmd_bandwidth"),
        tstr_task=eval_cfg.get("tstr_task", "volatility"),
        rnn_metrics=args.rnn_metrics,
    )
    if args.plot_projections:
        from synfin.visualization.projections import plot_projections

        plot_projections(real, synthetic, savepath=args.plot_projections)

    print("\n" + "=" * 60)
    print("  EVALUATION REPORT")
    print("=" * 60)
    print(f"  Overall realism score: {report['realism_score']:.3f} / 1.000")
    for k, v in report["realism_components"].items():
        print(f"    {k:14s} {v:.3f}")
    if "stylized_agreement" in report:
        print("  Stylized terms (term, z = gap in standard errors):")
        for name, t in report["stylized_agreement"]["terms"].items():
            print(
                f"    {name:22s} {t['term']:.2f}  z={t['z']:+5.1f}  "
                f"(real {t['real']:.3f}, synthetic {t['synthetic']:.3f})"
            )
    print(f"  MMD^2 (median-heuristic RBF): {report['mmd']:.4f}")
    if "tstr_gap" in report.get("tstr", {}):
        t = report["tstr"]
        print(
            f"  TSTR ({t['task']['name']}): TRTR AUC {t['trtr']['auc']:.3f}  "
            f"TSTR AUC {t['tstr']['auc']:.3f}"
        )
    priv = report["privacy"]
    mi, col = priv["membership_inference"], priv["collapse"]
    print(f"  Privacy verdict: {priv['verdict']}")
    print(
        f"    memorization rate {mi['memorization_rate']:.3f} "
        f"(expected {mi['expected_rate']:.3f} without memorization)"
    )
    print(
        f"    spread vs real {col['dispersion_ratio']:.2f}, nearest-record coverage "
        f"vs holdout {col['coverage_ratio']:.2f} (either < 0.5 = collapse)"
    )
    if "stylized_facts_real" in report:
        r, s = report["stylized_facts_real"], report["stylized_facts_synthetic"]
        print("  Stylized facts (real vs synthetic):")
        print(
            f"    excess kurtosis      {r['fat_tails']['excess_kurtosis']:7.3f}  "
            f"{s['fat_tails']['excess_kurtosis']:7.3f}"
        )
        print(
            f"      trimmed (top 0.1%) {r['fat_tails']['trimmed_excess_kurtosis']:7.3f}  "
            f"{s['fat_tails']['trimmed_excess_kurtosis']:7.3f}"
        )
        print(
            f"      99.9% |r| (sd)     {r['fat_tails']['q999_sd']:7.2f}  "
            f"{s['fat_tails']['q999_sd']:7.2f}"
        )
        em = report["extreme_moves"]
        print(
            f"    largest move, size-matched: synthetic/real {em['max_ratio_median']:.2f} "
            f"[{em['max_ratio_p5']:.2f}, {em['max_ratio_p95']:.2f}], "
            f"P(exceeds real) {em['p_exceed_real_max']:.2f} (calibrated: ~1, ~0.5)"
        )
        print(
            f"    |r| ACF (mean 1-10)  {r['volatility_clustering']['mean_abs_return_acf']:7.3f}  "
            f"{s['volatility_clustering']['mean_abs_return_acf']:7.3f}"
        )
        print(
            f"    leverage corr        {r['leverage_effect']['mean_leverage_corr']:7.3f}  "
            f"{s['leverage_effect']['mean_leverage_corr']:7.3f}"
        )
    if "posthoc_rnn" in report:
        d = report["posthoc_rnn"]["discriminative"]
        print("  Post-hoc LSTM (TimeGAN paper suite):")
        print(
            f"    discriminator accuracy {d['accuracy']:.3f} (0.5 = indistinguishable), "
            f"AUC {d['auc']:.3f}"
        )
        if "predictive" in report["posthoc_rnn"]:
            pr = report["posthoc_rnn"]["predictive"]
            print(
                f"    next-step MAE: TSTR {pr['mae_tstr']:.4f}, TRTR {pr['mae_trtr']:.4f}, "
                f"ratio {pr['ratio']:.3f} (1 = as good as real)"
            )
    print("=" * 60)


if __name__ == "__main__":
    main()
