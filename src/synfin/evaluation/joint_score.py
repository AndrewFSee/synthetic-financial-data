"""Noise-aware score of how several tickers move together.

The other metrics judge one ticker at a time, so tickers generated separately score as well
as tickers that share their crashes. This compares, between real windows of the same days
and jointly generated ones:

* ``return_correlation``: average correlation between two tickers' returns
* ``calm_correlation``: the same in the calmest quarter of windows
* ``turbulent_correlation``: the same in the most turbulent tenth, where it is much higher
* ``pair_pattern``: whether the same pairs are the more correlated ones (1 = as strongly as
  in the real data, 0 = unrelated); needs at least 4 tickers
* ``shared_crash_days``: how often a ticker has one of its worst 5% of days when another
  one does (0.05 if they were unrelated)
* ``volatility_link``: average correlation between two tickers' window volatilities
* ``volume_correlation``: average correlation between two tickers' relative volumes
* ``portfolio_loss``: the worst 1% of days of an equal-weight portfolio, with each ticker
  in units of its real standard deviation

Every gap is judged against its own sampling noise, see
:mod:`synfin.evaluation.stylized_score`. Real data is noisy, so the score isn't 1 even for an
independent sample of the very same market: in simulations that scores 0.76 on average (above
0.5 in 95% of runs), and unlinked tickers 0.0-0.15. A model fitted to the windows it is
compared with, as here, can score higher. The very worst day is reported but not scored: a
single real maximum is too noisy.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from synfin.evaluation.statistical_tests import block_bootstrap_indices
from synfin.evaluation.stylized_score import agreement_terms

CALM, TURBULENT = 0.25, 0.10  # share of the windows
CRASH_DAYS, PORTFOLIO_TAIL = 0.05, 0.01  # share of the days
MIN_RELIABILITY = 0.5  # of the differences between pairs, to score their pattern


def _pairs(matrix: np.ndarray) -> np.ndarray:
    """The entries above the diagonal, one per pair of tickers."""
    return matrix[np.triu_indices(len(matrix), 1)]


def pair_correlations(x: np.ndarray) -> np.ndarray:
    """Correlation of each pair of tickers over all days, for ``x`` of shape (K, N, T)."""
    flat = x.reshape(len(x), -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    flat = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12)
    return _pairs(flat @ flat.T)


def joint_stats(
    returns: np.ndarray,
    volume: Optional[np.ndarray],
    scale: np.ndarray,
    pattern: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray]:
    """The statistics listed in the module docstring.

    Args:
        returns: Return windows, shape (tickers, windows, days); window ``i`` covers the same
            days for every ticker.
        volume: Optional volume windows, same shape.
        scale: Real standard deviation of each ticker's returns.
        pattern: Real correlation of each pair, minus their average.

    Returns:
        The statistics, and the correlation of each pair.
    """
    log_vol = np.log(returns.std(axis=2) + 1e-12)
    market = log_vol.mean(axis=0)
    order = np.argsort(market, kind="stable")
    n = len(order)
    calm = order[: max(1, round(CALM * n))]
    turbulent = order[-max(1, round(TURBULENT * n)) :]
    pairs = pair_correlations(returns)
    out = {
        "return_correlation": float(pairs.mean()),
        "calm_correlation": float(pair_correlations(returns[:, calm]).mean()),
        "turbulent_correlation": float(pair_correlations(returns[:, turbulent]).mean()),
    }
    if len(returns) >= 4:
        # Slope of these correlations on the real ones, both around their average.
        out["pair_pattern"] = float((pairs - pairs.mean()) @ pattern / (pattern @ pattern))
    flat = returns.reshape(len(returns), -1)
    worst = (flat <= np.quantile(flat, CRASH_DAYS, axis=1, keepdims=True)).astype(np.float32)
    out["shared_crash_days"] = float(_pairs(worst @ worst.T).mean() / worst.sum(axis=1).mean())
    out["volatility_link"] = float(pair_correlations(log_vol[:, :, None]).mean())
    if volume is not None:
        out["volume_correlation"] = float(pair_correlations(volume).mean())
    portfolio = (returns / scale[:, None, None]).mean(axis=0)
    out["portfolio_loss"] = float(np.quantile(portfolio, PORTFOLIO_TAIL))
    return out, pairs


def _worst_day(real: np.ndarray, synthetic: np.ndarray, days: int, rng) -> Dict[str, float]:
    """Worst portfolio day, against synthetic histories as long as the real one."""
    lows = synthetic.min(axis=1)
    picks = rng.integers(0, len(lows), size=(1000, max(1, round(days / real.shape[1]))))
    low, mid, high = np.quantile(lows[picks].min(axis=1), [0.05, 0.5, 0.95])
    return {
        "days": int(days),
        "real": float(real.min()),
        "synthetic_median": float(mid),
        "synthetic_p5": float(low),
        "synthetic_p95": float(high),
    }


def joint_agreement(
    real_returns: np.ndarray,
    synthetic_returns: np.ndarray,
    real_volume: Optional[np.ndarray] = None,
    synthetic_volume: Optional[np.ndarray] = None,
    tickers: Optional[Sequence[str]] = None,
    n_boot: int = 100,
    seed: int = 0,
) -> Dict:
    """Noise-aware agreement in [0, 1] on how the tickers move together.

    Args:
        real_returns: Real return windows, shape (tickers, windows, days), time-ordered (may
            overlap). Window ``i`` must cover the same days for every ticker.
        synthetic_returns: Jointly generated return windows, same tickers and days per window.
        real_volume: Optional real volume windows, same shape as ``real_returns``.
        synthetic_volume: Optional synthetic volume windows.
        tickers: Names, for the pairs in the report.
        n_boot: Bootstrap replicates for each standard error.
        seed: Random seed.

    Returns:
        Dict with ``score`` (mean of the terms), ``score_if_separate`` (the same windows with
        each ticker's order shuffled: what tickers generated separately would score),
        ``terms`` (``real``, ``synthetic``, ``se``, ``z`` and ``term`` per statistic),
        ``worst_portfolio_day`` and ``pairs`` (correlations per pair, largest gap first).
    """
    real, synth = np.asarray(real_returns, float), np.asarray(synthetic_returns, float)
    if real.ndim != 3 or real.shape[0] != synth.shape[0] or real.shape[2] != synth.shape[2]:
        raise ValueError(f"Need the same tickers and days: {real.shape} vs {synth.shape}.")
    n_tickers, n_real, n_steps = real.shape
    if n_tickers < 2:
        raise ValueError("Need at least two tickers.")
    if min(n_real, synth.shape[1]) < 20:
        raise ValueError(
            f"Need at least 20 windows, got {n_real} real and {synth.shape[1]} synthetic."
        )
    names: List[str] = list(tickers) if tickers else [str(k) for k in range(n_tickers)]
    rng = np.random.default_rng(seed)
    use_volume = real_volume is not None and synthetic_volume is not None
    rv = np.asarray(real_volume, float) if use_volume else None
    sv = np.asarray(synthetic_volume, float) if use_volume else None
    scale = real.std(axis=(1, 2)) + 1e-12
    real_pairs = pair_correlations(real)
    pattern = real_pairs - real_pairs.mean()

    def stats(x: np.ndarray, v: Optional[np.ndarray], idx=slice(None)):
        return joint_stats(x[:, idx], None if v is None else v[:, idx], scale, pattern)

    def standard_errors(x: np.ndarray, v: Optional[np.ndarray], block: int, size: int = 0):
        """Standard error of each statistic, and the noise variance of the pattern.

        ``size`` is the number of windows per resample, if not all.
        """
        n = x.shape[1]
        draws = [
            stats(x, v, block_bootstrap_indices(n, block, rng)[: size or n]) for _ in range(n_boot)
        ]
        se = {k: float(np.std([d[k] for d, _ in draws], ddof=1)) for k in draws[0][0]}
        pairs = np.array([p for _, p in draws])
        pairs = pairs - pairs.mean(axis=1, keepdims=True)
        return se, float(pairs.var(axis=0, ddof=1).mean())

    # Real windows normally overlap: resample blocks of them. A missing day may break the
    # sequence here and there, so it is enough that most windows continue the one before.
    shifted = np.isclose(real[0, :-1, 1:], real[0, 1:, :-1]).all(axis=1)
    overlap = bool(shifted.mean() > 0.5)
    block = 2 * n_steps if overlap else 1
    n_days = n_real + n_steps - 1 if overlap else n_real * n_steps
    real_stats, _ = stats(real, rv)
    real_se, noise = standard_errors(real, rv, block)
    if "pair_pattern" in real_stats:
        # Part of the differences between the real pairs is noise, which no model can match:
        # a perfect one has this slope instead of 1.
        reliability = 1.0 - noise / float(pattern.var())
        real_stats["pair_pattern"] = reliability
        if reliability < MIN_RELIABILITY:
            del real_stats["pair_pattern"]  # too noisy to tell a good model from a bad one

    def terms(x: np.ndarray, v: Optional[np.ndarray]) -> Dict[str, Dict[str, float]]:
        # A real history without many crises has weaker links, but also hides how much they
        # vary: judging by its own noise alone, a perfect model is often rejected. So also
        # see how much synthetic histories of that length differ, and take the larger noise.
        history, _ = standard_errors(x, v, 1, size=max(2, round(n_days / n_steps)))
        noise_real = {k: max(se, history[k]) for k, se in real_se.items() if k in real_stats}
        return agreement_terms(real_stats, stats(x, v)[0], noise_real, standard_errors(x, v, 1)[0])

    result = terms(synth, sv)
    shuffle = [rng.permutation(synth.shape[1]) for _ in range(n_tickers)]
    apart = np.stack([x[i] for x, i in zip(synth, shuffle)])
    apart_volume = np.stack([v[i] for v, i in zip(sv, shuffle)]) if use_volume else None

    def score(t: Dict[str, Dict[str, float]]) -> float:
        return float(np.mean([v["term"] for v in t.values()]))

    synth_pairs = pair_correlations(synth)
    first, second = np.triu_indices(n_tickers, 1)
    by_gap = np.argsort(-np.abs(synth_pairs - real_pairs))
    return {
        "score": score(result),
        "score_if_separate": score(terms(apart, apart_volume)),
        "terms": result,
        "worst_portfolio_day": _worst_day(
            (real / scale[:, None, None]).mean(axis=0),
            (synth / scale[:, None, None]).mean(axis=0),
            n_days,
            rng,
        ),
        "pairs": [
            {
                "tickers": [names[first[i]], names[second[i]]],
                "real": float(real_pairs[i]),
                "synthetic": float(synth_pairs[i]),
            }
            for i in by_gap
        ],
    }
