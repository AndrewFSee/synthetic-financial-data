"""Tests for the score of how tickers move together."""

import numpy as np
import pytest

from synfin.evaluation.joint_score import joint_agreement, pair_correlations

SEQ = 20


def market(days, seed, link=1.0, n_tickers=5):
    """Returns and volumes (tickers, days) driven by one market with calm and wild phases."""
    rng = np.random.default_rng(seed)
    phase = np.repeat(rng.standard_normal(days // 20 + 1), 20)[:days]
    vol = np.exp(0.5 * phase)
    common = vol * rng.standard_normal(days)
    beta = np.linspace(0.3, 1.2, n_tickers)[:, None]
    returns = 0.01 * (link * beta * common + rng.standard_normal((n_tickers, days)))
    volume = link * 0.5 * phase + rng.standard_normal((n_tickers, days))
    return returns, volume


def sliding(x):
    return np.lib.stride_tricks.sliding_window_view(x, SEQ, axis=1).copy()


def separate(x):
    return x.reshape(len(x), -1, SEQ)


@pytest.fixture(scope="module")
def real():
    returns, volume = market(1200, 0)
    return sliding(returns), sliding(volume)


def score(real, returns, volume, **kwargs):
    return joint_agreement(
        real[0], separate(returns), real[1], separate(volume), n_boot=40, **kwargs
    )


def test_same_market_scores_high_and_unlinked_tickers_low(real):
    out = score(real, *market(12000, 1), tickers=list("ABCDE"))
    assert set(out["terms"]) == {
        "return_correlation",
        "calm_correlation",
        "turbulent_correlation",
        "pair_pattern",
        "shared_crash_days",
        "volatility_link",
        "volume_correlation",
        "portfolio_loss",
    }
    assert out["score"] > 0.5
    assert out["score_if_separate"] < 0.2
    unlinked = score(real, *market(12000, 1, link=0.0))
    assert unlinked["score"] < 0.2
    assert abs(unlinked["terms"]["shared_crash_days"]["synthetic"] - 0.05) < 0.01


def test_too_weak_links_score_between(real):
    good, weak = (score(real, *market(12000, 1, link=k))["score"] for k in (1.0, 0.6))
    assert 0.0 < weak < good - 0.2


def test_wrong_pairs_are_noticed(real):
    returns, volume = market(12000, 1)
    out = score(real, returns[::-1], volume[::-1])  # same average links, between other pairs
    assert out["terms"]["pair_pattern"]["synthetic"] < 0
    assert out["terms"]["pair_pattern"]["term"] < 0.3
    assert out["terms"]["volume_correlation"]["term"] > 0.5


def test_report_of_pairs_and_worst_day(real):
    returns, volume = market(12000, 1)
    returns = returns.copy()
    returns[3] = np.random.default_rng(5).normal(0, 0.01, returns.shape[1])  # D goes its own way
    out = score(real, returns, volume, tickers=list("ABCDE"))
    assert out["pairs"][0]["tickers"] == ["D", "E"]
    expected = np.corrcoef(real[0].reshape(5, -1))[3, 4]
    assert out["pairs"][0]["real"] == pytest.approx(expected)
    assert len(out["pairs"]) == 10
    day = out["worst_portfolio_day"]
    assert day["days"] == 1200
    assert day["synthetic_p5"] < day["synthetic_median"] < day["synthetic_p95"] < 0


def test_two_tickers_without_volume(real):
    returns, _ = market(12000, 1)
    out = joint_agreement(real[0][:2], separate(returns[:2]), n_boot=20)
    assert "pair_pattern" not in out["terms"] and "volume_correlation" not in out["terms"]
    assert np.isfinite(out["score"])


def test_rejects_unusable_input(real):
    synthetic = separate(market(12000, 1)[0])
    with pytest.raises(ValueError, match="same tickers"):
        joint_agreement(real[0], synthetic[:3])
    with pytest.raises(ValueError, match="two tickers"):
        joint_agreement(real[0][:1], synthetic[:1])
    with pytest.raises(ValueError, match="20 windows"):
        joint_agreement(real[0], synthetic[:, :5])


def test_pair_correlations_match_numpy():
    x = np.random.default_rng(0).standard_normal((3, 10, 4))
    c = np.corrcoef(x.reshape(3, -1))
    np.testing.assert_allclose(pair_correlations(x), [c[0, 1], c[0, 2], c[1, 2]])
