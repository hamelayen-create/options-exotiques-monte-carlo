import math

import numpy as np
import pytest

from pricing import (
    asian_payoffs_from_gaussians,
    barrier_payoffs_from_gaussians,
    black_scholes_call,
    expectation_arithmetic_average,
    kemna_vorst,
    likelihood_ratio,
    make_rng,
    merton_down_out_call,
    norm_cdf,
    norm_ppf,
)

S0, K, R, SIGMA, T = 100.0, 100.0, 0.05, 0.2, 1.0


def mc_mean(x):
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x))


@pytest.mark.parametrize("p", [1e-6, 0.025, 0.3, 0.5, 0.9, 0.999])
def test_norm_ppf_inverts_norm_cdf(p):
    assert norm_cdf(norm_ppf(p)) == pytest.approx(p, rel=1e-7)


def test_black_scholes_reference_value_and_bounds():
    assert black_scholes_call(S0, K, R, SIGMA, T) == pytest.approx(10.450584, abs=1e-5)
    deep = black_scholes_call(S0, 1.0, R, SIGMA, T)
    assert deep == pytest.approx(S0 - math.exp(-R * T), abs=1e-8)


def test_kemna_vorst_with_one_date_is_black_scholes():
    assert kemna_vorst(S0, K, R, SIGMA, T, 1)["price"] == pytest.approx(
        black_scholes_call(S0, K, R, SIGMA, T), abs=1e-12
    )


def test_monte_carlo_matches_closed_forms_for_asian_options():
    n_dates = 12
    z = make_rng(1).standard_normal((200_000, n_dates))
    call_a, call_g, average = asian_payoffs_from_gaussians(z, S0, K, R, SIGMA, T)
    m, se = mc_mean(call_g)
    assert abs(m - kemna_vorst(S0, K, R, SIGMA, T, n_dates)["price"]) < 4 * se
    m, se = mc_mean(average)
    assert abs(m - expectation_arithmetic_average(S0, R, T, n_dates)) < 4 * se
    # moyenne arithmétique ≥ moyenne géométrique, trajectoire par trajectoire
    assert np.all(call_a >= call_g - 1e-12)


def test_down_and_out_call_limits():
    vanilla = black_scholes_call(S0, K, R, SIGMA, T)
    assert merton_down_out_call(S0, K, R, SIGMA, T, 1e-3)["price"] == pytest.approx(vanilla, abs=1e-10)
    prices = [merton_down_out_call(S0, K, R, SIGMA, T, b)["price"] for b in (60, 80, 90, 95)]
    assert all(np.diff(prices) < 0) and prices[0] < vanilla
    with pytest.raises(ValueError):
        merton_down_out_call(S0, K, R, SIGMA, T, 105)


def test_likelihood_ratio_has_unit_mean():
    z = make_rng(2).standard_normal((400_000, 50))
    m, se = mc_mean(likelihood_ratio(z, 0.4, T / 50))
    assert abs(m - 1) < 4 * se


def test_importance_sampling_is_unbiased_for_the_barrier():
    n_dates, barrier = 50, 85.0
    plain, _ = barrier_payoffs_from_gaussians(
        make_rng(3).standard_normal((200_000, n_dates)), S0, K, R, SIGMA, T, barrier
    )
    shifted, _ = barrier_payoffs_from_gaussians(
        make_rng(4).standard_normal((200_000, n_dates)), S0, K, R, SIGMA, T, barrier, theta=-0.3
    )
    (m1, s1), (m2, s2) = mc_mean(plain), mc_mean(shifted)
    assert abs(m1 - m2) < 4 * math.hypot(s1, s2)
    # surveillance discrète : le prix est au-dessus du prix continu de Merton
    assert m1 > merton_down_out_call(S0, K, R, SIGMA, T, barrier)["price"]
