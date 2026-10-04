"""Formules fermées et simulation exacte, sans SciPy.

Loi normale : math.erf. Générateur : numpy.random.Generator.
La grille des moyennes et des barrières est t_k = k T / n, k = 1, ..., n
(S_0 n'est pas une date de constatation).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.random import Generator


def norm_cdf(x: float) -> float:
    """Fonction de répartition de la loi normale standard, via math.erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Quantile normal. Approximation d'Acklam, polie par Newton sur norm_cdf."""
    if not 0.0 < p < 1.0:
        raise ValueError("p doit être dans (0, 1)")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        x = num / den
    elif p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        x = -num / den
    else:
        q = p - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        x = num / den
    for _ in range(3):
        pdf = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
        x -= (norm_cdf(x) - p) / pdf
    return x


def black_scholes_call(s0: float, k: float, r: float, sigma: float, t: float) -> float:
    """Call européen de Black–Scholes, coefficients constants."""
    vol = sigma * math.sqrt(t)
    d1 = (math.log(s0 / k) + (r + 0.5 * sigma * sigma) * t) / vol
    d2 = d1 - vol
    return s0 * norm_cdf(d1) - k * math.exp(-r * t) * norm_cdf(d2)


def black_scholes_terms(s0: float, k: float, r: float, sigma: float, t: float) -> dict:
    vol = sigma * math.sqrt(t)
    d1 = (math.log(s0 / k) + (r + 0.5 * sigma * sigma) * t) / vol
    d2 = d1 - vol
    price = s0 * norm_cdf(d1) - k * math.exp(-r * t) * norm_cdf(d2)
    return {"d1": d1, "d2": d2, "price": price, "n_d1": norm_cdf(d1), "n_d2": norm_cdf(d2)}


def expectation_arithmetic_average(s0: float, r: float, t: float, n: int) -> float:
    """Espérance de A_n = n^{-1} sum_{k=1}^n S_{t_k}, t_k = k T / n."""
    ks = np.arange(1, n + 1, dtype=float)
    return float(s0 * np.exp(r * ks * t / n).mean())


def kemna_vorst(s0: float, k: float, r: float, sigma: float, t: float, n: int) -> dict:
    """Call asiatique géométrique discret, S_0 exclu de la moyenne.

    Deux écritures : gaussienne directe, et Black–Scholes de taux et de
    volatilité ajustés. Elles sont identiques ; l'écart sert de contrôle.
    """
    mean_ln = math.log(s0) + (r - 0.5 * sigma * sigma) * t * (n + 1) / (2 * n)
    var_ln = sigma * sigma * t * (n + 1) * (2 * n + 1) / (6 * n * n)
    std_ln = math.sqrt(var_ln)
    d2 = (mean_ln - math.log(k)) / std_ln
    d1 = d2 + std_ln
    eg = math.exp(mean_ln + 0.5 * var_ln)
    price = math.exp(-r * t) * (eg * norm_cdf(d1) - k * norm_cdf(d2))

    sig_adj = sigma * math.sqrt((n + 1) * (2 * n + 1) / (6 * n * n))
    carry = r * (n + 1) / (2 * n) - sigma * sigma * (n * n - 1) / (12 * n * n)
    d1_b = (math.log(s0 / k) + (carry + 0.5 * sig_adj * sig_adj) * t) / (sig_adj * math.sqrt(t))
    d2_b = d1_b - sig_adj * math.sqrt(t)
    price_b = (
        s0 * math.exp((carry - r) * t) * norm_cdf(d1_b)
        - k * math.exp(-r * t) * norm_cdf(d2_b)
    )
    if abs(price - price_b) > 1e-10:
        raise RuntimeError(f"Kemna–Vorst incohérent : {price} contre {price_b}")
    return {
        "price": price,
        "mean_ln": mean_ln,
        "var_ln": var_ln,
        "std_ln": std_ln,
        "d1": d1,
        "d2": d2,
        "sigma_adj": sig_adj,
        "carry": carry,
        "expectation_G": eg,
    }


def merton_down_out_call(
    s0: float, k: float, r: float, sigma: float, t: float, barrier: float
) -> dict:
    """Call down-and-out continu, cas B <= K < et B < S_0, rebate nul.

    V = S_0 (N(d1) - (B/S_0)^{2λ} N(y))
        - K e^{-rT} (N(d2) - (B/S_0)^{2λ-2} N(y - σ√T)).
    """
    if not (0.0 < barrier <= k and barrier < s0):
        raise ValueError("la formule codée suppose 0 < B ≤ K et B < S_0")
    lam = r / (sigma * sigma) + 0.5
    y = (math.log(barrier * barrier / (s0 * k)) + (r + 0.5 * sigma * sigma) * t) / (
        sigma * math.sqrt(t)
    )
    vanilla = black_scholes_terms(s0, k, r, sigma, t)
    ratio = barrier / s0
    image_s = s0 * ratio ** (2.0 * lam) * norm_cdf(y)
    image_k = k * math.exp(-r * t) * ratio ** (2.0 * lam - 2.0) * norm_cdf(y - sigma * math.sqrt(t))
    price = (
        s0 * (vanilla["n_d1"] - ratio ** (2.0 * lam) * norm_cdf(y))
        - k * math.exp(-r * t) * (vanilla["n_d2"] - ratio ** (2.0 * lam - 2.0) * norm_cdf(y - sigma * math.sqrt(t)))
    )
    # Contrôle algébrique : même prix par parité in-out.
    down_in = image_s - image_k
    if abs(price - (vanilla["price"] - down_in)) > 1e-10:
        raise RuntimeError("parité down-in / down-out incohérente")
    return {
        "price": price,
        "lambda": lam,
        "y": y,
        "vanilla": vanilla["price"],
        "d1": vanilla["d1"],
        "d2": vanilla["d2"],
    }


def make_rng(seed: int) -> Generator:
    return np.random.default_rng(seed)


def geometric_brownian_from_gaussians(
    z: np.ndarray, s0: float, r: float, sigma: float, dt: float, theta: float = 0.0
) -> np.ndarray:
    """Trajectoires aux dates t_1, ..., t_m. theta est le drift de Girsanov.

    La récurrence utilise le taux r + θ σ. z contient les gaussiennes du
    brownien simulé, sans le drift θ ajouté.
    """
    drift = r + theta * sigma
    incr = (drift - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z
    log_s = math.log(s0) + np.cumsum(incr, axis=1)
    return np.exp(log_s)


def likelihood_ratio(z: np.ndarray, theta: float, dt: float) -> np.ndarray:
    """L_T = exp(-θ Ŵ_T - θ² T / 2), Ŵ construit sur les gaussiennes simulées."""
    if theta == 0.0:
        return np.ones(z.shape[0], dtype=float)
    w_hat = math.sqrt(dt) * z.sum(axis=1)
    horizon = dt * z.shape[1]
    return np.exp(-theta * w_hat - 0.5 * theta * theta * horizon)


def asian_payoffs_from_gaussians(
    z: np.ndarray, s0: float, k: float, r: float, sigma: float, horizon: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Payoffs actualisés arithmétique et géométrique, et la moyenne A_n."""
    dt = horizon / z.shape[1]
    spots = geometric_brownian_from_gaussians(z, s0, r, sigma, dt, theta=0.0)
    arithmetic = spots.mean(axis=1)
    geometric = np.exp(np.log(spots).mean(axis=1))
    discount = math.exp(-r * horizon)
    call_a = discount * np.maximum(arithmetic - k, 0.0)
    call_g = discount * np.maximum(geometric - k, 0.0)
    return call_a, call_g, arithmetic


def barrier_payoffs_from_gaussians(
    z: np.ndarray,
    s0: float,
    k: float,
    r: float,
    sigma: float,
    horizon: float,
    barrier: float,
    theta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Payoff down-and-out actualisé, et indicatrice de toucher, éventuellement repondérés."""
    dt = horizon / z.shape[1]
    spots = geometric_brownian_from_gaussians(z, s0, r, sigma, dt, theta=theta)
    survived = spots.min(axis=1) > barrier
    discount = math.exp(-r * horizon)
    payoff = discount * np.maximum(spots[:, -1] - k, 0.0) * survived
    touched = (~survived).astype(float)
    if theta != 0.0:
        weight = likelihood_ratio(z, theta, dt)
        payoff = payoff * weight
        touched = touched * weight
    return payoff, touched


def _chunks(n_paths: int, chunk: int):
    start = 0
    while start < n_paths:
        end = min(start + chunk, n_paths)
        yield start, end
        start = end


def sample_asian(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    horizon: float,
    n_dates: int,
    n_paths: int,
    rng: Generator,
    chunk: int = 200_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    call_a = np.empty(n_paths)
    call_g = np.empty(n_paths)
    average = np.empty(n_paths)
    for start, end in _chunks(n_paths, chunk):
        z = rng.standard_normal((end - start, n_dates))
        a, g, avg = asian_payoffs_from_gaussians(z, s0, k, r, sigma, horizon)
        call_a[start:end] = a
        call_g[start:end] = g
        average[start:end] = avg
    return call_a, call_g, average


def sample_barrier(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    horizon: float,
    barrier: float,
    n_dates: int,
    n_paths: int,
    rng: Generator,
    theta: float = 0.0,
    chunk: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    payoff = np.empty(n_paths)
    touched = np.empty(n_paths)
    for start, end in _chunks(n_paths, chunk):
        z = rng.standard_normal((end - start, n_dates))
        x, h = barrier_payoffs_from_gaussians(
            z, s0, k, r, sigma, horizon, barrier, theta=theta
        )
        payoff[start:end] = x
        touched[start:end] = h
    return payoff, touched


def sample_european(
    s0: float,
    k: float,
    r: float,
    sigma: float,
    horizon: float,
    n_paths: int,
    rng: Generator,
) -> np.ndarray:
    z = rng.standard_normal(n_paths)
    st = s0 * np.exp((r - 0.5 * sigma * sigma) * horizon + sigma * math.sqrt(horizon) * z)
    return math.exp(-r * horizon) * np.maximum(st - k, 0.0)


def summarize(samples: np.ndarray, alpha: float = 0.05) -> dict:
    """Moyenne, variance empirique sans biais, demi-largeur asymptotique."""
    values = np.asarray(samples, dtype=float)
    n = int(values.size)
    if n < 2:
        raise ValueError("au moins deux répliques")
    mean = float(values.mean())
    var = float(values.var(ddof=1))
    std = math.sqrt(var)
    z = norm_ppf(1.0 - alpha / 2.0)
    half = z * std / math.sqrt(n)
    return {
        "n_terms": n,
        "mean": mean,
        "var": var,
        "std": std,
        "half": half,
        "low": mean - half,
        "high": mean + half,
        "z": z,
        "var_mean": var / n,
    }


def apply_control(target: np.ndarray, control: np.ndarray, control_mean: float) -> dict:
    """Y = X - β (C - μ), β estimé sur le même échantillon (moyennes empiriques)."""
    x_centered = target - target.mean()
    c_centered = control - control.mean()
    denom = float(np.dot(c_centered, c_centered))
    if denom <= 0.0:
        raise RuntimeError("variance empirique du contrôle nulle")
    beta = float(np.dot(x_centered, c_centered) / denom)
    corrected = target - beta * (control - control_mean)
    var_x = float(np.dot(x_centered, x_centered) / (target.size - 1))
    var_c = float(np.dot(c_centered, c_centered) / (control.size - 1))
    cov = float(np.dot(x_centered, c_centered) / (target.size - 1))
    rho = cov / math.sqrt(var_x * var_c)
    out = summarize(corrected)
    out["beta"] = beta
    out["rho"] = rho
    out["variance_factor_predicted"] = 1.0 / (1.0 - rho * rho) if abs(rho) < 1.0 else math.inf
    return out


def antithetic_pairs(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    if positive.shape != negative.shape:
        raise ValueError("les deux branches antithétiques n'ont pas la même taille")
    return 0.5 * (positive + negative)
