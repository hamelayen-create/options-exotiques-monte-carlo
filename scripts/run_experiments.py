"""Protocole numérique du mémoire. Tous les chiffres de la partie 4 sortent d'ici.

Graine maître 2026. Les antithétiques et le contrôle asiatique réutilisent le
même tableau de gaussiennes que le naïf. Le pilote de drift a une graine
distincte ; θ est ensuite figé sur un échantillon frais.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pricing import (
    antithetic_pairs,
    apply_control,
    asian_payoffs_from_gaussians,
    barrier_payoffs_from_gaussians,
    black_scholes_call,
    expectation_arithmetic_average,
    kemna_vorst,
    make_rng,
    merton_down_out_call,
    norm_ppf,
    sample_barrier,
    sample_european,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
SCRIPT = Path(__file__).resolve().parent

MASTER = 2026
S0 = 100.0
K = 100.0
R = 0.05
SIGMA = 0.20
HORIZON = 1.0
N_ASIAN = 12
BARRIERS = (80.0, 60.0)
SIZES = (10**3, 10**4, 10**5, 10**6)
N_MAX = SIZES[-1]
ALPHA = 0.05
PILOT_SIZE = 10**4
# Grille initiale, une dizaine de valeurs. Étendre si le minimum est au bord.
THETA_GRID = np.linspace(-1.5, 1.5, 11)
MONITOR_DATES = (12, 52, 252)
TIMING_REPEATS = 7
TIMING_SIZES = (10**5, 10**6)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def variance_ratio(reference: dict, method: dict) -> float:
    """Rapport des variances des moyennes, à nombre d'évaluations du payoff égal."""
    return reference["var_mean"] / method["var_mean"]


def relative_efficiency(reference: dict, method: dict, time_ref: float, time_method: float) -> float:
    return (reference["var_mean"] * time_ref) / (method["var_mean"] * time_method)


def pack_estimator(stats: dict, reference: dict | None = None, elapsed: float | None = None, time_ref: float | None = None) -> dict:
    out = {
        "n_terms": stats["n_terms"],
        "mean": stats["mean"],
        "std": stats["std"],
        "var": stats["var"],
        "half": stats["half"],
        "low": stats["low"],
        "high": stats["high"],
        "var_mean": stats["var_mean"],
    }
    for key in ("beta", "rho", "variance_factor_predicted", "touch"):
        if key in stats:
            out[key] = stats[key]
    if reference is not None:
        out["variance_ratio_vs_naive"] = variance_ratio(reference, stats)
    if elapsed is not None:
        out["time_median_s"] = elapsed
    if reference is not None and elapsed is not None and time_ref is not None:
        out["efficiency_vs_naive"] = relative_efficiency(reference, stats, time_ref, elapsed)
    return out


def time_median(fn, repeats: int = TIMING_REPEATS) -> float:
    fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


def asian_statistics(z: np.ndarray, mu_g: float) -> dict:
    """Naïf, antithétiques, contrôle, et les deux combinés, sur un même tableau z."""
    call_a, call_g, average = asian_payoffs_from_gaussians(z, S0, K, R, SIGMA, HORIZON)
    naive = summarize(call_a)
    control = apply_control(call_a, call_g, mu_g)
    n_pairs = z.shape[0] // 2
    z_half = z[:n_pairs]
    a_pos, g_pos, _ = asian_payoffs_from_gaussians(z_half, S0, K, R, SIGMA, HORIZON)
    a_neg, g_neg, _ = asian_payoffs_from_gaussians(-z_half, S0, K, R, SIGMA, HORIZON)
    anti = summarize(antithetic_pairs(a_pos, a_neg))
    combined_target = antithetic_pairs(a_pos, a_neg)
    combined_control = antithetic_pairs(g_pos, g_neg)
    both = apply_control(combined_target, combined_control, mu_g)
    geometric = summarize(call_g)
    return {
        "naive": naive,
        "antithetic": anti,
        "control": control,
        "antithetic_control": both,
        "geometric_mc": geometric,
        "mean_A": float(average.mean()),
    }


def barrier_from_z(z: np.ndarray, barrier: float, theta: float) -> dict:
    payoff, touched = barrier_payoffs_from_gaussians(
        z, S0, K, R, SIGMA, HORIZON, barrier, theta=theta
    )
    stats = summarize(payoff)
    stats["touch"] = float(touched.mean())
    return stats


def barrier_statistics(z: np.ndarray, barrier: float, theta: float) -> dict:
    naive = barrier_from_z(z, barrier, theta=0.0)
    n_pairs = z.shape[0] // 2
    pos = barrier_from_z(z[:n_pairs], barrier, theta=0.0)
    neg_pay, neg_touch = barrier_payoffs_from_gaussians(
        -z[:n_pairs], S0, K, R, SIGMA, HORIZON, barrier, theta=0.0
    )
    pos_pay, pos_touch = barrier_payoffs_from_gaussians(
        z[:n_pairs], S0, K, R, SIGMA, HORIZON, barrier, theta=0.0
    )
    anti = summarize(antithetic_pairs(pos_pay, neg_pay))
    anti["touch"] = float(antithetic_pairs(pos_touch, neg_touch).mean())
    importance = barrier_from_z(z, barrier, theta=theta)
    # L'échantillon IS final est tiré à part. Ici z est le flux naïf :
    # on ne s'en sert pas pour l'estimateur IS. Le champ est rempli plus bas.
    del pos
    return {"naive": naive, "antithetic": anti, "importance_placeholder": importance}


def pilot_theta(barrier: float, seed: int) -> dict:
    """Pilote à m = 12. Même tableau de gaussiennes pour tous les θ."""
    return pilot_theta_dates(barrier, N_ASIAN, seed)


def pilot_theta_dates(barrier: float, n_dates: int, seed: int) -> dict:
    """Même tableau de gaussiennes pour tous les θ (variables communes)."""
    grid = [float(x) for x in THETA_GRID]
    rng = make_rng(seed)
    z = rng.standard_normal((PILOT_SIZE, n_dates))
    while True:
        rows = []
        for theta in grid:
            stats = barrier_from_z(z, barrier, theta=theta)
            rows.append(
                {
                    "theta": theta,
                    "var": stats["var"],
                    "mean": stats["mean"],
                    "half": stats["half"],
                    "touch": stats["touch"],
                }
            )
        variances = [row["var"] for row in rows]
        index = int(np.argmin(variances))
        if 0 < index < len(grid) - 1:
            break
        step = grid[1] - grid[0]
        if index == 0:
            extra = [grid[0] - step * (k + 1) for k in range(4)]
            grid = list(reversed(extra)) + grid
        else:
            extra = [grid[-1] + step * (k + 1) for k in range(4)]
            grid = grid + extra
        if len(grid) > 31:
            break
    best = min(rows, key=lambda row: row["var"])
    var_at_zero = next(row["var"] for row in rows if abs(row["theta"]) < 1e-12)
    return {
        "seed": seed,
        "pilot_size": PILOT_SIZE,
        "grid": [row["theta"] for row in rows],
        "curve": rows,
        "theta_star": best["theta"],
        "pilot_var": best["var"],
        "pilot_var_at_zero": var_at_zero,
        "pilot_mean": best["mean"],
    }


def slope_loglog(sizes, halves) -> float:
    log_n = np.log(np.asarray(sizes, dtype=float))
    log_h = np.log(np.asarray(halves, dtype=float))
    slope, _intercept = np.polyfit(log_n, log_h, 1)
    return float(slope)


def draw_asian_z(n_paths: int, n_dates: int, seed: int) -> np.ndarray:
    return make_rng(seed).standard_normal((n_paths, n_dates))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    z_alpha = norm_ppf(1.0 - ALPHA / 2.0)
    bs = black_scholes_call(S0, K, R, SIGMA, HORIZON)
    kv = kemna_vorst(S0, K, R, SIGMA, HORIZON, N_ASIAN)
    mean_a = expectation_arithmetic_average(S0, R, HORIZON, N_ASIAN)
    closed_barriers = {
        str(int(b)): merton_down_out_call(S0, K, R, SIGMA, HORIZON, b) for b in BARRIERS
    }

    print("Formules fermées")
    print("  Black–Scholes", bs)
    print("  Kemna–Vorst", kv["price"], "E[G]", kv["expectation_G"], "var ln", kv["var_ln"])
    print("  E[A]", mean_a)
    for b, info in closed_barriers.items():
        print(f"  Merton B={b}", info["price"], "vanilla", info["vanilla"])

    # --- Asiatique : un seul tableau de gaussiennes, graine maître. ---
    print("Simulation asiatique")
    z_asian = draw_asian_z(N_MAX, N_ASIAN, MASTER)
    asian_by_n = {}
    for n in SIZES:
        asian_by_n[n] = asian_statistics(z_asian[:n], kv["price"])
        row = asian_by_n[n]
        print(
            f"  N={n} naïf {row['naive']['mean']:.6f} ± {row['naive']['half']:.6f}"
            f" | anti {row['antithetic']['mean']:.6f} ± {row['antithetic']['half']:.6f}"
            f" | ctrl {row['control']['mean']:.6f} ± {row['control']['half']:.6f}"
            f" | both {row['antithetic_control']['mean']:.6f} ± {row['antithetic_control']['half']:.6f}"
            f" | ρ {row['control']['rho']:.6f}"
        )

    euro = summarize(sample_european(S0, K, R, SIGMA, HORIZON, N_MAX, make_rng(MASTER + 1)))
    print("  Européen MC", euro["mean"], euro["low"], euro["high"], "cible", bs)

    # --- Barrières m = 12. ---
    print("Simulation barrière")
    pilots = {}
    barrier_z = {}
    barrier_by_n = {b: {} for b in BARRIERS}
    for b in BARRIERS:
        seed_pilot = MASTER + 800 if b == 80.0 else MASTER + 600
        pilots[b] = pilot_theta(b, seed_pilot)
        theta = pilots[b]["theta_star"]
        print(f"  B={b} θ*={theta} pilote var {pilots[b]['pilot_var']:.6f} (à 0 : {pilots[b]['pilot_var_at_zero']:.6f})")
        seed_naive = MASTER + int(b)
        barrier_z[b] = make_rng(seed_naive).standard_normal((N_MAX, N_ASIAN))
        seed_is = seed_pilot + 1
        z_is = make_rng(seed_is).standard_normal((N_MAX, N_ASIAN))
        for n in SIZES:
            z_n = barrier_z[b][:n]
            naive = barrier_from_z(z_n, b, theta=0.0)
            n_pairs = n // 2
            pos_pay, pos_touch = barrier_payoffs_from_gaussians(
                z_n[:n_pairs], S0, K, R, SIGMA, HORIZON, b, theta=0.0
            )
            neg_pay, neg_touch = barrier_payoffs_from_gaussians(
                -z_n[:n_pairs], S0, K, R, SIGMA, HORIZON, b, theta=0.0
            )
            anti = summarize(antithetic_pairs(pos_pay, neg_pay))
            anti["touch"] = float(antithetic_pairs(pos_touch, neg_touch).mean())
            importance = barrier_from_z(z_is[:n], b, theta=theta)
            barrier_by_n[b][n] = {
                "naive": naive,
                "antithetic": anti,
                "importance": importance,
                "theta": theta,
            }
            print(
                f"  B={b} N={n} naïf {naive['mean']:.6f} ± {naive['half']:.6f}"
                f" touch {naive['touch']:.6f}"
                f" | anti {anti['mean']:.6f} ± {anti['half']:.6f}"
                f" | IS {importance['mean']:.6f} ± {importance['half']:.6f}"
            )

    # --- Temps, exécutions autonomes. ---
    print("Chronométrage")
    timings = {"asian": {}, "barrier": {}}

    def time_asian(method: str, n_paths: int, seed: int) -> float:
        def run():
            rng = make_rng(seed)
            if method == "naive":
                z = rng.standard_normal((n_paths, N_ASIAN))
                asian_payoffs_from_gaussians(z, S0, K, R, SIGMA, HORIZON)
            elif method == "antithetic":
                n_pairs = n_paths // 2
                z_half = rng.standard_normal((n_pairs, N_ASIAN))
                asian_payoffs_from_gaussians(z_half, S0, K, R, SIGMA, HORIZON)
                asian_payoffs_from_gaussians(-z_half, S0, K, R, SIGMA, HORIZON)
            elif method == "control":
                z = rng.standard_normal((n_paths, N_ASIAN))
                a, g, _avg = asian_payoffs_from_gaussians(z, S0, K, R, SIGMA, HORIZON)
                apply_control(a, g, kv["price"])
            elif method == "antithetic_control":
                n_pairs = n_paths // 2
                z_half = rng.standard_normal((n_pairs, N_ASIAN))
                a_pos, g_pos, _ = asian_payoffs_from_gaussians(z_half, S0, K, R, SIGMA, HORIZON)
                a_neg, g_neg, _ = asian_payoffs_from_gaussians(-z_half, S0, K, R, SIGMA, HORIZON)
                apply_control(
                    antithetic_pairs(a_pos, a_neg),
                    antithetic_pairs(g_pos, g_neg),
                    kv["price"],
                )
            else:
                raise ValueError(method)

        return time_median(run)

    for n in TIMING_SIZES:
        timings["asian"][n] = {}
        for method in ("naive", "antithetic", "control", "antithetic_control"):
            timings["asian"][n][method] = time_asian(method, n, MASTER)
            print(f"  asiatique {method} N={n} {timings['asian'][n][method]:.6f}s")

    def time_barrier(method: str, barrier: float, theta: float, n_paths: int, seed: int) -> float:
        def run():
            rng = make_rng(seed)
            if method == "antithetic":
                n_pairs = n_paths // 2
                z = rng.standard_normal((n_pairs, N_ASIAN))
                barrier_payoffs_from_gaussians(z, S0, K, R, SIGMA, HORIZON, barrier, theta=0.0)
                barrier_payoffs_from_gaussians(-z, S0, K, R, SIGMA, HORIZON, barrier, theta=0.0)
            else:
                z = rng.standard_normal((n_paths, N_ASIAN))
                used = theta if method == "importance" else 0.0
                barrier_payoffs_from_gaussians(z, S0, K, R, SIGMA, HORIZON, barrier, theta=used)

        return time_median(run)

    for b in BARRIERS:
        timings["barrier"][b] = {}
        theta = pilots[b]["theta_star"]
        for n in TIMING_SIZES:
            timings["barrier"][b][n] = {}
            for method in ("naive", "antithetic", "importance"):
                timings["barrier"][b][n][method] = time_barrier(method, b, theta, n, MASTER + int(b))
                print(f"  barrière B={b} {method} N={n} {timings['barrier'][b][n][method]:.6f}s")

    # --- Biais de surveillance. Méthode la plus précise à N=10^6, m=12, par barrière. ---
    print("Biais de surveillance")
    bias = {}
    for b in BARRIERS:
        at_max = barrier_by_n[b][N_MAX]
        candidates = ("naive", "antithetic", "importance")
        best = min(candidates, key=lambda name: at_max[name]["half"])
        theta = pilots[b]["theta_star"]
        print(f"  B={b} méthode retenue {best}")
        series = []
        for m in MONITOR_DATES:
            if m == N_ASIAN:
                stats = at_max[best]
                source = "echantillon principal"
            else:
                seed = MASTER + 10_000 + m + int(b)
                if best == "importance":
                    # Nouveau pilote sur cette grille, graine distincte, puis θ figé.
                    local = pilot_on_grid(b, m, seed)
                    theta_m = local["theta_star"]
                    payoff, touched = sample_barrier(
                        S0, K, R, SIGMA, HORIZON, b, m, N_MAX, make_rng(seed + 1), theta=theta_m
                    )
                    stats = summarize(payoff)
                    stats["touch"] = float(touched.mean())
                    stats["theta"] = theta_m
                    stats["pilot"] = local
                elif best == "antithetic":
                    rng = make_rng(seed)
                    z = rng.standard_normal((N_MAX // 2, m))
                    pos_pay, pos_touch = barrier_payoffs_from_gaussians(
                        z, S0, K, R, SIGMA, HORIZON, b, theta=0.0
                    )
                    neg_pay, neg_touch = barrier_payoffs_from_gaussians(
                        -z, S0, K, R, SIGMA, HORIZON, b, theta=0.0
                    )
                    stats = summarize(antithetic_pairs(pos_pay, neg_pay))
                    stats["touch"] = float(antithetic_pairs(pos_touch, neg_touch).mean())
                    stats["theta"] = 0.0
                else:
                    payoff, touched = sample_barrier(
                        S0, K, R, SIGMA, HORIZON, b, m, N_MAX, make_rng(seed), theta=0.0
                    )
                    stats = summarize(payoff)
                    stats["touch"] = float(touched.mean())
                    stats["theta"] = 0.0
                source = "grille fine"
            continuous = closed_barriers[str(int(b))]["price"]
            gap = stats["mean"] - continuous
            series.append(
                {
                    "m": m,
                    "method": best,
                    "source": source,
                    "mean": stats["mean"],
                    "half": stats["half"],
                    "low": stats["low"],
                    "high": stats["high"],
                    "touch": stats.get("touch"),
                    "theta": stats.get("theta", theta if best == "importance" else 0.0),
                    "continuous": continuous,
                    "gap": gap,
                    "gap_low": stats["low"] - continuous,
                    "gap_high": stats["high"] - continuous,
                    "covers_continuous": bool(stats["low"] <= continuous <= stats["high"]),
                }
            )
            print(
                f"  B={b} m={m} {stats['mean']:.6f} ± {stats['half']:.6f}"
                f" écart {gap:.6f} recouvre={series[-1]['covers_continuous']}"
            )
        bias[b] = {"method": best, "series": series}

    slopes = {}
    for method in ("naive", "antithetic", "control", "antithetic_control"):
        halves = [asian_by_n[n][method]["half"] for n in SIZES]
        slopes[method] = slope_loglog(SIZES, halves)
    print("Pentes log-log", slopes)

    result = {
        "numpy": np.__version__,
        "master_seed": MASTER,
        "alpha": ALPHA,
        "z": z_alpha,
        "parameters": {
            "S0": S0,
            "K": K,
            "r": R,
            "sigma": SIGMA,
            "T": HORIZON,
            "n_asian": N_ASIAN,
            "barriers": list(BARRIERS),
            "sizes": list(SIZES),
            "pilot_size": PILOT_SIZE,
            "theta_grid_initial": [float(x) for x in THETA_GRID],
            "monitor_dates": list(MONITOR_DATES),
            "timing_repeats": TIMING_REPEATS,
        },
        "closed_forms": {
            "black_scholes": bs,
            "kemna_vorst": kv,
            "expectation_A": mean_a,
            "merton": closed_barriers,
        },
        "european_mc": euro,
        "asian": {str(n): asian_by_n[n] for n in SIZES},
        "slopes": slopes,
        "pilots": {str(int(b)): pilots[b] for b in BARRIERS},
        "barrier": {
            str(int(b)): {str(n): barrier_by_n[b][n] for n in SIZES} for b in BARRIERS
        },
        "timings": {
            "asian": {str(n): timings["asian"][n] for n in TIMING_SIZES},
            "barrier": {
                str(int(b)): {str(n): timings["barrier"][b][n] for n in TIMING_SIZES} for b in BARRIERS
            },
        },
        "bias": {str(int(b)): bias[b] for b in BARRIERS},
    }

    # Efficacités explicites, pour éviter une erreur de transcription.
    efficiencies = {"asian": {}, "barrier": {}}
    for n in TIMING_SIZES:
        ref = asian_by_n[n]["naive"]
        t_ref = timings["asian"][n]["naive"]
        efficiencies["asian"][str(n)] = {}
        for method in ("naive", "antithetic", "control", "antithetic_control"):
            stats = asian_by_n[n][method]
            elapsed = timings["asian"][n][method]
            efficiencies["asian"][str(n)][method] = pack_estimator(stats, ref, elapsed, t_ref)
        for b in BARRIERS:
            ref_b = barrier_by_n[b][n]["naive"]
            t_ref_b = timings["barrier"][b][n]["naive"]
            efficiencies["barrier"].setdefault(str(int(b)), {})[str(n)] = {}
            for method in ("naive", "antithetic", "importance"):
                stats = barrier_by_n[b][n][method]
                elapsed = timings["barrier"][b][n][method]
                efficiencies["barrier"][str(int(b))][str(n)][method] = pack_estimator(
                    stats, ref_b, elapsed, t_ref_b
                )
    result["efficiencies"] = efficiencies

    out_path = SCRIPT / "resultats.json"
    out_path.write_text(json.dumps(_jsonable(result), indent=2), encoding="utf-8")
    print("JSON", out_path)

    plot_all(result)
    print("Figures écrites dans", FIG)


def pilot_on_grid(barrier: float, n_dates: int, seed: int) -> dict:
    """Pilote pour une grille de surveillance éventuellement plus fine."""
    chosen = pilot_theta_dates(barrier, n_dates, seed)
    return {
        "seed": seed,
        "n_dates": n_dates,
        "theta_star": chosen["theta_star"],
        "curve": chosen["curve"],
    }


def plot_all(result: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    sizes = np.array(SIZES, dtype=float)
    methods = [
        ("naive", "Naïf"),
        ("antithetic", "Antithétiques"),
        ("control", "Contrôle géométrique"),
        ("antithetic_control", "Antithétiques + contrôle"),
    ]
    styles = {
        "naive": ("o", "#1f4e79"),
        "antithetic": ("s", "#b85c38"),
        "control": ("D", "#2f6b4f"),
        "antithetic_control": ("^", "#6b3f69"),
    }

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for key, label in methods:
        halves = [result["asian"][str(n)][key]["half"] for n in SIZES]
        marker, color = styles[key]
        ax.plot(sizes, halves, marker=marker, color=color, label=label, linewidth=1.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Nombre d'évaluations du payoff $N$")
    ax.set_ylabel("Demi-largeur à 95 %")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "asiatique-ic-versus-n.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for key, label in methods:
        halves = np.array([result["asian"][str(n)][key]["half"] for n in SIZES])
        marker, color = styles[key]
        ax.plot(sizes, halves, marker=marker, color=color, label=label, linewidth=1.4)
    ref_half = result["asian"]["1000"]["naive"]["half"]
    guide = ref_half * (sizes / sizes[0]) ** (-0.5)
    ax.plot(sizes, guide, linestyle="--", color="black", linewidth=1.0, label=r"pente $-1/2$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Nombre d'évaluations du payoff $N$")
    ax.set_ylabel("Demi-largeur à 95 %")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "asiatique-loglog.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for b, color, marker in ((80, "#1f4e79", "o"), (60, "#b85c38", "s")):
        curve = result["pilots"][str(b)]["curve"]
        thetas = [row["theta"] for row in curve]
        variances = [row["var"] for row in curve]
        ax.plot(thetas, variances, marker=marker, color=color, label=rf"$B={b}$", linewidth=1.4)
        theta_star = result["pilots"][str(b)]["theta_star"]
        var_star = result["pilots"][str(b)]["pilot_var"]
        ax.scatter([theta_star], [var_star], color=color, s=46, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel(r"Drift $\theta$")
    ax.set_ylabel(r"Variance empirique pilote")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "barriere-is-versus-theta.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for b, color, marker in ((80, "#1f4e79", "o"), (60, "#b85c38", "s")):
        series = result["bias"][str(b)]["series"]
        ms = [row["m"] for row in series]
        gaps = [row["gap"] for row in series]
        halves = [row["half"] for row in series]
        ax.errorbar(
            ms,
            gaps,
            yerr=halves,
            marker=marker,
            color=color,
            label=rf"$B={b}$",
            linewidth=1.4,
            capsize=3,
        )
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_xlabel(r"Nombre de dates de surveillance $m$")
    ax.set_ylabel("Prix discret estimé − prix continu")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "barriere-biais-monitoring.pdf")
    plt.close(fig)

    # Efficacité à N = 10^6. Deux panneaux : les facteurs asiatiques
    # et les facteurs de barrière n'ont pas le même ordre de grandeur.
    palette = {
        "naive": "#9aa4b2",
        "antithetic": "#b85c38",
        "control": "#2f6b4f",
        "antithetic_control": "#6b3f69",
        "importance": "#1f4e79",
    }
    order = [
        ("asian", None, "naive", "Naïf"),
        ("asian", None, "antithetic", "Antithétiques"),
        ("asian", None, "control", "Contrôle"),
        ("asian", None, "antithetic_control", "Anti. + contrôle"),
        ("barrier", "80", "naive", "80 naïf"),
        ("barrier", "80", "antithetic", "80 antith."),
        ("barrier", "80", "importance", "80 éch. préf."),
        ("barrier", "60", "naive", "60 naïf"),
        ("barrier", "60", "antithetic", "60 antith."),
        ("barrier", "60", "importance", "60 éch. préf."),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8))
    panels = [
        (axes[0], order[:4], "Asiatique"),
        (axes[1], order[4:], "Barrières"),
    ]
    for ax, panel, title in panels:
        panel_labels = [item[3] for item in panel]
        panel_values = []
        panel_colors = []
        for family, barrier, method, _label in panel:
            if family == "asian":
                value = result["efficiencies"]["asian"]["1000000"][method]["efficiency_vs_naive"]
            else:
                value = result["efficiencies"]["barrier"][barrier]["1000000"][method]["efficiency_vs_naive"]
            panel_values.append(value)
            panel_colors.append(palette[method])
        xpos = np.arange(len(panel_labels))
        ax.bar(xpos, panel_values, color=panel_colors, width=0.72)
        ax.axhline(1.0, color="black", linewidth=1.0, linestyle="--")
        ax.set_xticks(xpos)
        ax.set_xticklabels(panel_labels, fontsize=7, rotation=18, ha="right")
        ax.set_title(title)
        ax.set_ylabel(r"Efficacité relative")
    fig.tight_layout()
    fig.savefig(FIG / "synthese-efficacite.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
