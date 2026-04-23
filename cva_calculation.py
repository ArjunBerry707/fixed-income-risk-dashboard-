"""
cva_calculation.py
------------------
Layer 5: Credit Valuation Adjustment (CVA) and Debt Valuation Adjustment (DVA).
Monte Carlo simulation of swap NPV exposure using an analytical flat-curve formula.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Analytical swap NPV (avoids 20k QuantLib calls in MC inner loop) ─────────

def _analytical_swap_npv(
    notional: float,
    fixed_rate: float,
    flat_rate: float,
    t_start: float,
    t_end: float,
    frequency: int = 2,
) -> float:
    """
    NPV of a pay-fixed swap on a flat yield curve, as seen at time t_start.
    annuity = sum of discount factors for each fixed payment remaining
    NPV = notional × (flat_rate - fixed_rate) × annuity
    Positive when flat_rate > fixed_rate (we benefit, receiving float > paying fixed).
    """
    if t_end <= t_start:
        return 0.0
    dt = 1.0 / frequency
    payment_times = np.arange(t_start + dt, t_end + 1e-9, dt)
    if len(payment_times) == 0:
        return 0.0
    discount_factors = np.exp(-flat_rate * (payment_times - t_start))
    annuity = np.sum(discount_factors) * dt
    return notional * (flat_rate - fixed_rate) * annuity


# ── Monte Carlo EPE simulation ────────────────────────────────────────────────

def simulate_swap_npv_paths(
    notional: float = 10_000_000,
    fixed_rate: float = 0.035,
    tenor_years: int = 5,
    flat_rate: float = 0.04,
    n_steps: int = 20,
    n_paths: int = 1000,
    vol: float = 0.010,
    seed: int = 42,
) -> tuple:
    """
    Simulate swap NPV at n_steps future dates using Ho-Lee rate diffusion.
    r[t+1] = r[t] + vol * sqrt(dt) * Z,   Z ~ N(0,1)

    Returns:
        time_grid  : shape (n_steps,)
        npv_matrix : shape (n_paths, n_steps)
    """
    rng = np.random.default_rng(seed)
    dt = tenor_years / n_steps
    time_grid = np.linspace(dt, tenor_years, n_steps)

    # Simulate rate paths
    Z = rng.standard_normal((n_paths, n_steps))
    rates = np.empty((n_paths, n_steps))
    r0 = flat_rate
    current_rate = np.full(n_paths, r0)
    for i in range(n_steps):
        current_rate = current_rate + vol * np.sqrt(dt) * Z[:, i]
        rates[:, i] = current_rate

    # Compute swap NPV at each time step along each path
    npv_matrix = np.empty((n_paths, n_steps))
    for i, t in enumerate(time_grid):
        remaining = tenor_years - t
        if remaining <= 0:
            npv_matrix[:, i] = 0.0
        else:
            npv_matrix[:, i] = np.array([
                _analytical_swap_npv(notional, fixed_rate, rates[p, i], t, tenor_years)
                for p in range(n_paths)
            ])

    return time_grid, npv_matrix


def expected_positive_exposure(npv_matrix: np.ndarray) -> np.ndarray:
    """EPE[t] = mean(max(NPV[path, t], 0)) across all paths."""
    return np.mean(np.maximum(npv_matrix, 0), axis=0)


def expected_negative_exposure(npv_matrix: np.ndarray) -> np.ndarray:
    """ENE[t] = mean(max(-NPV[path, t], 0)) — exposure from OUR default perspective."""
    return np.mean(np.maximum(-npv_matrix, 0), axis=0)


def marginal_default_probabilities(
    spread_bps: float,
    time_grid: np.ndarray,
    recovery_rate: float = 0.40,
) -> np.ndarray:
    """
    Marginal PD from a flat hazard rate model.
    hazard = spread / (1 - recovery_rate)
    SP[t] = exp(-hazard * t)
    marginalPD[t] = SP[t-1] - SP[t]
    """
    hazard = (spread_bps / 10_000) / (1 - recovery_rate)
    t_prev = np.concatenate([[0.0], time_grid[:-1]])
    sp_prev = np.exp(-hazard * t_prev)
    sp_curr = np.exp(-hazard * time_grid)
    return sp_prev - sp_curr


def discount_factors(flat_rate: float, time_grid: np.ndarray) -> np.ndarray:
    """Continuous compounding discount factors."""
    return np.exp(-flat_rate * time_grid)


def compute_cva(
    epe: np.ndarray,
    time_grid: np.ndarray,
    spread_bps: float = 100,
    recovery_rate: float = 0.40,
    flat_rate: float = 0.04,
) -> float:
    """CVA = (1 - RR) × Σ(EPE_t × marginalPD_t × DF_t)"""
    marginal_pd = marginal_default_probabilities(spread_bps, time_grid, recovery_rate)
    df = discount_factors(flat_rate, time_grid)
    return (1 - recovery_rate) * np.sum(epe * marginal_pd * df)


def compute_dva(
    npv_matrix: np.ndarray,
    time_grid: np.ndarray,
    own_spread_bps: float = 50,
    recovery_rate: float = 0.40,
    flat_rate: float = 0.04,
) -> float:
    """DVA = (1 - RR) × Σ(ENE_t × marginalPD_own_t × DF_t)"""
    ene = expected_negative_exposure(npv_matrix)
    marginal_pd = marginal_default_probabilities(own_spread_bps, time_grid, recovery_rate)
    df = discount_factors(flat_rate, time_grid)
    return (1 - recovery_rate) * np.sum(ene * marginal_pd * df)


def cva_dva_summary(
    notional: float = 10_000_000,
    fixed_rate: float = 0.035,
    tenor_years: int = 5,
    flat_rate: float = 0.04,
    cpty_spread_bps: float = 100,
    own_spread_bps: float = 50,
    recovery_rate: float = 0.40,
    n_steps: int = 20,
    n_paths: int = 1000,
) -> dict:
    """Orchestrate MC simulation, EPE, CVA, DVA and print summary."""
    time_grid, npv_matrix = simulate_swap_npv_paths(
        notional, fixed_rate, tenor_years, flat_rate, n_steps, n_paths
    )
    epe = expected_positive_exposure(npv_matrix)
    cva = compute_cva(epe, time_grid, cpty_spread_bps, recovery_rate, flat_rate)
    dva = compute_dva(npv_matrix, time_grid, own_spread_bps, recovery_rate, flat_rate)
    bilateral_cva = cva - dva

    print("\n" + "=" * 60)
    print("  CVA / DVA ANALYSIS")
    print("=" * 60)
    print(f"  Notional             : ${notional:>12,.0f}")
    print(f"  Fixed Rate           : {fixed_rate*100:>11.2f}%")
    print(f"  Counterparty Spread  : {cpty_spread_bps:>8.0f} bps")
    print(f"  Own Credit Spread    : {own_spread_bps:>8.0f} bps")
    print(f"  Recovery Rate        : {recovery_rate*100:>10.0f}%")
    print(f"  MC Paths / Steps     : {n_paths:>5} / {n_steps}")
    print("-" * 60)
    print(f"  Unilateral CVA       : ${cva:>12,.2f}  (cost to us)")
    print(f"  Unilateral DVA       : ${dva:>12,.2f}  (benefit to us)")
    print(f"  Bilateral CVA (net)  : ${bilateral_cva:>12,.2f}")
    print("-" * 60)
    print("  EPE Profile (time → EPE):")
    for t, e in zip(time_grid, epe):
        bar = "█" * int(e / max(epe) * 30) if max(epe) > 0 else ""
        print(f"    t={t:.2f}yr  EPE=${e:>10,.0f}  {bar}")
    print("=" * 60)

    return {
        "time_grid":      time_grid,
        "epe":            epe,
        "npv_matrix":     npv_matrix,
        "cva":            cva,
        "dva":            dva,
        "bilateral_cva":  bilateral_cva,
    }


def plot_epe_profile(
    time_grid: np.ndarray,
    epe: np.ndarray,
    save_path: str = None,
) -> plt.Figure:
    """Line chart of Expected Positive Exposure over the swap's life."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    ax.plot(time_grid, epe / 1_000, color="#58a6ff", linewidth=2.5, label="EPE")
    ax.fill_between(time_grid, epe / 1_000, alpha=0.25, color="#58a6ff")
    ax.set_title("Expected Positive Exposure (EPE) Profile", color="white", fontsize=13)
    ax.set_xlabel("Time (years)", color="white")
    ax.set_ylabel("EPE ($ thousands)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.legend(facecolor="#161b22", labelcolor="white")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    matplotlib.use("TkAgg")

    print("\n>>> LAYER 5: CVA / DVA")
    results = cva_dva_summary()
    fig = plot_epe_profile(results["time_grid"], results["epe"])
    plt.show()
