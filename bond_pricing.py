"""
bond_pricing.py
---------------
Layer 1: Single-bond analytics (PV, YTM, Modified Duration, Convexity, DV01)
Layer 2: 15-bond portfolio pricing and curve stress tests
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, newton


# ── Layer 1: single-bond analytics ────────────────────────────────────────────

def bond_cash_flows(
    face: float,
    coupon_rate: float,
    maturity_years: float,
    frequency: int = 2,
) -> list:
    """Returns list of (time_in_years, cash_flow) tuples for all future payments."""
    n_periods = int(maturity_years * frequency)
    coupon_payment = face * coupon_rate / frequency
    dt = 1.0 / frequency
    flows = []
    for i in range(1, n_periods + 1):
        t = i * dt
        cf = coupon_payment + (face if i == n_periods else 0)
        flows.append((t, cf))
    return flows


def price_bond(
    face: float,
    coupon_rate: float,
    maturity_years: float,
    ytm: float,
    frequency: int = 2,
) -> float:
    """Present value of all future bond cash flows discounted at ytm."""
    flows = bond_cash_flows(face, coupon_rate, maturity_years, frequency)
    pv = sum(cf / (1 + ytm / frequency) ** (t * frequency) for t, cf in flows)
    return pv


def ytm_from_price(
    price: float,
    face: float,
    coupon_rate: float,
    maturity_years: float,
    frequency: int = 2,
    guess: float = 0.05,
) -> float:
    """Yield to Maturity via numerical root-finding (brentq with newton fallback)."""
    def objective(y):
        return price_bond(face, coupon_rate, maturity_years, y, frequency) - price

    try:
        return brentq(objective, -0.5, 0.99, xtol=1e-10, maxiter=500)
    except ValueError:
        return newton(objective, guess, tol=1e-10, maxiter=500)


def modified_duration(
    face: float,
    coupon_rate: float,
    maturity_years: float,
    ytm: float,
    frequency: int = 2,
) -> float:
    """Modified duration = Macaulay duration / (1 + ytm/frequency)."""
    flows = bond_cash_flows(face, coupon_rate, maturity_years, frequency)
    pv = price_bond(face, coupon_rate, maturity_years, ytm, frequency)
    macaulay = sum(
        t * (cf / (1 + ytm / frequency) ** (t * frequency))
        for t, cf in flows
    ) / pv
    return macaulay / (1 + ytm / frequency)


def convexity(
    face: float,
    coupon_rate: float,
    maturity_years: float,
    ytm: float,
    frequency: int = 2,
) -> float:
    """Convexity = weighted sum of t*(t + 1/freq)*CF*DF / (P * (1 + y/f)^2)."""
    flows = bond_cash_flows(face, coupon_rate, maturity_years, frequency)
    pv = price_bond(face, coupon_rate, maturity_years, ytm, frequency)
    y_per_period = ytm / frequency
    dt = 1.0 / frequency
    convex_sum = sum(
        t * (t + dt) * cf / (1 + y_per_period) ** (t * frequency)
        for t, cf in flows
    )
    return convex_sum / (pv * (1 + y_per_period) ** 2)


def dv01(
    face: float,
    coupon_rate: float,
    maturity_years: float,
    ytm: float,
    frequency: int = 2,
    bump: float = 0.0001,
) -> float:
    """Dollar value of 1 basis point: symmetric finite difference."""
    p_up = price_bond(face, coupon_rate, maturity_years, ytm + bump, frequency)
    p_dn = price_bond(face, coupon_rate, maturity_years, ytm - bump, frequency)
    return (p_dn - p_up) / 2


def single_bond_summary(
    face: float = 1000,
    coupon_rate: float = 0.04,
    maturity_years: float = 10,
    ytm: float = 0.035,
    frequency: int = 2,
) -> dict:
    """Compute and print all five metrics for a single bond."""
    pv = price_bond(face, coupon_rate, maturity_years, ytm, frequency)
    ytm_calc = ytm_from_price(pv, face, coupon_rate, maturity_years, frequency)
    mod_dur = modified_duration(face, coupon_rate, maturity_years, ytm, frequency)
    conv = convexity(face, coupon_rate, maturity_years, ytm, frequency)
    dv = dv01(face, coupon_rate, maturity_years, ytm, frequency)

    results = {
        "price": pv,
        "ytm": ytm_calc,
        "modified_duration": mod_dur,
        "convexity": conv,
        "dv01": dv,
    }

    print("\n" + "=" * 55)
    print("  SINGLE BOND ANALYTICS")
    print("=" * 55)
    print(f"  Face Value        : ${face:>12,.2f}")
    print(f"  Coupon Rate       : {coupon_rate*100:>11.2f}%")
    print(f"  Maturity          : {maturity_years:>10.0f} years")
    print(f"  Frequency         : {frequency:>10}x / year")
    print("-" * 55)
    print(f"  Price (PV)        : ${pv:>12,.4f}")
    print(f"  YTM (solved)      : {ytm_calc*100:>11.4f}%")
    print(f"  Modified Duration : {mod_dur:>11.4f} years")
    print(f"  Convexity         : {conv:>11.4f}")
    print(f"  DV01              : ${dv:>12,.4f}")
    print("=" * 55)

    return results


# ── Layer 2: 15-bond portfolio ────────────────────────────────────────────────

BOND_PORTFOLIO = [
    {"label": "UST 1Y",  "face": 1_000_000, "coupon_rate": 0.050, "maturity_years": 1,  "ytm": 0.052, "frequency": 2},
    {"label": "UST 2Y",  "face": 1_500_000, "coupon_rate": 0.048, "maturity_years": 2,  "ytm": 0.049, "frequency": 2},
    {"label": "UST 3Y",  "face": 2_000_000, "coupon_rate": 0.045, "maturity_years": 3,  "ytm": 0.046, "frequency": 2},
    {"label": "UST 5Y",  "face": 1_500_000, "coupon_rate": 0.042, "maturity_years": 5,  "ytm": 0.043, "frequency": 2},
    {"label": "UST 5Y-B","face":   500_000, "coupon_rate": 0.015, "maturity_years": 5,  "ytm": 0.043, "frequency": 2},
    {"label": "UST 7Y",  "face": 2_000_000, "coupon_rate": 0.040, "maturity_years": 7,  "ytm": 0.041, "frequency": 2},
    {"label": "UST 10Y", "face": 1_000_000, "coupon_rate": 0.038, "maturity_years": 10, "ytm": 0.040, "frequency": 2},
    {"label": "UST 10Y-B","face":1_500_000, "coupon_rate": 0.060, "maturity_years": 10, "ytm": 0.040, "frequency": 2},
    {"label": "UST 10Y-C","face":  750_000, "coupon_rate": 0.025, "maturity_years": 10, "ytm": 0.040, "frequency": 2},
    {"label": "UST 15Y", "face": 2_000_000, "coupon_rate": 0.035, "maturity_years": 15, "ytm": 0.042, "frequency": 2},
    {"label": "UST 20Y", "face": 1_000_000, "coupon_rate": 0.032, "maturity_years": 20, "ytm": 0.044, "frequency": 2},
    {"label": "UST 20Y-B","face":  500_000, "coupon_rate": 0.055, "maturity_years": 20, "ytm": 0.044, "frequency": 2},
    {"label": "UST 30Y", "face": 1_500_000, "coupon_rate": 0.030, "maturity_years": 30, "ytm": 0.045, "frequency": 2},
    {"label": "UST 30Y-B","face":2_000_000, "coupon_rate": 0.020, "maturity_years": 30, "ytm": 0.045, "frequency": 2},
    {"label": "UST 30Y-C","face":  750_000, "coupon_rate": 0.048, "maturity_years": 30, "ytm": 0.045, "frequency": 2},
]


def build_bond_portfolio(bonds: list = None) -> pd.DataFrame:
    """Price all bonds and compute PV, Duration, Convexity, DV01 for each."""
    if bonds is None:
        bonds = BOND_PORTFOLIO

    rows = []
    for b in bonds:
        f, c, m, y, freq = b["face"], b["coupon_rate"], b["maturity_years"], b["ytm"], b["frequency"]
        pv = price_bond(f, c, m, y, freq)
        mod_dur = modified_duration(f, c, m, y, freq)
        conv = convexity(f, c, m, y, freq)
        dv = dv01(f, c, m, y, freq)
        market_value = pv  # for single-bond face positions, pv is MV
        rows.append({
            "label":           b["label"],
            "maturity_years":  m,
            "face":            f,
            "coupon_rate":     c,
            "ytm":             y,
            "price_per_100":   pv / f * 100,
            "market_value":    pv,
            "mod_duration":    mod_dur,
            "convexity":       conv,
            "dv01":            dv,
        })

    return pd.DataFrame(rows)


def portfolio_summary(df: pd.DataFrame) -> dict:
    """Compute portfolio-level aggregates."""
    total_mv = df["market_value"].sum()
    total_dv01 = df["dv01"].sum()
    wtd_avg_dur = (df["mod_duration"] * df["market_value"]).sum() / total_mv
    wtd_avg_conv = (df["convexity"] * df["market_value"]).sum() / total_mv
    return {
        "total_market_value":   total_mv,
        "total_dv01":           total_dv01,
        "wtd_avg_duration":     wtd_avg_dur,
        "wtd_avg_convexity":    wtd_avg_conv,
    }


def duration_convexity_stress(
    df: pd.DataFrame,
    shifts_bps: list = None,
) -> pd.DataFrame:
    """
    Reprice each bond using duration-convexity approximation:
    ΔP ≈ -Duration × Δy × P + 0.5 × Convexity × (Δy)² × P
    Returns DataFrame of P&L in dollars per bond per shift.
    """
    if shifts_bps is None:
        shifts_bps = [-100, -50, -25, 25, 50, 100]

    results = {}
    for shift in shifts_bps:
        dy = shift / 10_000
        col = f"{'+' if shift > 0 else ''}{shift}bps"
        results[col] = (
            -df["mod_duration"] * dy * df["market_value"]
            + 0.5 * df["convexity"] * dy**2 * df["market_value"]
        )

    stress_df = pd.DataFrame(results)
    stress_df.index = df["label"].values
    stress_df.loc["PORTFOLIO TOTAL"] = stress_df.sum()
    return stress_df


def plot_stress_bar_chart(
    stress_df: pd.DataFrame,
    save_path: str = None,
) -> plt.Figure:
    """Bar chart of portfolio-level P&L for each rate shift scenario."""
    portfolio_row = stress_df.loc["PORTFOLIO TOTAL"]
    shifts = portfolio_row.index.tolist()
    values = portfolio_row.values / 1_000  # in $thousands

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in values]
    bars = ax.bar(shifts, values, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="white", linewidth=0.8, linestyle="--")
    ax.set_title("Bond Portfolio: Curve Stress Test P&L", fontsize=14, color="white", pad=12)
    ax.set_xlabel("Rate Shift Scenario", color="white")
    ax.set_ylabel("P&L ($ thousands)", color="white")
    ax.tick_params(colors="white")
    ax.set_facecolor("#161b22")
    fig.patch.set_facecolor("#0d1117")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (max(abs(values)) * 0.02) * (1 if val >= 0 else -1),
            f"${val:,.0f}k",
            ha="center", va="bottom" if val >= 0 else "top",
            color="white", fontsize=9,
        )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def print_portfolio_table(df: pd.DataFrame) -> None:
    """Print a clean formatted portfolio table."""
    print("\n" + "=" * 100)
    print("  BOND PORTFOLIO — ALL POSITIONS")
    print("=" * 100)
    display = df[["label", "maturity_years", "coupon_rate", "ytm",
                  "price_per_100", "market_value", "mod_duration", "convexity", "dv01"]].copy()
    display["coupon_rate"] = display["coupon_rate"].map(lambda x: f"{x*100:.2f}%")
    display["ytm"]         = display["ytm"].map(lambda x: f"{x*100:.2f}%")
    display["price_per_100"] = display["price_per_100"].map(lambda x: f"{x:.2f}")
    display["market_value"] = display["market_value"].map(lambda x: f"${x:,.0f}")
    display["mod_duration"] = display["mod_duration"].map(lambda x: f"{x:.3f}")
    display["convexity"]    = display["convexity"].map(lambda x: f"{x:.3f}")
    display["dv01"]         = display["dv01"].map(lambda x: f"${x:,.2f}")
    display.columns = ["Bond", "Mat(yr)", "Coupon", "YTM", "Price/$100",
                       "Market Value", "Mod Dur", "Convexity", "DV01"]
    print(display.to_string(index=False))
    print("=" * 100)


def print_stress_table(stress_df: pd.DataFrame) -> None:
    """Print the curve stress test P&L table."""
    print("\n" + "=" * 85)
    print("  CURVE STRESS TEST — DURATION-CONVEXITY APPROXIMATION (P&L in $)")
    print("=" * 85)
    display = stress_df.copy().map(lambda x: f"${x:>12,.0f}")
    print(display.to_string())
    print("=" * 85)


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    matplotlib.use("TkAgg")

    # Layer 1
    print("\n>>> LAYER 1: Single Bond Analytics")
    single_bond_summary()

    # Layer 2
    print("\n>>> LAYER 2: Bond Portfolio")
    bond_df = build_bond_portfolio()
    print_portfolio_table(bond_df)

    stats = portfolio_summary(bond_df)
    print(f"\nPortfolio Summary:")
    print(f"  Total Market Value   : ${stats['total_market_value']:>15,.0f}")
    print(f"  Total DV01           : ${stats['total_dv01']:>15,.2f}")
    print(f"  Wtd Avg Duration     : {stats['wtd_avg_duration']:>14.3f} years")
    print(f"  Wtd Avg Convexity    : {stats['wtd_avg_convexity']:>14.3f}")

    stress_df = duration_convexity_stress(bond_df)
    print_stress_table(stress_df)

    fig = plot_stress_bar_chart(stress_df)
    plt.show()
