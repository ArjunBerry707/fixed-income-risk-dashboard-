"""
scenario_engine.py
------------------
Layer 6: Combined scenario engine — stress tests the entire portfolio
(bonds, swap, and options) simultaneously across 6 rate/vol scenarios.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bond_pricing import build_bond_portfolio, portfolio_summary
from swap_pricing import setup_ql_environment, build_flat_curve, build_vanilla_swap, price_swap
from options_greeks import build_options_portfolio, bs_all_greeks, get_spot_prices


# ── Scenario definitions ──────────────────────────────────────────────────────

SCENARIOS = [
    {"name": "Rates +100bps\n(Rate Shock)",        "rate_shift_bps":  100, "vol_mult": 1.00},
    {"name": "Rates -100bps\n(Rate Rally)",         "rate_shift_bps": -100, "vol_mult": 1.00},
    {"name": "Rates +50bps\n(Stagflation)",         "rate_shift_bps":   50, "vol_mult": 1.25},
    {"name": "Rates -50bps\n(Crisis / FTQ)",        "rate_shift_bps":  -50, "vol_mult": 1.25},
    {"name": "Rates +25bps\n(Gradual Tightening)",  "rate_shift_bps":   25, "vol_mult": 0.90},
    {"name": "Rates -25bps\n(Soft Landing)",        "rate_shift_bps":  -25, "vol_mult": 0.90},
]

SCENARIOS_SHORT = [
    "Rates +100bps", "Rates -100bps", "Rates +50bps",
    "Rates -50bps",  "Rates +25bps",  "Rates -25bps",
]


# ── Per-instrument repricing ──────────────────────────────────────────────────

def scenario_bond_pnl(bond_df: pd.DataFrame, rate_shift_bps: float) -> float:
    """
    Duration-convexity approximation for the entire bond portfolio.
    ΔP ≈ -Duration × Δy × MV + 0.5 × Convexity × (Δy)² × MV
    """
    dy = rate_shift_bps / 10_000
    delta_p = (
        -bond_df["mod_duration"] * dy * bond_df["market_value"]
        + 0.5 * bond_df["convexity"] * dy**2 * bond_df["market_value"]
    )
    return float(delta_p.sum())


def scenario_swap_pnl(
    notional: float,
    fixed_rate: float,
    tenor_years: int,
    base_rate: float,
    rate_shift_bps: float,
) -> float:
    """Full QuantLib reprice: ΔNPV from shifting the discount/forecast curve."""
    val_date = setup_ql_environment()

    base_curve = build_flat_curve(base_rate, val_date)
    base_swap = build_vanilla_swap(notional, fixed_rate, tenor_years, val_date, curve_handle=base_curve)
    base_result = price_swap(base_swap, base_curve)

    shifted_rate = base_rate + rate_shift_bps / 10_000
    shifted_curve = build_flat_curve(shifted_rate, val_date)
    shifted_swap = build_vanilla_swap(notional, fixed_rate, tenor_years, val_date, curve_handle=shifted_curve)
    shifted_result = price_swap(shifted_swap, shifted_curve)

    return shifted_result["npv"] - base_result["npv"]


def scenario_options_pnl(
    options_df: pd.DataFrame,
    rate_shift_bps: float,
    vol_mult: float,
) -> float:
    """
    Reprice each option with scaled vol and compute P&L vs base.
    Rate shift enters via rho (changed risk-free rate) and new sigma.
    """
    total_pnl = 0.0
    rate_shift = rate_shift_bps / 10_000
    for _, row in options_df.iterrows():
        base_price = row["price"]
        new_sigma = row["sigma"] * vol_mult
        new_r = 0.05 + rate_shift
        T = row["T_days"] / 365
        new_price = bs_all_greeks(row["S"], row["K"], T, new_r, new_sigma, row["option_type"])["price"]
        qty = row["quantity"]
        total_pnl += (new_price - base_price) * qty * 100
    return total_pnl


# ── Aggregation ───────────────────────────────────────────────────────────────

def run_all_scenarios(
    bond_df: pd.DataFrame,
    options_df: pd.DataFrame,
    swap_params: dict,
) -> pd.DataFrame:
    """
    Run all 6 scenarios and return a DataFrame with P&L by instrument.
    swap_params: {notional, fixed_rate, tenor_years, flat_rate}
    """
    rows = []
    for scen, short_name in zip(SCENARIOS, SCENARIOS_SHORT):
        bond_pnl    = scenario_bond_pnl(bond_df, scen["rate_shift_bps"])
        swap_pnl    = scenario_swap_pnl(
            swap_params["notional"], swap_params["fixed_rate"],
            swap_params["tenor_years"], swap_params["flat_rate"],
            scen["rate_shift_bps"],
        )
        options_pnl = scenario_options_pnl(options_df, scen["rate_shift_bps"], scen["vol_mult"])
        total_pnl   = bond_pnl + swap_pnl + options_pnl
        rows.append({
            "scenario":     short_name,
            "rate_shift":   scen["rate_shift_bps"],
            "vol_mult":     scen["vol_mult"],
            "bond_pnl":     bond_pnl,
            "swap_pnl":     swap_pnl,
            "options_pnl":  options_pnl,
            "total_pnl":    total_pnl,
        })
    return pd.DataFrame(rows)


def plot_scenario_bar_chart(
    scenario_df: pd.DataFrame,
    save_path: str = None,
) -> plt.Figure:
    """Grouped bar chart: bonds / swap / options P&L per scenario, total as line."""
    scenarios = scenario_df["scenario"].tolist()
    x = np.arange(len(scenarios))
    width = 0.25

    bond_vals    = scenario_df["bond_pnl"].values    / 1_000
    swap_vals    = scenario_df["swap_pnl"].values    / 1_000
    options_vals = scenario_df["options_pnl"].values / 1_000
    total_vals   = scenario_df["total_pnl"].values   / 1_000

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    ax.bar(x - width, bond_vals,    width, label="Bonds",   color="#58a6ff", alpha=0.85)
    ax.bar(x,         swap_vals,    width, label="Swap",    color="#3fb950", alpha=0.85)
    ax.bar(x + width, options_vals, width, label="Options", color="#e3b341", alpha=0.85)
    ax.plot(x, total_vals, color="#f85149", linewidth=2, marker="o",
            markersize=6, label="Total P&L", zorder=5)
    ax.axhline(0, color="#8b949e", linewidth=0.8, linestyle="--")

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, color="white", fontsize=9)
    ax.set_ylabel("P&L ($ thousands)", color="white")
    ax.set_title("Portfolio Scenario Analysis — P&L by Instrument Type", color="white", fontsize=13)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.legend(facecolor="#161b22", labelcolor="white")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def print_scenario_table(scenario_df: pd.DataFrame) -> None:
    """Print a formatted scenario P&L table."""
    print("\n" + "=" * 90)
    print("  SCENARIO ENGINE — PORTFOLIO P&L BY INSTRUMENT ($)")
    print("=" * 90)
    display = scenario_df.copy()
    for col in ["bond_pnl", "swap_pnl", "options_pnl", "total_pnl"]:
        display[col] = display[col].map(lambda x: f"${x:>12,.0f}")
    display["vol_mult"] = display["vol_mult"].map(lambda x: f"{x:.2f}x")
    display.columns = ["Scenario", "Rate Shift", "Vol Mult",
                       "Bond P&L", "Swap P&L", "Options P&L", "Total P&L"]
    print(display.to_string(index=False))
    print("=" * 90)


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    matplotlib.use("TkAgg")

    print("\n>>> LAYER 6: Scenario Engine")

    bond_df = build_bond_portfolio()
    spots = get_spot_prices()
    options_df = build_options_portfolio(spots)
    swap_params = {
        "notional":    10_000_000,
        "fixed_rate":  0.035,
        "tenor_years": 5,
        "flat_rate":   0.04,
    }

    scenario_df = run_all_scenarios(bond_df, options_df, swap_params)
    print_scenario_table(scenario_df)

    fig = plot_scenario_bar_chart(scenario_df)
    plt.show()
