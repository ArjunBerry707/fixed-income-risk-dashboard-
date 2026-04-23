"""
main.py
-------
Integration layer: runs all 7 layers in sequence, generates a PDF report,
writes the final README.md, then launches the Plotly Dash dashboard.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from bond_pricing    import (build_bond_portfolio, portfolio_summary,
                              duration_convexity_stress, single_bond_summary,
                              plot_stress_bar_chart, print_portfolio_table,
                              print_stress_table)
from swap_pricing    import swap_summary
from options_greeks  import (build_options_portfolio, portfolio_net_greeks,
                              validate_with_quantlib, plot_delta_gamma_vs_spot,
                              get_spot_prices, print_greeks_table)
from cva_calculation import cva_dva_summary, plot_epe_profile
from scenario_engine import (run_all_scenarios, plot_scenario_bar_chart,
                              print_scenario_table)
from dashboard       import create_app, run_dashboard


SWAP_PARAMS = {
    "notional":    10_000_000,
    "fixed_rate":  0.035,
    "tenor_years": 5,
    "flat_rate":   0.04,
}


def _header(title: str) -> None:
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def run_layer_1() -> dict:
    _header("LAYER 1 — Single Bond Analytics")
    return single_bond_summary()


def run_layer_2():
    _header("LAYER 2 — Bond Portfolio & Curve Stress Tests")
    bond_df   = build_bond_portfolio()
    print_portfolio_table(bond_df)
    stats     = portfolio_summary(bond_df)
    print(f"\n  Total Market Value   : ${stats['total_market_value']:>15,.0f}")
    print(f"  Total DV01           : ${stats['total_dv01']:>15,.2f}")
    print(f"  Wtd Avg Duration     : {stats['wtd_avg_duration']:>14.3f} years")
    print(f"  Wtd Avg Convexity    : {stats['wtd_avg_convexity']:>14.3f}")
    stress_df = duration_convexity_stress(bond_df)
    print_stress_table(stress_df)
    return bond_df, stats, stress_df


def run_layer_3() -> dict:
    _header("LAYER 3 — Interest Rate Swap (QuantLib)")
    return swap_summary(**SWAP_PARAMS)


def run_layer_4():
    _header("LAYER 4 — Options Greeks Portfolio")
    spots      = get_spot_prices()
    print(f"  Spot prices: {spots}")
    options_df = build_options_portfolio(spots)
    print_greeks_table(options_df)
    net        = portfolio_net_greeks(options_df)
    print(f"\n  Portfolio Net Greeks:")
    for k, v in net.items():
        print(f"    {k:<12}: {v:.4f}")
    validate_with_quantlib()
    return options_df, net


def run_layer_5(swap_results: dict) -> dict:
    _header("LAYER 5 — CVA / DVA (Monte Carlo)")
    return cva_dva_summary(
        notional     = SWAP_PARAMS["notional"],
        fixed_rate   = SWAP_PARAMS["fixed_rate"],
        tenor_years  = SWAP_PARAMS["tenor_years"],
        flat_rate    = SWAP_PARAMS["flat_rate"],
    )


def run_layer_6(bond_df, options_df, swap_results) -> object:
    _header("LAYER 6 — Scenario Engine")
    scenario_df = run_all_scenarios(bond_df, options_df, SWAP_PARAMS)
    print_scenario_table(scenario_df)
    return scenario_df


def generate_pdf_report(
    bond_df, stress_df, scenario_df,
    cva_results, options_df,
    output_path: str = "report.pdf",
) -> None:
    _header("GENERATING PDF REPORT")
    with PdfPages(output_path) as pdf:
        # Page 1: stress test bar chart
        fig1 = plot_stress_bar_chart(stress_df)
        pdf.savefig(fig1, bbox_inches="tight")
        plt.close(fig1)

        # Page 2: bond portfolio metrics as table figure
        fig2, ax = plt.subplots(figsize=(14, 6))
        fig2.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#0d1117")
        ax.axis("off")
        tbl_data = bond_df[["label", "maturity_years", "mod_duration", "convexity", "dv01"]].copy()
        tbl_data["dv01"]          = tbl_data["dv01"].map(lambda x: f"${x:,.2f}")
        tbl_data["mod_duration"]  = tbl_data["mod_duration"].round(3)
        tbl_data["convexity"]     = tbl_data["convexity"].round(3)
        tbl_data.columns = ["Bond", "Maturity", "Mod Duration", "Convexity", "DV01"]
        tbl = ax.table(
            cellText=tbl_data.values,
            colLabels=tbl_data.columns,
            cellLoc="center", loc="center",
            bbox=[0, 0, 1, 1],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        for key, cell in tbl.get_celld().items():
            cell.set_facecolor("#161b22" if key[0] > 0 else "#30363d")
            cell.set_text_props(color="white")
            cell.set_edgecolor("#30363d")
        ax.set_title("Bond Portfolio — Key Metrics", color="white", fontsize=13, pad=10)
        pdf.savefig(fig2, bbox_inches="tight")
        plt.close(fig2)

        # Page 3: EPE profile
        fig3 = plot_epe_profile(cva_results["time_grid"], cva_results["epe"])
        pdf.savefig(fig3, bbox_inches="tight")
        plt.close(fig3)

        # Page 4: scenario comparison chart
        fig4 = plot_scenario_bar_chart(scenario_df)
        pdf.savefig(fig4, bbox_inches="tight")
        plt.close(fig4)

        # Page 5: Delta/Gamma vs spot
        fig5 = plot_delta_gamma_vs_spot()
        pdf.savefig(fig5, bbox_inches="tight")
        plt.close(fig5)

    print(f"\n  PDF report saved: {output_path}")


def write_readme() -> None:
    _header("WRITING README.md")
    content = """# Fixed Income Risk & Derivatives Sensitivity Dashboard

A portfolio-quality quantitative finance project demonstrating pricing and risk
analytics across fixed income instruments, derivatives, and credit adjustments.

---

## What This Project Does

This dashboard prices and risk-manages a multi-asset portfolio consisting of:
- **15 government bonds** across the yield curve (1yr to 30yr)
- **1 vanilla interest rate swap** (pay-fixed, USD, 5yr tenor)
- **20 options positions** across SPY, QQQ, TLT, and GLD

For each instrument type, the project computes:

| Instrument | Metrics |
|---|---|
| Bonds | PV, YTM, Modified Duration, Convexity, DV01 |
| IRS | NPV, Fair Swap Rate, DV01 |
| Options | Delta, Gamma, Vega, Theta, Rho |
| Portfolio | CVA, DVA, EPE Profile (Monte Carlo) |

---

## Project Structure

| File | Layer | Purpose |
|---|---|---|
| `bond_pricing.py` | 1–2 | Single bond analytics + portfolio stress tests |
| `swap_pricing.py` | 3 | Vanilla IRS pricing using QuantLib |
| `options_greeks.py` | 4 | Black-Scholes Greeks from scratch + QL validation |
| `cva_calculation.py` | 5 | Monte Carlo CVA/DVA with EPE profile |
| `scenario_engine.py` | 6 | 6-scenario combined stress engine |
| `dashboard.py` | 7 | Interactive Plotly Dash application |
| `main.py` | Int | Runner: all layers → PDF report → dashboard |

---

## Setup

```bash
pip install -r requirements.txt
python main.py
```

Open your browser at `http://localhost:8050` to view the dashboard.

---

## Key Concepts

**Bond Duration & DV01**: Modified duration measures a bond's price sensitivity
to yield changes. DV01 (Dollar Value of 01) is the dollar change in price for
a 1 basis point (0.01%) yield move. A 30yr bond has ~8x the DV01 of a 2yr bond
for the same face value.

**Interest Rate Swaps**: The most traded instrument in global financial markets.
A fixed-for-floating IRS exchanges a fixed coupon stream for a floating rate (SOFR/Libor).
NPV > 0 when the market rate exceeds your fixed rate; you are "in the money."

**Options Greeks**: Delta = rate of change of option price with underlying.
Gamma = rate of change of delta. Vega = sensitivity to implied volatility.
Theta = daily time decay. All five Greeks are computed analytically using
Black-Scholes from scipy primitives.

**CVA / DVA**: Credit Valuation Adjustment accounts for the risk that your
counterparty defaults while the trade is in your favour. DVA is the symmetric
benefit from your own potential default. Together they form bilateral CVA (BCVA).
This project simulates 1,000 rate paths to compute Expected Positive Exposure at
each of 20 future time steps using a Ho-Lee Gaussian rate model.

---

## Dashboard Pages

1. **Portfolio Overview** — bond table, DV01 by maturity bucket, KPI cards
2. **Rate Scenarios** — interactive dropdown, P&L by instrument for 6 stress scenarios
3. **Options Greeks Surface** — 3D surface of Delta/Gamma/Vega/Theta across strike and expiry
4. **Swap + CVA** — swap NPV/DV01, EPE profile, CVA sensitivity slider

---

## Why QuantLib?

QuantLib is the open-source industry standard for derivatives pricing. It handles
calendar arithmetic, day count conventions (Actual/360, 30/360, ActualActual),
business day adjustments, and schedule generation — details that matter enormously
in production pricing. Used at most major banks, hedge funds, and risk systems.

---

## What I Would Build Next

- **Parallel shifts → full yield curve (Nelson-Siegel)** for more realistic stress tests
- **Historical scenario overlay** using FRED/Bloomberg rate history
- **Greeks P&L attribution** (actual vs predicted via Taylor expansion)
- **FVA** (Funding Valuation Adjustment) to complete the XVA suite
- **Real-time SOFR feed** via yfinance/FRED API for live swap repricing
"""
    with open("README.md", "w") as f:
        f.write(content)
    print("  README.md written.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "█" * 65)
    print("  Fixed Income Risk & Derivatives Sensitivity Dashboard")
    print("  Starting full pipeline...")
    print("█" * 65)

    # Run all layers
    bond_summary                      = run_layer_1()
    bond_df, portfolio_stats, stress_df = run_layer_2()
    swap_results                      = run_layer_3()
    options_df, net_greeks            = run_layer_4()
    cva_results                       = run_layer_5(swap_results)
    scenario_df                       = run_layer_6(bond_df, options_df, swap_results)

    # Static outputs
    generate_pdf_report(bond_df, stress_df, scenario_df, cva_results, options_df)
    write_readme()

    # Launch interactive dashboard (blocking call — must be last)
    _header("LAYER 7 — Launching Plotly Dash Dashboard")
    app = create_app(
        bond_df, portfolio_stats, stress_df,
        options_df, net_greeks,
        scenario_df, swap_results, cva_results,
    )
    run_dashboard(app, debug=False, port=8050)


if __name__ == "__main__":
    main()
