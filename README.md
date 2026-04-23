# Fixed Income Risk & Derivatives Sensitivity Dashboard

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
