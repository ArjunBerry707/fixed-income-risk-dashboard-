"""
options_greeks.py
-----------------
Layer 4: Black-Scholes Greeks computed analytically from scratch.
Portfolio of 20 options across 4 underlyings.
QuantLib BSM validation for one representative option.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
import QuantLib as ql


# ── Analytical Black-Scholes ────────────────────────────────────────────────

def bs_d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
    return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def bs_d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
    return bs_d1(S, K, T, r, sigma) - sigma * np.sqrt(T)


def bs_price(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "call",
) -> float:
    d1 = bs_d1(S, K, T, r, sigma)
    d2 = bs_d2(S, K, T, r, sigma)
    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_delta(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "call",
) -> float:
    d1 = bs_d1(S, K, T, r, sigma)
    if option_type == "call":
        return norm.cdf(d1)
    return norm.cdf(d1) - 1


def bs_gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    d1 = bs_d1(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def bs_vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Vega per 1% (0.01) change in implied vol."""
    d1 = bs_d1(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T) * 0.01


def bs_theta(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "call",
) -> float:
    """Theta per calendar day (theta in annual units / 365)."""
    d1 = bs_d1(S, K, T, r, sigma)
    d2 = bs_d2(S, K, T, r, sigma)
    annual_theta = (
        -S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
        - r * K * np.exp(-r * T) * (norm.cdf(d2) if option_type == "call" else -norm.cdf(-d2))
    )
    if option_type == "put":
        annual_theta += r * K * np.exp(-r * T)
    return annual_theta / 365


def bs_rho(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "call",
) -> float:
    """Rho per 1% (0.01) change in risk-free rate."""
    d2 = bs_d2(S, K, T, r, sigma)
    if option_type == "call":
        return K * T * np.exp(-r * T) * norm.cdf(d2) * 0.01
    return -K * T * np.exp(-r * T) * norm.cdf(-d2) * 0.01


def bs_all_greeks(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "call",
) -> dict:
    """Return all five Greeks plus the option price."""
    return {
        "price": bs_price(S, K, T, r, sigma, option_type),
        "delta": bs_delta(S, K, T, r, sigma, option_type),
        "gamma": bs_gamma(S, K, T, r, sigma),
        "vega":  bs_vega(S, K, T, r, sigma),
        "theta": bs_theta(S, K, T, r, sigma, option_type),
        "rho":   bs_rho(S, K, T, r, sigma, option_type),
    }


# ── Spot prices with yfinance fallback ───────────────────────────────────────

FALLBACK_SPOTS = {"SPY": 470.0, "QQQ": 390.0, "TLT": 95.0, "GLD": 185.0}


def get_spot_prices() -> dict:
    """Fetch current spot prices via yfinance, fall back to hardcoded values."""
    try:
        import yfinance as yf
        spots = {}
        for ticker in FALLBACK_SPOTS:
            try:
                info = yf.Ticker(ticker).fast_info
                price = info.get("last_price") or info.get("regularMarketPrice")
                spots[ticker] = float(price) if price else FALLBACK_SPOTS[ticker]
            except Exception:
                spots[ticker] = FALLBACK_SPOTS[ticker]
        return spots
    except ImportError:
        return dict(FALLBACK_SPOTS)


# ── Options portfolio definition ─────────────────────────────────────────────

def _build_portfolio_spec(spots: dict) -> list:
    r = 0.05
    specs = []
    for ticker, S in spots.items():
        sigma = {"SPY": 0.18, "QQQ": 0.22, "TLT": 0.12, "GLD": 0.15}[ticker]
        for T_days, expiry_label in [(30, "30d"), (90, "90d")]:
            T = T_days / 365
            for strike_pct, strike_label, opt_type in [
                (1.00, "ATM",    "call"),
                (1.05, "5%OTM",  "call"),
                (1.10, "10%OTM", "call"),
                (0.95, "5%OTM",  "put"),
                (0.90, "10%OTM", "put"),
            ]:
                K = round(S * strike_pct, 2)
                qty = 10  # 10 contracts (each = 100 shares notional)
                specs.append({
                    "label":       f"{ticker} {expiry_label} {strike_label} {opt_type.upper()}",
                    "ticker":      ticker,
                    "option_type": opt_type,
                    "S": S, "K": K, "T": T, "r": r, "sigma": sigma,
                    "quantity":    qty if opt_type == "call" else -qty,
                })
    return specs[:20]  # keep exactly 20


def build_options_portfolio(spots: dict = None) -> pd.DataFrame:
    """Price all 20 options and compute Greeks for each position."""
    if spots is None:
        spots = get_spot_prices()

    specs = _build_portfolio_spec(spots)
    rows = []
    for spec in specs:
        g = bs_all_greeks(spec["S"], spec["K"], spec["T"], spec["r"], spec["sigma"], spec["option_type"])
        qty = spec["quantity"]
        rows.append({
            "label":       spec["label"],
            "ticker":      spec["ticker"],
            "option_type": spec["option_type"],
            "S":           spec["S"],
            "K":           spec["K"],
            "T_days":      round(spec["T"] * 365),
            "sigma":       spec["sigma"],
            "price":       g["price"],
            "net_price":   g["price"] * qty * 100,
            "delta":       g["delta"],
            "gamma":       g["gamma"],
            "vega":        g["vega"],
            "theta":       g["theta"],
            "rho":         g["rho"],
            "net_delta":   g["delta"] * qty * 100,
            "net_gamma":   g["gamma"] * qty * 100,
            "net_vega":    g["vega"]  * qty * 100,
            "net_theta":   g["theta"] * qty * 100,
            "quantity":    qty,
        })
    return pd.DataFrame(rows)


def portfolio_net_greeks(df: pd.DataFrame) -> dict:
    """Sum quantity-weighted Greeks across all positions."""
    return {
        "net_delta": df["net_delta"].sum(),
        "net_gamma": df["net_gamma"].sum(),
        "net_vega":  df["net_vega"].sum(),
        "net_theta": df["net_theta"].sum(),
    }


# ── QuantLib BSM validation ──────────────────────────────────────────────────

def validate_with_quantlib(
    S: float = 470.0,
    K: float = 470.0,
    T: float = 30 / 365,
    r: float = 0.05,
    sigma: float = 0.18,
    option_type: str = "call",
) -> dict:
    """Price one option with QuantLib and compare to our BS implementation."""
    val_date = ql.Date.todaysDate()
    ql.Settings.instance().evaluationDate = val_date
    expiry_date = val_date + int(T * 365)

    spot_handle = ql.QuoteHandle(ql.SimpleQuote(S))
    rf_handle = ql.YieldTermStructureHandle(
        ql.FlatForward(val_date, r, ql.Actual365Fixed())
    )
    div_handle = ql.YieldTermStructureHandle(
        ql.FlatForward(val_date, 0.0, ql.Actual365Fixed())
    )
    vol_handle = ql.BlackVolTermStructureHandle(
        ql.BlackConstantVol(val_date, ql.NullCalendar(), sigma, ql.Actual365Fixed())
    )
    process = ql.BlackScholesMertonProcess(spot_handle, div_handle, rf_handle, vol_handle)

    payoff = ql.PlainVanillaPayoff(
        ql.Option.Call if option_type == "call" else ql.Option.Put, K
    )
    exercise = ql.EuropeanExercise(expiry_date)
    option = ql.VanillaOption(payoff, exercise)
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))

    ql_price = option.NPV()
    ql_delta = option.delta()

    bs = bs_all_greeks(S, K, T, r, sigma, option_type)

    result = {
        "ql_price":    ql_price,
        "bs_price":    bs["price"],
        "price_diff":  abs(ql_price - bs["price"]),
        "ql_delta":    ql_delta,
        "bs_delta":    bs["delta"],
        "delta_diff":  abs(ql_delta - bs["delta"]),
    }

    print("\n" + "=" * 55)
    print("  QUANTLIB vs BLACK-SCHOLES VALIDATION")
    print("=" * 55)
    print(f"  Option          : {option_type.upper()} S={S} K={K} T={T*365:.0f}d")
    print(f"  BS Price        : ${bs['price']:>10.4f}")
    print(f"  QuantLib Price  : ${ql_price:>10.4f}")
    print(f"  Difference      : ${result['price_diff']:>10.6f}")
    print(f"  BS Delta        : {bs['delta']:>12.6f}")
    print(f"  QuantLib Delta  : {ql_delta:>12.6f}")
    print(f"  Difference      : {result['delta_diff']:>12.8f}")
    print("=" * 55)

    return result


# ── Plot: Delta and Gamma vs spot price ──────────────────────────────────────

def plot_delta_gamma_vs_spot(
    K: float = 470.0,
    T: float = 30 / 365,
    r: float = 0.05,
    sigma: float = 0.18,
    spot_range: tuple = (0.8, 1.2),
    n_points: int = 100,
    save_path: str = None,
) -> plt.Figure:
    """2-subplot figure: Delta (call + put) and Gamma vs underlying price."""
    spots = np.linspace(K * spot_range[0], K * spot_range[1], n_points)
    call_deltas = [bs_delta(s, K, T, r, sigma, "call") for s in spots]
    put_deltas  = [bs_delta(s, K, T, r, sigma, "put")  for s in spots]
    gammas      = [bs_gamma(s, K, T, r, sigma)          for s in spots]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.patch.set_facecolor("#0d1117")

    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    ax1.plot(spots, call_deltas, color="#58a6ff", linewidth=2, label="Call Delta")
    ax1.plot(spots, put_deltas,  color="#f85149", linewidth=2, label="Put Delta")
    ax1.axvline(K, color="#e3b341", linestyle="--", linewidth=1, label=f"Strike K={K}")
    ax1.axhline(0, color="#30363d", linewidth=0.8)
    ax1.set_ylabel("Delta", color="white")
    ax1.set_title("Option Delta and Gamma vs Underlying Price", color="white", fontsize=13)
    ax1.legend(facecolor="#161b22", labelcolor="white")

    ax2.plot(spots, gammas, color="#3fb950", linewidth=2, label="Gamma")
    ax2.axvline(K, color="#e3b341", linestyle="--", linewidth=1)
    ax2.set_xlabel("Underlying Price ($)", color="white")
    ax2.set_ylabel("Gamma", color="white")
    ax2.legend(facecolor="#161b22", labelcolor="white")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def print_greeks_table(df: pd.DataFrame) -> None:
    """Print a concise Greeks table for the portfolio."""
    print("\n" + "=" * 110)
    print("  OPTIONS PORTFOLIO — GREEKS PER POSITION")
    print("=" * 110)
    cols = ["label", "price", "delta", "gamma", "vega", "theta", "net_delta"]
    display = df[cols].copy()
    display["price"]     = display["price"].map(lambda x: f"${x:.4f}")
    display["delta"]     = display["delta"].map(lambda x: f"{x:.4f}")
    display["gamma"]     = display["gamma"].map(lambda x: f"{x:.6f}")
    display["vega"]      = display["vega"].map(lambda x: f"${x:.4f}")
    display["theta"]     = display["theta"].map(lambda x: f"${x:.4f}")
    display["net_delta"] = display["net_delta"].map(lambda x: f"{x:.2f}")
    display.columns = ["Position", "Price", "Delta", "Gamma", "Vega/1%", "Theta/day", "Net Delta"]
    print(display.to_string(index=False))
    print("=" * 110)


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    matplotlib.use("TkAgg")

    print("\n>>> LAYER 4: Options Greeks")

    spots = get_spot_prices()
    print(f"\nSpot prices: {spots}")

    options_df = build_options_portfolio(spots)
    print_greeks_table(options_df)

    net = portfolio_net_greeks(options_df)
    print(f"\nPortfolio Net Greeks:")
    for k, v in net.items():
        print(f"  {k:<12}: {v:.4f}")

    validate_with_quantlib()

    fig = plot_delta_gamma_vs_spot()
    plt.show()
