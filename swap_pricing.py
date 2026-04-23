"""
swap_pricing.py
---------------
Layer 3: Pricing a vanilla interest rate swap using QuantLib.
Computes NPV, DV01, and fair swap rate for a fixed-for-floating IRS.
"""

import QuantLib as ql


def setup_ql_environment(valuation_date: ql.Date = None) -> ql.Date:
    """Set QuantLib's global evaluation date. Returns the date set."""
    if valuation_date is None:
        valuation_date = ql.Date.todaysDate()
    ql.Settings.instance().evaluationDate = valuation_date
    return valuation_date


def build_flat_curve(
    rate: float,
    valuation_date: ql.Date,
    day_count: ql.DayCounter = None,
    calendar: ql.Calendar = None,
) -> ql.YieldTermStructureHandle:
    """Build a flat yield curve at the given continuously-compounded rate."""
    if day_count is None:
        day_count = ql.Actual360()
    if calendar is None:
        calendar = ql.UnitedStates(ql.UnitedStates.GovernmentBond)

    flat_curve = ql.FlatForward(
        valuation_date,
        ql.QuoteHandle(ql.SimpleQuote(rate)),
        day_count,
        ql.Continuous,
    )
    return ql.YieldTermStructureHandle(flat_curve)


def build_vanilla_swap(
    notional: float,
    fixed_rate: float,
    tenor_years: int,
    valuation_date: ql.Date,
    fixed_leg_freq: int = ql.Semiannual,
    float_leg_freq: int = ql.Quarterly,
    day_count_fixed: ql.DayCounter = None,
    day_count_float: ql.DayCounter = None,
    calendar: ql.Calendar = None,
    convention: int = ql.ModifiedFollowing,
    curve_handle: ql.YieldTermStructureHandle = None,
) -> ql.VanillaSwap:
    """
    Build a plain vanilla fixed-for-floating swap.
    We are the fixed-rate PAYER (pay fixed, receive floating).
    Floating index: USD Libor 3M (same economics as SOFR on a flat curve).
    """
    if day_count_fixed is None:
        day_count_fixed = ql.Thirty360(ql.Thirty360.BondBasis)
    if day_count_float is None:
        day_count_float = ql.Actual360()
    if calendar is None:
        calendar = ql.UnitedStates(ql.UnitedStates.GovernmentBond)

    effective_date = calendar.advance(valuation_date, ql.Period(2, ql.Days), convention)
    termination_date = effective_date + ql.Period(tenor_years, ql.Years)

    fixed_schedule = ql.Schedule(
        effective_date, termination_date,
        ql.Period(fixed_leg_freq),
        calendar, convention, convention,
        ql.DateGeneration.Backward, False,
    )
    float_schedule = ql.Schedule(
        effective_date, termination_date,
        ql.Period(float_leg_freq),
        calendar, convention, convention,
        ql.DateGeneration.Backward, False,
    )

    # USDLibor 3M as the floating index — same cash-flow economics as SOFR on a flat curve
    float_index = ql.USDLibor(ql.Period("3M"), curve_handle)

    swap = ql.VanillaSwap(
        ql.VanillaSwap.Payer,
        notional,
        fixed_schedule, fixed_rate, day_count_fixed,
        float_schedule, float_index, 0.0, day_count_float,
    )
    return swap


def price_swap(
    swap: ql.VanillaSwap,
    curve_handle: ql.YieldTermStructureHandle,
) -> dict:
    """Attach a discounting engine to the swap and return NPV + fair rate."""
    engine = ql.DiscountingSwapEngine(curve_handle)
    swap.setPricingEngine(engine)
    npv = swap.NPV()
    fair_rate = swap.fairRate()
    return {"npv": npv, "fair_rate": fair_rate}


def swap_dv01(
    notional: float,
    fixed_rate: float,
    tenor_years: int,
    flat_rate: float,
    bump: float = 0.0001,
) -> float:
    """
    Parallel curve DV01: symmetric bump of the flat rate by 1bp.
    Returns the dollar change in NPV per 1bp move.
    """
    val_date = setup_ql_environment()

    curve_up = build_flat_curve(flat_rate + bump, val_date)
    swap_up = build_vanilla_swap(notional, fixed_rate, tenor_years, val_date, curve_handle=curve_up)
    r_up = price_swap(swap_up, curve_up)

    curve_dn = build_flat_curve(flat_rate - bump, val_date)
    swap_dn = build_vanilla_swap(notional, fixed_rate, tenor_years, val_date, curve_handle=curve_dn)
    r_dn = price_swap(swap_dn, curve_dn)

    return (r_dn["npv"] - r_up["npv"]) / 2


def swap_summary(
    notional: float = 10_000_000,
    fixed_rate: float = 0.035,
    tenor_years: int = 5,
    flat_rate: float = 0.04,
) -> dict:
    """
    Full swap analytics: build, price, compute DV01, and print summary.
    Returns a dict with all results for downstream use.
    """
    val_date = setup_ql_environment()
    curve = build_flat_curve(flat_rate, val_date)
    swap = build_vanilla_swap(notional, fixed_rate, tenor_years, val_date, curve_handle=curve)
    pricing = price_swap(swap, curve)
    dv = swap_dv01(notional, fixed_rate, tenor_years, flat_rate)

    results = {
        "notional":     notional,
        "fixed_rate":   fixed_rate,
        "flat_rate":    flat_rate,
        "tenor_years":  tenor_years,
        "npv":          pricing["npv"],
        "fair_rate":    pricing["fair_rate"],
        "dv01":         dv,
        "val_date":     val_date,
    }

    print("\n" + "=" * 55)
    print("  INTEREST RATE SWAP — QUANTLIB PRICING")
    print("=" * 55)
    print(f"  Notional          : ${notional:>12,.0f}")
    print(f"  Fixed Rate (pay)  : {fixed_rate*100:>11.2f}%")
    print(f"  Floating Index    : {'USD Libor 3M':>12}")
    print(f"  Tenor             : {tenor_years:>10} years")
    print(f"  Discount Curve    : {flat_rate*100:>11.2f}% (flat)")
    print("-" * 55)
    print(f"  NPV (our view)    : ${pricing['npv']:>12,.2f}")
    print(f"  Fair Swap Rate    : {pricing['fair_rate']*100:>11.4f}%")
    print(f"  DV01              : ${dv:>12,.2f}")
    print("=" * 55)

    return results


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    swap_summary()
