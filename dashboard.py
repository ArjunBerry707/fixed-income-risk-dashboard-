"""
dashboard.py
------------
Layer 7: Interactive Plotly Dash application — 4-tab risk dashboard.
Tabs: Portfolio Overview | Rate Scenarios | Options Greeks Surface | Swap + CVA
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import dash
from dash import dcc, html, Input, Output, dash_table
import dash_bootstrap_components as dbc

from options_greeks import bs_all_greeks
from cva_calculation import compute_cva


# ── Colour palette ─────────────────────────────────────────────────────────────

BG        = "#0d1117"
CARD_BG   = "#161b22"
BORDER    = "#30363d"
BLUE      = "#58a6ff"
GREEN     = "#3fb950"
YELLOW    = "#e3b341"
RED       = "#f85149"
GREY      = "#8b949e"
WHITE     = "#e6edf3"

CARD_STYLE = {
    "background": CARD_BG,
    "border":     f"1px solid {BORDER}",
    "borderRadius": "8px",
    "padding":    "16px",
    "margin":     "8px",
}

KPI_STYLE = {
    **CARD_STYLE,
    "textAlign": "center",
    "minWidth":  "180px",
    "flex":      "1",
}


def _kpi_card(title: str, value: str, color: str = WHITE) -> html.Div:
    return html.Div([
        html.P(title, style={"color": GREY, "fontSize": "12px", "margin": "0 0 4px 0"}),
        html.H4(value, style={"color": color, "margin": "0", "fontSize": "20px"}),
    ], style=KPI_STYLE)


# ── Page 1: Portfolio Overview ────────────────────────────────────────────────

def page_portfolio_overview(
    bond_df: pd.DataFrame,
    portfolio_stats: dict,
) -> html.Div:
    # KPI cards
    kpis = html.Div([
        _kpi_card("Total Market Value",   f"${portfolio_stats['total_market_value']:,.0f}", GREEN),
        _kpi_card("Total DV01",           f"${portfolio_stats['total_dv01']:,.2f}",          RED),
        _kpi_card("Wtd Avg Duration",     f"{portfolio_stats['wtd_avg_duration']:.3f} yrs",  BLUE),
        _kpi_card("Wtd Avg Convexity",    f"{portfolio_stats['wtd_avg_convexity']:.3f}",     YELLOW),
    ], style={"display": "flex", "flexWrap": "wrap"})

    # Bond table
    tbl_df = bond_df[["label", "maturity_years", "coupon_rate", "ytm",
                       "price_per_100", "market_value", "mod_duration", "convexity", "dv01"]].copy()
    tbl_df["coupon_rate"]   = (tbl_df["coupon_rate"] * 100).round(2).astype(str) + "%"
    tbl_df["ytm"]           = (tbl_df["ytm"] * 100).round(2).astype(str) + "%"
    tbl_df["price_per_100"] = tbl_df["price_per_100"].round(2)
    tbl_df["market_value"]  = tbl_df["market_value"].map(lambda x: f"${x:,.0f}")
    tbl_df["mod_duration"]  = tbl_df["mod_duration"].round(3)
    tbl_df["convexity"]     = tbl_df["convexity"].round(3)
    tbl_df["dv01"]          = tbl_df["dv01"].map(lambda x: f"${x:,.2f}")
    tbl_df.columns = ["Bond", "Mat(yr)", "Coupon", "YTM", "Price/$100",
                      "Market Value", "Mod Dur", "Convexity", "DV01"]

    table = dash_table.DataTable(
        data=tbl_df.to_dict("records"),
        columns=[{"name": c, "id": c} for c in tbl_df.columns],
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": BORDER, "color": WHITE, "fontWeight": "bold"},
        style_cell={"backgroundColor": CARD_BG, "color": WHITE, "border": f"1px solid {BORDER}",
                    "fontSize": "12px", "padding": "6px 10px"},
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": "#0d1117"},
        ],
        page_size=15,
    )

    # DV01 by maturity bucket bar chart
    bond_df2 = bond_df.copy()
    bond_df2["bucket"] = pd.cut(
        bond_df2["maturity_years"],
        bins=[0, 2, 5, 10, 100],
        labels=["0-2yr", "2-5yr", "5-10yr", "10yr+"],
    )
    bucket_dv01 = bond_df2.groupby("bucket", observed=True)["dv01"].sum().reset_index()

    dv01_fig = go.Figure(go.Bar(
        x=bucket_dv01["bucket"].astype(str),
        y=bucket_dv01["dv01"],
        marker_color=[BLUE, GREEN, YELLOW, RED],
        text=[f"${v:,.2f}" for v in bucket_dv01["dv01"]],
        textposition="outside",
        textfont={"color": WHITE},
    ))
    dv01_fig.update_layout(
        title="DV01 by Maturity Bucket",
        paper_bgcolor=BG, plot_bgcolor=CARD_BG,
        font={"color": WHITE},
        xaxis={"gridcolor": BORDER}, yaxis={"gridcolor": BORDER, "title": "DV01 ($)"},
        margin={"t": 40, "b": 20},
    )

    return html.Div([
        html.H4("Portfolio Overview", style={"color": WHITE, "marginBottom": "12px"}),
        kpis,
        html.Div([
            html.Div([html.H5("Bond Portfolio", style={"color": GREY}), table],
                     style={**CARD_STYLE, "flex": "2"}),
            html.Div([dcc.Graph(figure=dv01_fig)], style={**CARD_STYLE, "flex": "1"}),
        ], style={"display": "flex", "flexWrap": "wrap"}),
    ])


# ── Page 2: Rate Scenario Analysis ────────────────────────────────────────────

def page_rate_scenarios(
    scenario_df: pd.DataFrame,
    stress_df: pd.DataFrame,
) -> html.Div:
    scenario_options = [{"label": s, "value": s} for s in scenario_df["scenario"]]

    return html.Div([
        html.H4("Rate Scenario Analysis", style={"color": WHITE, "marginBottom": "12px"}),
        html.Div([
            html.Label("Select Scenario:", style={"color": GREY, "marginRight": "12px"}),
            dcc.Dropdown(
                id="scenario-dropdown",
                options=scenario_options,
                value=scenario_df["scenario"].iloc[0],
                clearable=False,
                style={"width": "300px", "backgroundColor": CARD_BG, "color": WHITE},
            ),
        ], style={"display": "flex", "alignItems": "center", "marginBottom": "16px",
                  **CARD_STYLE}),
        html.Div([
            html.Div([dcc.Graph(id="scenario-pnl-chart")], style={**CARD_STYLE, "flex": "1"}),
        ], style={"display": "flex"}),
        html.Div([
            html.H5("Duration-Convexity Breakdown (Portfolio Stress)", style={"color": GREY}),
            html.P("P&L approximation: ΔP ≈ -Duration × Δy × MV  +  ½ × Convexity × (Δy)² × MV",
                   style={"color": GREY, "fontSize": "12px"}),
            dcc.Graph(id="dc-breakdown-chart"),
        ], style=CARD_STYLE),
    ])


# ── Page 3: Options Greeks Surface ────────────────────────────────────────────

def page_greeks_surface(options_df: pd.DataFrame) -> html.Div:
    return html.Div([
        html.H4("Options Greeks Surface", style={"color": WHITE, "marginBottom": "12px"}),
        html.Div([
            html.Label("Select Greek:", style={"color": GREY, "marginRight": "12px"}),
            dcc.RadioItems(
                id="greek-toggle",
                options=[
                    {"label": "Delta", "value": "delta"},
                    {"label": "Gamma", "value": "gamma"},
                    {"label": "Vega",  "value": "vega"},
                    {"label": "Theta", "value": "theta"},
                ],
                value="delta",
                inline=True,
                labelStyle={"marginRight": "20px", "color": WHITE},
            ),
        ], style={**CARD_STYLE, "display": "flex", "alignItems": "center"}),
        html.Div([dcc.Graph(id="greeks-surface-chart", style={"height": "600px"})],
                 style=CARD_STYLE),
    ])


# ── Page 4: Swap + CVA Monitor ────────────────────────────────────────────────

def _build_cva_sensitivity_fig(cva_results: dict, spread_bps: int = 100) -> go.Figure:
    """Build the CVA sensitivity bar chart. Called on page load and on slider change."""
    spreads = list(range(25, 525, 25))
    cva_vals = [
        compute_cva(cva_results["epe"], cva_results["time_grid"], s, 0.40, 0.04)
        for s in spreads
    ]
    bar_colors = [YELLOW if s == spread_bps else RED for s in spreads]
    selected_cva = compute_cva(cva_results["epe"], cva_results["time_grid"], spread_bps, 0.40, 0.04)

    # Only label every 50bps (every 2nd bar) to avoid congestion
    tick_vals  = [f"{s}bps" for s in spreads if s % 50 == 0]
    tick_texts = [f"{s}" for s in spreads if s % 50 == 0]

    fig = go.Figure(go.Bar(
        x=[f"{s}bps" for s in spreads],
        y=cva_vals,
        marker_color=bar_colors,
        hovertemplate="Spread: %{x}<br>CVA: $%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"CVA vs Counterparty Spread — Selected: {spread_bps}bps  (CVA = ${selected_cva:,.0f})",
        paper_bgcolor=BG, plot_bgcolor=CARD_BG,
        font={"color": WHITE},
        xaxis={
            "gridcolor": BORDER,
            "tickmode": "array",
            "tickvals": tick_vals,
            "ticktext": tick_texts,
            "tickangle": 0,
            "title": "Counterparty Spread (bps)",
        },
        yaxis={"gridcolor": BORDER, "title": "CVA ($)"},
        margin={"b": 60, "t": 60},
        height=420,
    )
    return fig


def page_swap_cva(swap_results: dict, cva_results: dict) -> html.Div:
    kpis = html.Div([
        _kpi_card("Swap NPV",      f"${swap_results['npv']:,.2f}",           GREEN if swap_results["npv"] >= 0 else RED),
        _kpi_card("Swap DV01",     f"${swap_results['dv01']:,.2f}",          BLUE),
        _kpi_card("CVA",           f"${cva_results['cva']:,.2f}",            RED),
        _kpi_card("DVA",           f"${cva_results['dva']:,.2f}",            GREEN),
        _kpi_card("Bilateral CVA", f"${cva_results['bilateral_cva']:,.2f}",  YELLOW),
    ], style={"display": "flex", "flexWrap": "wrap"})

    # EPE profile
    epe_fig = go.Figure()
    epe_fig.add_trace(go.Scatter(
        x=cva_results["time_grid"],
        y=cva_results["epe"] / 1_000,
        mode="lines+markers",
        line={"color": BLUE, "width": 2},
        fill="tozeroy",
        fillcolor="rgba(88,166,255,0.15)",
        name="EPE",
    ))
    epe_fig.update_layout(
        title="Expected Positive Exposure (EPE) Profile",
        paper_bgcolor=BG, plot_bgcolor=CARD_BG,
        font={"color": WHITE},
        xaxis={"gridcolor": BORDER, "title": "Time (years)"},
        yaxis={"gridcolor": BORDER, "title": "EPE ($ thousands)"},
    )

    # Pre-compute initial CVA figure at default spread=100 so chart shows on tab load
    initial_cva_fig = _build_cva_sensitivity_fig(cva_results, spread_bps=100)

    return html.Div([
        html.H4("Swap + CVA Monitor", style={"color": WHITE, "marginBottom": "12px"}),
        kpis,
        html.Div([
            html.Div([dcc.Graph(figure=epe_fig)], style={**CARD_STYLE, "flex": "2"}),
            html.Div([
                html.H5("CVA Sensitivity to Counterparty Spread", style={"color": GREY}),
                html.P("Move slider to change counterparty credit spread:",
                       style={"color": GREY, "fontSize": "12px"}),
                dcc.Slider(
                    id="cva-spread-slider",
                    min=25, max=500, step=25,
                    value=100,
                    marks={v: {"label": f"{v}bps", "style": {"color": GREY}}
                           for v in [25, 100, 200, 300, 400, 500]},
                ),
                dcc.Graph(id="cva-sensitivity-chart", figure=initial_cva_fig),
            ], style={**CARD_STYLE, "flex": "1"}),
        ], style={"display": "flex", "flexWrap": "wrap"}),
    ])


# ── App factory ────────────────────────────────────────────────────────────────

def create_app(
    bond_df: pd.DataFrame,
    portfolio_stats: dict,
    stress_df: pd.DataFrame,
    options_df: pd.DataFrame,
    net_greeks: dict,
    scenario_df: pd.DataFrame,
    swap_results: dict,
    cva_results: dict,
) -> dash.Dash:
    """Build and return the Dash application. Data captured in callback closures."""

    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY],
        suppress_callback_exceptions=True,
    )
    app.title = "Fixed Income Risk Dashboard"

    # ── Layout ────────────────────────────────────────────────────────────────
    app.layout = html.Div([
        html.Div([
            html.H3("Fixed Income Risk & Derivatives Sensitivity Dashboard",
                    style={"color": WHITE, "margin": "0", "fontSize": "18px"}),
            html.P("Bonds  |  IRS  |  Options Greeks  |  CVA/DVA",
                   style={"color": GREY, "margin": "4px 0 0 0", "fontSize": "12px"}),
        ], style={"background": CARD_BG, "padding": "16px 24px",
                  "borderBottom": f"1px solid {BORDER}"}),

        dcc.Tabs(id="tabs", value="tab-1", children=[
            dcc.Tab(label="Portfolio Overview",   value="tab-1",
                    style={"backgroundColor": BG, "color": GREY},
                    selected_style={"backgroundColor": CARD_BG, "color": WHITE}),
            dcc.Tab(label="Rate Scenarios",       value="tab-2",
                    style={"backgroundColor": BG, "color": GREY},
                    selected_style={"backgroundColor": CARD_BG, "color": WHITE}),
            dcc.Tab(label="Options Greeks",       value="tab-3",
                    style={"backgroundColor": BG, "color": GREY},
                    selected_style={"backgroundColor": CARD_BG, "color": WHITE}),
            dcc.Tab(label="Swap + CVA",           value="tab-4",
                    style={"backgroundColor": BG, "color": GREY},
                    selected_style={"backgroundColor": CARD_BG, "color": WHITE}),
        ], style={"backgroundColor": BG}),

        html.Div(id="tab-content", style={"padding": "16px", "backgroundColor": BG,
                                          "minHeight": "calc(100vh - 110px)"}),
    ], style={"backgroundColor": BG, "fontFamily": "Inter, -apple-system, sans-serif",
              "minHeight": "100vh"})

    # ── Tab routing callback ──────────────────────────────────────────────────
    @app.callback(Output("tab-content", "children"), Input("tabs", "value"))
    def render_tab(tab):
        if tab == "tab-1":
            return page_portfolio_overview(bond_df, portfolio_stats)
        if tab == "tab-2":
            return page_rate_scenarios(scenario_df, stress_df)
        if tab == "tab-3":
            return page_greeks_surface(options_df)
        return page_swap_cva(swap_results, cva_results)

    # ── Callback 1: Scenario dropdown → P&L bar chart ────────────────────────
    @app.callback(
        Output("scenario-pnl-chart",   "figure"),
        Output("dc-breakdown-chart",   "figure"),
        Input("scenario-dropdown",     "value"),
    )
    def update_scenario_chart(selected):
        row = scenario_df[scenario_df["scenario"] == selected].iloc[0]

        # Grouped bar: bonds / swap / options
        instruments = ["Bonds", "Swap", "Options"]
        values      = [row["bond_pnl"] / 1_000, row["swap_pnl"] / 1_000, row["options_pnl"] / 1_000]
        colors      = [BLUE, GREEN, YELLOW]
        bar_fig = go.Figure(go.Bar(
            x=instruments, y=values,
            marker_color=[GREEN if v >= 0 else RED for v in values],
            text=[f"${v:,.0f}k" for v in values],
            textposition="outside", textfont={"color": WHITE},
        ))
        bar_fig.add_hline(y=0, line_color=GREY, line_width=1)
        bar_fig.update_layout(
            title=f"Scenario P&L: {selected}  (Total: ${row['total_pnl']/1_000:,.0f}k)",
            paper_bgcolor=BG, plot_bgcolor=CARD_BG,
            font={"color": WHITE},
            yaxis={"gridcolor": BORDER, "title": "P&L ($ thousands)"},
        )

        # Duration-convexity breakdown across ALL scenarios (stress test chart)
        portfolio_row = stress_df.loc["PORTFOLIO TOTAL"]
        shifts = portfolio_row.index.tolist()
        vals   = portfolio_row.values / 1_000
        dc_fig = go.Figure(go.Bar(
            x=shifts, y=vals,
            marker_color=[GREEN if v >= 0 else RED for v in vals],
            text=[f"${v:,.0f}k" for v in vals],
            textposition="outside", textfont={"color": WHITE},
        ))
        dc_fig.add_hline(y=0, line_color=GREY, line_width=1)
        dc_fig.update_layout(
            title="Bond Portfolio Duration-Convexity Stress P&L",
            paper_bgcolor=BG, plot_bgcolor=CARD_BG,
            font={"color": WHITE},
            yaxis={"gridcolor": BORDER, "title": "Approx P&L ($ thousands)"},
        )
        return bar_fig, dc_fig

    # ── Callback 2: Greek toggle → 3D surface ────────────────────────────────
    @app.callback(Output("greeks-surface-chart", "figure"), Input("greek-toggle", "value"))
    def update_greeks_surface(greek_name):
        # Use SPY-like parameters for the surface
        S = 470.0
        r = 0.05
        sigma = 0.18

        # Build 50x50 grid: strike from 80% to 120%, expiry 5-365 days
        strike_range = np.linspace(S * 0.80, S * 1.20, 50)
        expiry_range = np.linspace(5, 365, 50)
        KK, TT = np.meshgrid(strike_range, expiry_range)
        ZZ = np.vectorize(
            lambda K, T: bs_all_greeks(S, K, T / 365, r, sigma, "call")[greek_name]
        )(KK, TT)

        colorscale = {"delta": "Blues", "gamma": "Greens", "vega": "Oranges", "theta": "Reds"}
        surface_fig = go.Figure(go.Surface(
            x=strike_range, y=expiry_range, z=ZZ,
            colorscale=colorscale.get(greek_name, "Viridis"),
            colorbar={"title": greek_name.capitalize(), "tickfont": {"color": WHITE}},
        ))
        surface_fig.update_layout(
            title=f"SPY Call — {greek_name.capitalize()} Surface",
            scene={
                "xaxis": {"title": "Strike ($)", "gridcolor": BORDER, "color": WHITE},
                "yaxis": {"title": "Expiry (days)", "gridcolor": BORDER, "color": WHITE},
                "zaxis": {"title": greek_name.capitalize(), "gridcolor": BORDER, "color": WHITE},
                "bgcolor": CARD_BG,
            },
            paper_bgcolor=BG,
            font={"color": WHITE},
        )
        return surface_fig

    # ── Callback 3: CVA spread slider → CVA sensitivity bar ──────────────────
    @app.callback(Output("cva-sensitivity-chart", "figure"), Input("cva-spread-slider", "value"))
    def update_cva_sensitivity(spread_bps):
        return _build_cva_sensitivity_fig(cva_results, int(spread_bps))

    return app


def run_dashboard(app: dash.Dash, debug: bool = False, port: int = 8050) -> None:
    print(f"\n  Dashboard running at: http://localhost:{port}")
    app.run(debug=debug, port=port)


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from bond_pricing import build_bond_portfolio, portfolio_summary, duration_convexity_stress
    from swap_pricing import swap_summary
    from options_greeks import build_options_portfolio, portfolio_net_greeks
    from cva_calculation import cva_dva_summary
    from scenario_engine import run_all_scenarios

    bond_df       = build_bond_portfolio()
    port_stats    = portfolio_summary(bond_df)
    stress_df     = duration_convexity_stress(bond_df)
    swap_results  = swap_summary()
    options_df    = build_options_portfolio()
    net_greeks    = portfolio_net_greeks(options_df)
    cva_results   = cva_dva_summary()
    swap_params   = {"notional": 10_000_000, "fixed_rate": 0.035,
                     "tenor_years": 5, "flat_rate": 0.04}
    scenario_df   = run_all_scenarios(bond_df, options_df, swap_params)

    app = create_app(bond_df, port_stats, stress_df, options_df, net_greeks,
                     scenario_df, swap_results, cva_results)
    run_dashboard(app, debug=True)
