from pathlib import Path

import dash # type: ignore
from dash import dcc, html, Input, Output, State, ctx # type: ignore
import plotly.graph_objects as go # type: ignore
import pandas as pd
import numpy as np
import joblib

# ── data ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
df  = pd.read_csv(ROOT / "data" / "stoxx_features.csv", index_col=0, parse_dates=True)
rf = joblib.load(ROOT / "outputs" / "models" / "random_forest.pkl")

FEATURES = ["rsi_14","macd","macd_signal","price_to_ma20",
            "ma50_ma200_ratio","daily_return","volatility_20","volume_ratio"]
LABELS = {
    "rsi_14":"Momentum (RSI)", "macd":"Trend Confirmation",
    "macd_signal":"Signal Line", "price_to_ma20":"Price vs 20d Trend",
    "ma50_ma200_ratio":"Long-term Trend", "daily_return":"Daily Move",
    "volatility_20":"Market Stress", "volume_ratio":"Volume Conviction",
}

# ── colours ────────────────────────────────────────────────────────────────
BG     = "#080c14"
TEXT   = "#c9d1d9"
MUTED  = "#8b949e"
BORDER = "rgba(255,255,255,0.10)"
CARD   = "rgba(255,255,255,0.06)"

BLUE, GREEN, YELLOW, RED, PURPLE = "#58a6ff","#3fb950","#e3b341","#f85149","#a371f7"

def rgba(h, a):
    r,g,b = int(h[1:3],16),int(h[3:5],16),int(h[5:7],16)
    return f"rgba({r},{g},{b},{a})"

# ── glass helpers ───────────────────────────────────────────────────────────
_BLUR   = "blur(22px) saturate(160%)"
_SHADOW = "0 4px 28px rgba(0,0,0,0.45), inset 0 0.5px 0 rgba(255,255,255,0.10)"

GLASS = {
    "background":         CARD,
    "backdropFilter":     _BLUR,
    "WebkitBackdropFilter": _BLUR,
    "border":             f"1px solid {BORDER}",
    "boxShadow":          _SHADOW,
    "borderRadius":       "12px",
}

def tinted_glass(hex_color, alpha_bg=0.09, alpha_border=0.30):
    r,g,b = int(hex_color[1:3],16),int(hex_color[3:5],16),int(hex_color[5:7],16)
    return {
        **GLASS,
        "background": f"rgba({r},{g},{b},{alpha_bg})",
        "border":     f"1.5px solid rgba({r},{g},{b},{alpha_border})",
    }

# ── plotly theme ─────────────────────────────────────────────────────────────
BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.03)",
    font=dict(color=TEXT, family="Inter, system-ui, sans-serif", size=13),
    margin=dict(l=60,r=40,t=30,b=40),
    legend=dict(bgcolor="rgba(255,255,255,0.06)", bordercolor=BORDER),
    hovermode="x unified",
)
AXES = dict(gridcolor="rgba(255,255,255,0.07)", zeroline=False)

# ── figures ─────────────────────────────────────────────────────────────────
def fig_price():
    fig = go.Figure()
    fig.add_vrect(x0="2020-02-19", x1="2020-12-31",
                  fillcolor=rgba(RED,0.08), line_width=0,
                  annotation_text="COVID crash", annotation_position="top left",
                  annotation_font=dict(color=MUTED, size=11))
    split = pd.Timestamp("2023-01-03")
    fig.add_shape(type="line", x0=split, x1=split, y0=0, y1=1, yref="paper",
                  line=dict(dash="dash", color=BLUE, width=1.5))
    fig.add_annotation(x=split, y=0.97, yref="paper", xanchor="left",
                       text="Test period →", showarrow=False,
                       font=dict(color=BLUE, size=11), bgcolor=BG, opacity=0.85)
    for col,color,name in [("ma_50",BLUE,"MA 50"),("ma_200",PURPLE,"MA 200")]:
        fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name, opacity=0.55,
                                  line=dict(color=color, width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="STOXX 600",
                              line=dict(color=GREEN, width=2.2),
                              fill="tozeroy", fillcolor=rgba(GREEN,0.07)))
    fig.update_layout(**BASE)
    fig.update_xaxes(**AXES)
    fig.update_yaxes(**AXES)
    return fig

def fig_baseline():
    fig = go.Figure(go.Bar(
        x=["Coin Flip","MA Crossover Rule"], y=[50.0, 50.8],
        marker_color=[MUTED, YELLOW], width=0.35,
        text=["<b>50.0%</b>","<b>50.8%</b>"],
        textposition="outside", textfont=dict(size=18, color=TEXT),
    ))
    fig.add_hline(y=50, line_dash="dot", line_color=MUTED, opacity=0.6,
                  annotation_text="Random guessing  ",
                  annotation_font=dict(color=MUTED))
    fig.update_layout(**BASE, showlegend=False)
    fig.update_xaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(size=15))
    fig.update_yaxes(range=[48,53.5], title="Test accuracy (%)",
                     gridcolor="rgba(255,255,255,0.07)")
    return fig

def fig_importance():
    pairs  = sorted(zip(FEATURES, rf.feature_importances_), key=lambda x: x[1])
    labels = [LABELS[f] for f,_ in pairs]
    vals   = [v for _,v in pairs]
    median = float(np.median(vals))
    colors = [BLUE if v >= median else MUTED for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h", marker_color=colors,
        text=[f"  {v:.3f}" for v in vals],
        textposition="outside", textfont=dict(color=TEXT),
    ))
    fig.update_layout(**{**BASE, "margin": dict(l=170,r=60,t=30,b=40)}, showlegend=False)
    fig.update_xaxes(title="Feature importance", **AXES)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(size=13))
    return fig

def fig_comparison():
    models = ["Baseline<br>(MA Rule)","Random<br>Forest","XGBoost"]
    acc    = [50.8, 55.0, 53.2]
    prec   = [52.5, 55.5, 55.1]
    colors = [MUTED, GREEN, BLUE]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Test Accuracy", y=models, x=acc, orientation="h",
                          marker_color=colors,
                          text=[f"<b>{v:.1f}%</b>" for v in acc],
                          textposition="outside", textfont=dict(size=15, color=TEXT)))
    fig.add_trace(go.Bar(name="Precision", y=models, x=prec, orientation="h",
                          marker_color=[rgba(c,0.38) for c in colors],
                          text=[f"{v:.1f}%" for v in prec],
                          textposition="outside", textfont=dict(size=12, color=MUTED)))
    fig.add_vline(x=50, line_dash="dot", line_color=MUTED, opacity=0.5,
                  annotation_text="  Random chance", annotation_font=dict(color=MUTED))
    fig.update_layout(**BASE, barmode="group")
    fig.update_xaxes(range=[47,61], title="Score (%)", **AXES)
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", tickfont=dict(size=14))
    return fig

FIG_PRICE      = fig_price()
FIG_BASELINE   = fig_baseline()
FIG_IMPORTANCE = fig_importance()
FIG_COMPARISON = fig_comparison()

# ── layout helpers ─────────────────────────────────────────────────────────
SLIDE_BASE = {"minHeight":"100vh","padding":"48px 64px 80px",
              "boxSizing":"border-box","display":"none"}
CHART_H    = "calc(100vh - 210px)"
GCFG       = {"displayModeBar": False}

def heading(title, subtitle):
    return [
        html.H1(title, style={"color":TEXT,"fontSize":"2rem","fontWeight":700,"margin":"0 0 6px"}),
        html.P(subtitle, style={"color":MUTED,"fontSize":"1.05rem","margin":"0 0 28px"}),
    ]

def quad_card(label, action, color, desc):
    return html.Div(style={
        **tinted_glass(color, alpha_bg=0.07, alpha_border=0.25),
        "padding":"28px 24px","flex":"1","margin":"8px",
    }, children=[
        html.Div(label, style={"color":color,"fontSize":"0.78rem","fontWeight":700,
                                "textTransform":"uppercase","letterSpacing":"0.06em","marginBottom":"10px"}),
        html.Div(action, style={"color":TEXT,"fontSize":"1.5rem","fontWeight":700,"marginBottom":"8px"}),
        html.Div(desc,   style={"color":MUTED,"fontSize":"0.9rem","lineHeight":"1.5"}),
    ])

def cover_row(label, value):
    return html.Div(style={
        "display":"flex","alignItems":"stretch",
        "marginBottom":"10px","overflow":"hidden",
        **{k: v for k, v in GLASS.items() if k not in ("borderRadius",)},
        "borderRadius":"8px",
    }, children=[
        html.Div(label, style={
            "background":rgba(BLUE,0.14),"color":BLUE,
            "fontWeight":700,"fontSize":"0.88rem",
            "padding":"14px 20px","minWidth":"170px","display":"flex",
            "alignItems":"center","borderRight":f"1px solid {BORDER}",
        }),
        html.Div(value, style={
            "color":TEXT,"fontSize":"0.97rem","padding":"14px 20px",
            "display":"flex","alignItems":"center",
        }),
    ])

def roadmap_item(num, text):
    return html.Div(style={"display":"flex","gap":"16px","alignItems":"flex-start"}, children=[
        html.Div(num, style={
            "background":rgba(YELLOW,0.15),"color":YELLOW,
            "borderRadius":"50%","width":"28px","height":"28px",
            "display":"flex","alignItems":"center","justifyContent":"center",
            "fontWeight":700,"fontSize":"0.9rem","flexShrink":"0","marginTop":"1px",
            "boxShadow":f"0 0 10px {rgba(YELLOW,0.25)}",
        }),
        html.P(text, style={"color":TEXT,"fontSize":"0.95rem","lineHeight":"1.6","margin":0}),
    ])

def stat_chip(value, label, color):
    return html.Div(style={
        **tinted_glass(color, alpha_bg=0.08, alpha_border=0.22),
        "padding":"14px 22px","textAlign":"center",
    }, children=[
        html.Div(value, style={"color":color,"fontSize":"1.7rem","fontWeight":700,
                               "lineHeight":"1.1","textShadow":f"0 0 20px {rgba(color,0.4)}"}),
        html.Div(label, style={"color":MUTED,"fontSize":"0.78rem","marginTop":"4px"}),
    ])

# ── slides ─────────────────────────────────────────────────────────────────
slides = [
    # ── SLIDE 0 — COVER ──────────────────────────────────────────────────
    html.Div(id="slide-0", style={**SLIDE_BASE}, children=[
        html.Div(style={"height":"3px",
                        "background":f"linear-gradient(90deg,{BLUE},{GREEN},{PURPLE})",
                        "marginBottom":"44px","borderRadius":"2px",
                        "boxShadow":f"0 0 24px {rgba(BLUE,0.35)}"}),
        html.Div(style={"display":"flex","justifyContent":"space-between",
                        "alignItems":"flex-start","marginBottom":"28px"}, children=[
            html.Div([
                html.H1("European Stock Market\nDirection Prediction",
                        style={"color":TEXT,"fontSize":"2.9rem","fontWeight":700,
                               "margin":"0 0 12px","lineHeight":"1.15","whiteSpace":"pre-line"}),
                html.Div(style={"display":"flex","gap":"14px","alignItems":"center"}, children=[
                    html.Span("Supervised Machine Learning",
                              style={"color":BLUE,"fontSize":"1.05rem","fontWeight":600}),
                    html.Span("│", style={"color":BORDER,"fontSize":"1.2rem"}),
                    html.Span("Public · GitHub",
                              style={"color":MUTED,"fontSize":"1.05rem"}),
                ]),
            ]),
            html.Div(style={"display":"flex","gap":"12px","paddingTop":"4px"}, children=[
                stat_chip("~2,500", "trading days", BLUE),
                stat_chip("8",      "ML features",  GREEN),
                stat_chip("4",      "models tested", PURPLE),
            ]),
        ]),
        html.Div(style={"height":"1px",
                        "background":f"linear-gradient(90deg,{rgba(BLUE,0.6)},transparent)",
                        "marginBottom":"28px"}),
        html.Div([
            cover_row("Problem Type",  "Binary Classification — Predict market direction (UP / DOWN)"),
            cover_row("Primary Index", "STOXX Europe 600 (^STOXX)"),
            cover_row("Time Window",   "10 years: January 2014 — December 2024"),
            cover_row("End User",      "Portfolio manager with European equity exposure"),
            cover_row("Baseline",      "MA50/200 Golden Cross + RSI filter  (~52–58% accuracy)"),
        ], style={"maxWidth":"900px"}),
    ]),

    # ── SLIDE 1 — PRICE CHART ────────────────────────────────────────────
    html.Div(id="slide-1", style={**SLIDE_BASE}, children=[
        *heading("Can We Predict Market Direction?",
                 "10 years of STOXX Europe 600 — 2,062 training days (2014–2022), "
                 "500 unseen test days (2023–2024)"),
        dcc.Graph(figure=FIG_PRICE, config={"scrollZoom":True}, style={"height":CHART_H}),
    ]),

    # ── SLIDE 2 — BASELINE ───────────────────────────────────────────────
    html.Div(id="slide-2", style={**SLIDE_BASE}, children=[
        *heading("The Starting Point: A Rule Any Analyst Knows",
                 "MA50 > MA200 and RSI < 70 → predict UP  —  popular, simple, barely better than random"),
        dcc.Graph(figure=FIG_BASELINE, config=GCFG, style={"height":CHART_H}),
    ]),

    # ── SLIDE 3 — FEATURE IMPORTANCE ─────────────────────────────────────
    html.Div(id="slide-3", style={**SLIDE_BASE}, children=[
        *heading("What the Model Uses",
                 "Random Forest ranked these 8 signals by predictive power"),
        dcc.Graph(figure=FIG_IMPORTANCE, config=GCFG, style={"height":CHART_H}),
    ]),

    # ── SLIDE 4 — MODEL COMPARISON ───────────────────────────────────────
    html.Div(id="slide-4", style={**SLIDE_BASE}, children=[
        *heading("The Result: A Genuine Edge",
                 "499 live trading days, 2023–2024 — data the model never saw during training"),
        dcc.Graph(figure=FIG_COMPARISON, config=GCFG, style={"height":CHART_H}),
    ]),

    # ── SLIDE 5 — HOW TO USE THE SIGNAL ──────────────────────────────────
    html.Div(id="slide-5", style={**SLIDE_BASE}, children=[
        *heading("How to Use the Signal",
                 "Model probability (0–1) drives position sizing — not a binary on/off switch"),
        html.Div([
            html.Div([
                quad_card("High Confidence UP  (p > 0.60)",    "Overweight", GREEN,
                           "Add to long position — model and portfolio view align"),
                quad_card("Low Confidence UP  (0.50 < p ≤ 0.60)", "Hold", BLUE,
                           "Maintain current exposure — insufficient edge to act"),
            ], style={"display":"flex"}),
            html.Div([
                quad_card("Low Confidence DOWN  (0.40 ≤ p ≤ 0.50)", "Underweight", YELLOW,
                           "Trim long exposure — signal is weakening"),
                quad_card("High Confidence DOWN  (p < 0.40)", "Hedge", RED,
                           "Defensive positioning or partial hedge"),
            ], style={"display":"flex"}),
            html.Div(style={**GLASS,"padding":"18px 28px","marginTop":"20px","textAlign":"center"}, children=[
                html.P("“Four points of accuracy, applied consistently over two years of live data "
                       "— that’s a systematic edge on top of your existing view.”",
                       style={"color":MUTED,"fontStyle":"italic","margin":0,"fontSize":"1rem"}),
            ]),
        ]),
    ]),

    # ── SLIDE 6 — CONCLUSION ─────────────────────────────────────────────
    html.Div(id="slide-6", style={**SLIDE_BASE}, children=[
        *heading("Conclusion — Using Both Together",
                 "Two models, one signal: direction from Random Forest · confidence weight from XGBoost"),
        html.Div(style={"display":"flex","gap":"20px","marginBottom":"24px"}, children=[
            html.Div(style={
                **tinted_glass(GREEN, alpha_bg=0.08, alpha_border=0.28),
                "flex":"1","padding":"28px 26px",
            }, children=[
                html.Div(style={"display":"flex","alignItems":"center","gap":"10px","marginBottom":"14px"}, children=[
                    html.Div(style={"width":"10px","height":"10px","borderRadius":"50%",
                                    "background":GREEN,"flexShrink":"0",
                                    "boxShadow":f"0 0 10px {rgba(GREEN,0.6)}"}),
                    html.Span("Random Forest",
                              style={"color":GREEN,"fontWeight":700,"fontSize":"1.0rem",
                                     "textTransform":"uppercase","letterSpacing":"0.05em"}),
                    html.Span("· Directional Filter",
                              style={"color":MUTED,"fontSize":"0.85rem","marginLeft":"4px"}),
                ]),
                html.P("Higher test accuracy (55.0%), consistent performance across sub-periods, "
                       "and avoids false confidence — it tells you which way, not how loud.",
                       style={"color":TEXT,"fontSize":"0.96rem","lineHeight":"1.65","margin":0}),
            ]),
            html.Div(style={
                **tinted_glass(BLUE, alpha_bg=0.08, alpha_border=0.28),
                "flex":"1","padding":"28px 26px",
            }, children=[
                html.Div(style={"display":"flex","alignItems":"center","gap":"10px","marginBottom":"14px"}, children=[
                    html.Div(style={"width":"10px","height":"10px","borderRadius":"50%",
                                    "background":BLUE,"flexShrink":"0",
                                    "boxShadow":f"0 0 10px {rgba(BLUE,0.6)}"}),
                    html.Span("XGBoost",
                              style={"color":BLUE,"fontWeight":700,"fontSize":"1.0rem",
                                     "textTransform":"uppercase","letterSpacing":"0.05em"}),
                    html.Span("· Confidence Weight",
                              style={"color":MUTED,"fontSize":"0.85rem","marginLeft":"4px"}),
                ]),
                html.P("Best probability calibration (AUC 53.66%). When p > 0.60, the signal "
                       "is worth sizing up on. Use it to scale position size, not to override direction.",
                       style={"color":TEXT,"fontSize":"0.96rem","lineHeight":"1.65","margin":0}),
            ]),
        ]),
        html.Div(style={**GLASS,"padding":"28px 32px"}, children=[
            html.Div(style={"display":"flex","alignItems":"center","gap":"10px","marginBottom":"20px"}, children=[
                html.Div(style={"width":"3px","height":"20px","background":YELLOW,
                                "borderRadius":"2px","boxShadow":f"0 0 8px {rgba(YELLOW,0.5)}"}),
                html.Span("Future Roadmap",
                          style={"color":YELLOW,"fontWeight":700,"fontSize":"0.95rem",
                                 "textTransform":"uppercase","letterSpacing":"0.06em"}),
            ]),
            html.Div(style={"display":"flex","flexDirection":"column","gap":"14px"}, children=[
                roadmap_item("1",
                    "Collect new out-of-sample data (2025 onward) as a fresh holdout — "
                    "keep it untouched until the next model iteration."),
                roadmap_item("2",
                    "Add macro and regime features: VIX, yield curve, credit spreads. "
                    "The signal ceiling is a feature problem, not a model problem."),
                roadmap_item("3",
                    "Evaluate stacking as one of several new model candidates on the clean holdout — "
                    "only after steps 1 and 2 are complete."),
            ]),
        ]),
    ]),
]

# ── app ────────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, title="STOXX 600 — Signal Demo")
app.index_string = """<!DOCTYPE html>
<html>
<head>
{%metas%}
<title>{%title%}</title>
{%favicon%}
{%css%}
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: """ + BG + """; }
  #btn-prev, #btn-next {
    background: rgba(255,255,255,0.07);
    color: """ + TEXT + """;
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 6px;
    padding: 7px 22px;
    cursor: pointer;
    font-size: 0.9rem;
    font-family: Inter, system-ui, sans-serif;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    transition: background 0.15s, box-shadow 0.15s;
  }
  #btn-prev:hover, #btn-next:hover {
    background: rgba(255,255,255,0.13);
    box-shadow: 0 0 12px rgba(88,166,255,0.18);
  }
</style>
</head>
<body>
{%app_entry%}
<footer>
{%config%}
{%scripts%}
{%renderer%}
</footer>
</body>
</html>"""

N   = 7

app.layout = html.Div(
    style={"background":BG,"minHeight":"100vh","fontFamily":"Inter, system-ui, sans-serif"},
    children=[
        dcc.Store(id="idx", data=0),
        *slides,
        html.Div(style={
            "position":"fixed","bottom":0,"left":0,"right":0,"height":"52px",
            "background":"rgba(8,12,20,0.72)",
            "backdropFilter":_BLUR,"WebkitBackdropFilter":_BLUR,
            "borderTop":f"1px solid {BORDER}",
            "display":"flex","alignItems":"center","justifyContent":"center",
            "gap":"20px","zIndex":100,
        }, children=[
            html.Button("← Prev", id="btn-prev", n_clicks=0),
            html.Span(id="counter", style={"color":MUTED,"minWidth":"55px","textAlign":"center"}),
            html.Button("Next →", id="btn-next", n_clicks=0),
        ]),
    ]
)

@app.callback(
    Output("idx","data"),
    Input("btn-prev","n_clicks"), Input("btn-next","n_clicks"),
    State("idx","data"), prevent_initial_call=True,
)
def navigate(_, __, current):
    return max(0, current-1) if ctx.triggered_id == "btn-prev" else min(N-1, current+1)

@app.callback(
    [Output(f"slide-{i}","style") for i in range(N)] + [Output("counter","children")],
    Input("idx","data"),
)
def show_slide(idx):
    styles = [{**SLIDE_BASE,"display":"block" if i==idx else "none"} for i in range(N)]
    return styles + [f"{idx+1} / {N}"]

app.clientside_callback(
    """function(id){
        document.addEventListener('keydown',function(e){
            if(e.key==='ArrowRight'||e.key==='ArrowDown') document.getElementById('btn-next').click();
            else if(e.key==='ArrowLeft'||e.key==='ArrowUp') document.getElementById('btn-prev').click();
        });return id;}""",
    Output("btn-next","title"), Input("btn-next","id"),
)

if __name__ == "__main__":
    app.run(debug=False, port=8050)
