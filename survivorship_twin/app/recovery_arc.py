"""
Recovery Arc — Interactive Survivorship Dashboard.

Six-tab Dash application providing a clinician/patient-facing view of the
SurvivorshipTwin digital twin:

  Tab 1 – Patient Twin    : summary demographics, disease state, treatment history
  Tab 2 – Recovery Arc    : 3-band interactive timeline (risk · side-effects · QoL)
  Tab 3 – Side-Effect Atlas: spider plot of late-effect domain severities
  Tab 4 – Quality of Life : domain trajectories with uncertainty bands
  Tab 5 – Care Plan       : auto-generated survivorship care plan document
  Tab 6 – Cohort Ops      : population-level analytics (when loaded)

Design language: deep slate/navy palette, soft accent colours, no clutter.
"""

from __future__ import annotations

import json
from typing import Optional

import numpy as np

try:
    import dash
    from dash import dcc, html, Input, Output, State, callback_context
    import plotly.graph_objects as go
    import plotly.express as px
    DASH_AVAILABLE = True
except ImportError:
    DASH_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════
# Colour palette
# ═══════════════════════════════════════════════════════════════════

PALETTE = {
    "bg":              "#0F1923",
    "card_bg":         "#1A2733",
    "card_border":     "#2A3F50",
    "text":            "#E0E6EB",
    "text_muted":      "#8899A6",
    "accent_teal":     "#00BFA6",
    "accent_coral":    "#FF6B6B",
    "accent_amber":    "#FFB74D",
    "accent_lavender": "#B39DDB",
    "accent_sky":      "#4FC3F7",
    "risk_low":        "#4CAF50",
    "risk_mid":        "#FFC107",
    "risk_high":       "#F44336",
    "grid":            "#1E3040",
}


# ═══════════════════════════════════════════════════════════════════
# Plotly figure defaults
# ═══════════════════════════════════════════════════════════════════

def _base_layout(**overrides) -> dict:
    layout = dict(
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["bg"],
        font=dict(family="Inter, sans-serif", color=PALETTE["text"], size=12),
        margin=dict(l=50, r=20, t=40, b=40),
        xaxis=dict(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"]),
        yaxis=dict(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"]),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    layout.update(overrides)
    return layout


# ═══════════════════════════════════════════════════════════════════
# Plot builders
# ═══════════════════════════════════════════════════════════════════

def build_recovery_arc_figure(
    months: list[float],
    recurrence_risk: list[float],
    side_effect_burden: list[float],
    qol_score: list[float],
    uncertainty_low: Optional[list[float]] = None,
    uncertainty_high: Optional[list[float]] = None,
) -> "go.Figure":
    """Three-band timeline: recurrence risk, side-effect burden, QoL."""
    fig = go.Figure()

    # Recurrence risk band (top)
    fig.add_trace(go.Scatter(
        x=months, y=recurrence_risk,
        mode="lines", name="Recurrence risk",
        line=dict(color=PALETTE["accent_coral"], width=2),
        yaxis="y3",
    ))

    # Side-effect burden (middle)
    fig.add_trace(go.Scatter(
        x=months, y=side_effect_burden,
        mode="lines", name="Side-effect burden",
        line=dict(color=PALETTE["accent_amber"], width=2),
        yaxis="y2",
    ))

    # QoL band (bottom)
    fig.add_trace(go.Scatter(
        x=months, y=qol_score,
        mode="lines", name="Quality of Life",
        line=dict(color=PALETTE["accent_teal"], width=2.5),
    ))
    if uncertainty_low and uncertainty_high:
        fig.add_trace(go.Scatter(
            x=months + months[::-1],
            y=uncertainty_high + uncertainty_low[::-1],
            fill="toself",
            fillcolor="rgba(0,191,166,0.12)",
            line=dict(width=0),
            name="QoL uncertainty",
            showlegend=False,
        ))

    fig.update_layout(
        **_base_layout(
            title="Recovery Arc — 3-Band Timeline",
            xaxis_title="Months post-treatment",
            yaxis=dict(title="QoL (T-score)", domain=[0.0, 0.30],
                       gridcolor=PALETTE["grid"]),
            yaxis2=dict(title="SE burden", domain=[0.36, 0.64],
                        gridcolor=PALETTE["grid"],
                        anchor="free", overlaying=None, side="left"),
            yaxis3=dict(title="Recurrence %", domain=[0.70, 1.0],
                        gridcolor=PALETTE["grid"],
                        anchor="free", overlaying=None, side="left"),
            height=500,
        )
    )
    return fig


def build_side_effect_spider(
    domains: list[str],
    severity_grades: list[float],
    population_avg: Optional[list[float]] = None,
) -> "go.Figure":
    """Radar/spider chart of late-effect domain severities."""
    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=severity_grades + [severity_grades[0]],
        theta=domains + [domains[0]],
        fill="toself",
        fillcolor="rgba(255,107,107,0.18)",
        line=dict(color=PALETTE["accent_coral"], width=2),
        name="Patient",
    ))
    if population_avg:
        fig.add_trace(go.Scatterpolar(
            r=population_avg + [population_avg[0]],
            theta=domains + [domains[0]],
            fill="toself",
            fillcolor="rgba(79,195,247,0.10)",
            line=dict(color=PALETTE["accent_sky"], width=1, dash="dash"),
            name="Cohort average",
        ))

    fig.update_layout(**_base_layout(
        title="Side-Effect Atlas",
        polar=dict(
            bgcolor=PALETTE["bg"],
            radialaxis=dict(
                gridcolor=PALETTE["grid"], linecolor=PALETTE["grid"],
                range=[0, 4], tickvals=[0, 1, 2, 3, 4],
                ticktext=["0", "1", "2", "3", "4"],
            ),
            angularaxis=dict(gridcolor=PALETTE["grid"], linecolor=PALETTE["grid"]),
        ),
        height=450,
    ))
    return fig


def build_qol_trajectory_figure(
    months: list[float],
    physical: list[float],
    mental: list[float],
    social: list[float],
) -> "go.Figure":
    """Quality-of-life domain trajectories with optional uncertainty."""
    fig = go.Figure()

    for values, name, colour in [
        (physical, "Physical", PALETTE["accent_teal"]),
        (mental,   "Mental",   PALETTE["accent_lavender"]),
        (social,   "Social",   PALETTE["accent_sky"]),
    ]:
        fig.add_trace(go.Scatter(
            x=months, y=values,
            mode="lines+markers", name=name,
            line=dict(color=colour, width=2),
            marker=dict(size=5),
        ))

    fig.update_layout(**_base_layout(
        title="Quality-of-Life Trajectories",
        xaxis_title="Months post-treatment",
        yaxis_title="T-score",
        height=400,
    ))
    return fig


def build_care_plan_table(recommendations: list[dict]) -> "html.Div":
    """Render care plan recommendations as a styled HTML table."""
    urgency_colors = {
        "routine": PALETTE["risk_low"],
        "elevated": PALETTE["risk_mid"],
        "urgent": PALETTE["risk_high"],
    }

    rows = []
    for r in recommendations:
        color = urgency_colors.get(r.get("urgency", "routine"), PALETTE["text"])
        rows.append(html.Tr([
            html.Td(
                html.Span("●", style={"color": color, "fontSize": "18px"}),
                style={"width": "30px", "textAlign": "center"},
            ),
            html.Td(r.get("title", ""), style={"fontWeight": "600"}),
            html.Td(r.get("category", "")),
            html.Td(r.get("body", "")[:120]),
            html.Td(r.get("referral_specialty", "") or "—"),
        ], style={"borderBottom": f"1px solid {PALETTE['card_border']}"}))

    return html.Table(
        [
            html.Thead(html.Tr([
                html.Th(""),
                html.Th("Recommendation"),
                html.Th("Category"),
                html.Th("Summary"),
                html.Th("Referral"),
            ], style={"borderBottom": f"2px solid {PALETTE['card_border']}"})),
            html.Tbody(rows),
        ],
        style={
            "width": "100%",
            "borderCollapse": "collapse",
            "color": PALETTE["text"],
            "fontSize": "13px",
        },
    )


# ═══════════════════════════════════════════════════════════════════
# Dash App Factory
# ═══════════════════════════════════════════════════════════════════

def create_app(
    twin_model=None,
    care_composer=None,
    debug: bool = False,
) -> "dash.Dash":
    """
    Create and return the Recovery Arc Dash application.

    Args:
        twin_model:    loaded SurvivorshipTwinModel (or None for demo mode)
        care_composer: CarePlanComposer instance
        debug:         Dash debug mode
    """
    if not DASH_AVAILABLE:
        raise ImportError("dash and plotly are required: pip install dash plotly")

    app = dash.Dash(
        __name__,
        title="Recovery Arc — SurvivorshipTwin",
        suppress_callback_exceptions=True,
    )

    # ── Styles ──
    card_style = {
        "backgroundColor": PALETTE["card_bg"],
        "border": f"1px solid {PALETTE['card_border']}",
        "borderRadius": "8px",
        "padding": "20px",
        "marginBottom": "16px",
    }

    tab_style = {
        "backgroundColor": PALETTE["bg"],
        "color": PALETTE["text_muted"],
        "border": "none",
        "padding": "12px 24px",
    }
    tab_selected = {
        **tab_style,
        "color": PALETTE["accent_teal"],
        "borderBottom": f"2px solid {PALETTE['accent_teal']}",
    }

    # ── Layout ──
    app.layout = html.Div(
        style={
            "backgroundColor": PALETTE["bg"],
            "minHeight": "100vh",
            "fontFamily": "Inter, -apple-system, sans-serif",
            "color": PALETTE["text"],
            "padding": "24px",
        },
        children=[
            # Header
            html.Div([
                html.H1(
                    "Recovery Arc",
                    style={"color": PALETTE["accent_teal"], "marginBottom": "4px"},
                ),
                html.P(
                    "SurvivorshipTwin Digital Twin Explorer",
                    style={"color": PALETTE["text_muted"], "marginTop": "0"},
                ),
            ], style={"marginBottom": "24px"}),

            # Patient selector
            html.Div([
                html.Label("Patient ID", style={"color": PALETTE["text_muted"]}),
                dcc.Input(
                    id="patient-id-input",
                    type="text",
                    placeholder="Enter patient ID…",
                    style={
                        "backgroundColor": PALETTE["card_bg"],
                        "border": f"1px solid {PALETTE['card_border']}",
                        "color": PALETTE["text"],
                        "padding": "8px 12px",
                        "borderRadius": "4px",
                        "width": "300px",
                        "marginRight": "12px",
                    },
                ),
                html.Button(
                    "Load Twin",
                    id="load-twin-btn",
                    style={
                        "backgroundColor": PALETTE["accent_teal"],
                        "color": "#fff",
                        "border": "none",
                        "padding": "8px 20px",
                        "borderRadius": "4px",
                        "cursor": "pointer",
                    },
                ),
            ], style={**card_style, "display": "flex", "alignItems": "center", "gap": "12px"}),

            # Tabs
            dcc.Tabs(
                id="main-tabs",
                value="tab-twin",
                children=[
                    dcc.Tab(label="Patient Twin", value="tab-twin",
                            style=tab_style, selected_style=tab_selected),
                    dcc.Tab(label="Recovery Arc", value="tab-arc",
                            style=tab_style, selected_style=tab_selected),
                    dcc.Tab(label="Side-Effect Atlas", value="tab-se",
                            style=tab_style, selected_style=tab_selected),
                    dcc.Tab(label="Quality of Life", value="tab-qol",
                            style=tab_style, selected_style=tab_selected),
                    dcc.Tab(label="Care Plan", value="tab-cp",
                            style=tab_style, selected_style=tab_selected),
                    dcc.Tab(label="Cohort Ops", value="tab-cohort",
                            style=tab_style, selected_style=tab_selected),
                ],
                style={"marginBottom": "20px"},
            ),

            # Tab content
            html.Div(id="tab-content"),

            # Hidden store for twin simulation results
            dcc.Store(id="twin-results-store", data=None),
        ],
    )

    # ── Callbacks ──

    @app.callback(
        Output("twin-results-store", "data"),
        Input("load-twin-btn", "n_clicks"),
        State("patient-id-input", "value"),
        prevent_initial_call=True,
    )
    def load_twin(n_clicks, patient_id):
        """Generate or load twin simulation for a patient."""
        if not patient_id:
            return None

        # Demo data when no model is loaded
        np.random.seed(hash(patient_id) % (2**31))
        months = list(range(0, 61, 3))

        recurrence_base = np.random.uniform(0.05, 0.35)
        recurrence = [max(0, recurrence_base * np.exp(-0.02 * m) + np.random.normal(0, 0.02))
                      for m in months]

        se_base = np.random.uniform(0.3, 0.8)
        se_burden = [max(0, se_base * np.exp(-0.015 * m) + np.random.normal(0, 0.05))
                     for m in months]

        qol_base = np.random.uniform(35, 45)
        qol = [min(60, qol_base + 0.3 * m + np.random.normal(0, 2))
               for m in months]

        domains = ["cardiac", "endocrine", "neuropathy", "fatigue",
                   "cognitive", "bone", "lymphedema", "sexual"]
        severities = [float(np.random.choice([0, 1, 2, 3], p=[0.3, 0.3, 0.25, 0.15]))
                      for _ in domains]
        pop_avg = [1.2] * len(domains)

        physical = [min(60, qol_base + 0.35 * m + np.random.normal(0, 1.5))
                    for m in months]
        mental = [min(60, (qol_base - 2) + 0.25 * m + np.random.normal(0, 1.5))
                  for m in months]
        social = [min(60, (qol_base - 4) + 0.20 * m + np.random.normal(0, 2))
                  for m in months]

        recommendations = [
            {"title": "Annual mammogram", "category": "surveillance",
             "urgency": "routine", "body": "Continue annual screening mammography.",
             "referral_specialty": None},
            {"title": "Cardiac monitoring", "category": "referral",
             "urgency": "elevated", "body": "Anthracycline exposure — annual echocardiogram.",
             "referral_specialty": "cardio-oncology"},
            {"title": "Fatigue management", "category": "rehabilitation",
             "urgency": "elevated", "body": "Structured exercise + sleep hygiene program.",
             "referral_specialty": "rehabilitation medicine"},
        ]

        return {
            "patient_id": patient_id,
            "months": months,
            "recurrence": recurrence,
            "se_burden": se_burden,
            "qol": qol,
            "domains": domains,
            "severities": severities,
            "pop_avg": pop_avg,
            "physical": physical,
            "mental": mental,
            "social": social,
            "recommendations": recommendations,
        }

    @app.callback(
        Output("tab-content", "children"),
        Input("main-tabs", "value"),
        Input("twin-results-store", "data"),
    )
    def render_tab(tab_value, twin_data):
        """Render active tab content."""

        if twin_data is None:
            return html.Div(
                "Load a patient to begin.",
                style={"color": PALETTE["text_muted"], "textAlign": "center",
                       "marginTop": "60px", "fontSize": "16px"},
            )

        if tab_value == "tab-twin":
            return _render_patient_twin(twin_data, card_style)
        elif tab_value == "tab-arc":
            return _render_recovery_arc(twin_data, card_style)
        elif tab_value == "tab-se":
            return _render_side_effect_atlas(twin_data, card_style)
        elif tab_value == "tab-qol":
            return _render_qol(twin_data, card_style)
        elif tab_value == "tab-cp":
            return _render_care_plan(twin_data, card_style)
        elif tab_value == "tab-cohort":
            return _render_cohort_ops(twin_data, card_style)
        return html.Div()

    return app


# ═══════════════════════════════════════════════════════════════════
# Tab renderers
# ═══════════════════════════════════════════════════════════════════

def _stat_card(label: str, value: str, color: str = PALETTE["text"]) -> "html.Div":
    return html.Div([
        html.Div(label, style={"color": PALETTE["text_muted"], "fontSize": "12px"}),
        html.Div(value, style={"color": color, "fontSize": "24px", "fontWeight": "700"}),
    ], style={
        "backgroundColor": PALETTE["card_bg"],
        "border": f"1px solid {PALETTE['card_border']}",
        "borderRadius": "8px",
        "padding": "16px",
        "minWidth": "140px",
    })


def _render_patient_twin(data: dict, card_style: dict):
    risk = data["recurrence"][-1] if data["recurrence"] else 0
    risk_color = (PALETTE["risk_low"] if risk < 0.10
                  else PALETTE["risk_mid"] if risk < 0.25
                  else PALETTE["risk_high"])

    from dash import html
    return html.Div([
        html.H3("Patient Digital Twin", style={"color": PALETTE["accent_teal"]}),
        html.Div([
            _stat_card("Patient ID", data["patient_id"]),
            _stat_card("Timeline", f'{data["months"][-1]} mo'),
            _stat_card("Current Recurrence Risk",
                       f'{risk:.1%}', risk_color),
            _stat_card("QoL (latest)",
                       f'{data["qol"][-1]:.0f}', PALETTE["accent_teal"]),
        ], style={"display": "flex", "gap": "16px", "flexWrap": "wrap"}),
    ], style=card_style)


def _render_recovery_arc(data: dict, card_style: dict):
    from dash import dcc, html
    fig = build_recovery_arc_figure(
        data["months"], data["recurrence"], data["se_burden"], data["qol"]
    )
    return html.Div([
        html.H3("Recovery Arc", style={"color": PALETTE["accent_teal"]}),
        dcc.Graph(figure=fig, config={"displayModeBar": False}),
    ], style=card_style)


def _render_side_effect_atlas(data: dict, card_style: dict):
    from dash import dcc, html
    fig = build_side_effect_spider(
        data["domains"], data["severities"], data.get("pop_avg")
    )
    return html.Div([
        html.H3("Side-Effect Atlas", style={"color": PALETTE["accent_coral"]}),
        dcc.Graph(figure=fig, config={"displayModeBar": False}),
    ], style=card_style)


def _render_qol(data: dict, card_style: dict):
    from dash import dcc, html
    fig = build_qol_trajectory_figure(
        data["months"], data["physical"], data["mental"], data["social"]
    )
    return html.Div([
        html.H3("Quality-of-Life Trajectories",
                 style={"color": PALETTE["accent_lavender"]}),
        dcc.Graph(figure=fig, config={"displayModeBar": False}),
    ], style=card_style)


def _render_care_plan(data: dict, card_style: dict):
    from dash import html
    table = build_care_plan_table(data.get("recommendations", []))
    return html.Div([
        html.H3("Dynamic Survivorship Care Plan",
                 style={"color": PALETTE["accent_amber"]}),
        table,
    ], style=card_style)


def _render_cohort_ops(data: dict, card_style: dict):
    from dash import html
    return html.Div([
        html.H3("Cohort Operations", style={"color": PALETTE["accent_sky"]}),
        html.P(
            "Population-level analytics will appear here when a cohort dataset "
            "is loaded.  Run inference on a full cohort to enable comparative "
            "views, risk stratification histograms, and outcome distributions.",
            style={"color": PALETTE["text_muted"]},
        ),
    ], style=card_style)
