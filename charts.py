"""
Plotly builders for the dashboard and the README figures.

Every figure is built here rather than in the app, so the same code produces
what the browser shows and what ``make_docs.py`` exports to ``docs/``. Layout
always goes through :func:`theme.layout`, which merges nested dicts, so no
keyword is ever passed to ``update_layout`` twice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import theme
from pump_core import CHANNEL_LABELS, NORMAL_BANDS, REFERENCE_VALUES, UNITS
from simulator import FAULT_LABELS, curve_pressure

#: One colour per class, fixed everywhere in the project.
STATUS_COLORS = {
    FAULT_LABELS["normal"]: theme.EMERALD,
    FAULT_LABELS["cavitation"]: theme.STEEL,
    FAULT_LABELS["bearing_wear"]: theme.GOLD,
    FAULT_LABELS["impeller_wear"]: theme.LILAC,
    FAULT_LABELS["seal_leakage"]: theme.ROSE,
}


def trend_chart(frame: pd.DataFrame, channel: str, show_band: bool = True) -> go.Figure:
    """One channel over time, with its illustrative band and reference value."""
    figure = go.Figure()
    low, high = NORMAL_BANDS[channel]

    if show_band and not frame.empty:
        figure.add_hrect(
            y0=low,
            y1=high,
            line_width=0,
            fillcolor=theme.EMERALD,
            opacity=0.07,
            annotation_text=f"illustrative band {low:g}-{high:g}",
            annotation_position="top left",
            annotation_font=dict(size=9, color=theme.INK_MUTED),
        )
        figure.add_hline(
            y=REFERENCE_VALUES[channel],
            line=dict(color=theme.INK_MUTED, width=1, dash="dot"),
        )

    figure.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame[channel],
            mode="lines",
            name=CHANNEL_LABELS.get(channel, channel),
            line=dict(color=theme.EMERALD, width=1.6),
            hovertemplate="%{x|%d %b %H:%M}<br>%{y:.2f} " + UNITS.get(channel, "") + "<extra></extra>",
        )
    )
    figure.update_layout(
        **theme.layout(
            height=240,
            showlegend=False,
            title=dict(
                text=f"{CHANNEL_LABELS.get(channel, channel)} ({UNITS.get(channel, '')})",
                font=dict(size=12, color=theme.INK_SOFT),
            ),
            yaxis=dict(title=None),
        )
    )
    return figure


def severity_chart(frame: pd.DataFrame) -> go.Figure:
    """Ground-truth severity over an episode, for the simulated dataset only."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame["severity"],
            mode="lines",
            name="simulated severity",
            line=dict(color=theme.GOLD, width=2),
            fill="tozeroy",
            fillcolor="rgba(230,185,74,0.12)",
            hovertemplate="%{x|%d %b %H:%M}<br>severity %{y:.2f}<extra></extra>",
        )
    )
    figure.update_layout(
        **theme.layout(
            height=190,
            showlegend=False,
            title=dict(
                text="Simulated degradation severity (ground truth, not measured)",
                font=dict(size=12, color=theme.GOLD),
            ),
            yaxis=dict(range=[0, 1.05], title=None),
        )
    )
    return figure


def pump_curve_chart(frame: pd.DataFrame, highlight: pd.Series | None = None) -> go.Figure:
    """Operating points against the reference curve, coloured by class.

    The clearest single picture of why the faults are separable: a worn
    hydraulic end drops below the curve, a bearing fault stays on it.
    """
    # Zoom to where the asset actually runs; the shut-off end of the curve
    # carries no data and would squeeze every point into one corner.
    low = float(frame["flow_gpm"].min()) - 15.0
    high = float(frame["flow_gpm"].max()) + 15.0
    flows = np.linspace(low, high, 200)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=flows,
            y=curve_pressure(flows),
            mode="lines",
            name="reference pump curve",
            line=dict(color=theme.INK_MUTED, width=2, dash="dash"),
            hoverinfo="skip",
        )
    )

    for status, group in frame.groupby("status"):
        sample = group.sample(min(len(group), 400), random_state=0)
        figure.add_trace(
            go.Scatter(
                x=sample["flow_gpm"],
                y=sample["pressure_psi"],
                mode="markers",
                name=status,
                marker=dict(size=4, color=STATUS_COLORS.get(status, theme.INK_SOFT), opacity=0.55),
                hovertemplate=status + "<br>%{x:.0f} gpm, %{y:.0f} psi<extra></extra>",
            )
        )

    if highlight is not None:
        figure.add_trace(
            go.Scatter(
                x=[highlight["flow_gpm"]],
                y=[highlight["pressure_psi"]],
                mode="markers",
                name="selected reading",
                marker=dict(size=15, color=theme.INK, symbol="x", line=dict(width=2)),
            )
        )

    figure.update_layout(
        **theme.layout(
            height=380,
            title=dict(text="Operating point against the reference curve", font=dict(size=13, color=theme.INK)),
            xaxis=dict(title="Flow (gpm)", range=[low, high]),
            yaxis=dict(
                title="Discharge pressure (psi)",
                range=[
                    float(frame["pressure_psi"].min()) - 6.0,
                    max(float(frame["pressure_psi"].max()), float(curve_pressure(low))) + 6.0,
                ],
            ),
            legend=dict(orientation="h", y=-0.18),
        )
    )
    return figure


def split_comparison_chart(table: pd.DataFrame) -> go.Figure:
    """Random row split against held-out episodes, per model."""
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=table["model"],
            y=table["random_row_split_accuracy"],
            name="random row split (leaky)",
            marker_color=theme.GOLD,
            hovertemplate="%{x}<br>%{y:.3f}<extra>random row split</extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=table["model"],
            y=table["held_out_episode_accuracy"],
            name="held-out episodes (honest)",
            marker_color=theme.EMERALD,
            error_y=dict(type="data", array=table["held_out_episode_std"], color=theme.INK_MUTED, width=4),
            hovertemplate="%{x}<br>%{y:.3f}<extra>held-out episodes</extra>",
        )
    )
    figure.update_layout(
        **theme.layout(
            height=360,
            barmode="group",
            title=dict(
                text="Accuracy is overstated when rows from one episode are split",
                font=dict(size=13, color=theme.INK),
            ),
            yaxis=dict(title="Accuracy", range=[0, 1.05]),
            xaxis=dict(title=None),
            legend=dict(orientation="h", y=-0.16),
        )
    )
    return figure


def severity_recall_chart(table: pd.DataFrame) -> go.Figure:
    """Detection recall by how far the fault had progressed."""
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=table["severity_band"].astype(str),
            y=table["recall"],
            name="flagged as a fault",
            marker_color=theme.EMERALD,
            hovertemplate="severity %{x}<br>recall %{y:.3f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=table["severity_band"].astype(str),
            y=table["type_accuracy"],
            name="correct fault type",
            marker_color=theme.STEEL,
            hovertemplate="severity %{x}<br>type accuracy %{y:.3f}<extra></extra>",
        )
    )
    figure.update_layout(
        **theme.layout(
            height=340,
            barmode="group",
            title=dict(
                text="Early degradation is the hard part",
                font=dict(size=13, color=theme.INK),
            ),
            xaxis=dict(title="Simulated severity band"),
            yaxis=dict(title="Share of fault samples", range=[0, 1.05]),
            legend=dict(orientation="h", y=-0.2),
        )
    )
    return figure


def confusion_chart(matrix: pd.DataFrame) -> go.Figure:
    """Row-normalised confusion matrix from held-out episodes."""
    normalised = matrix.div(matrix.sum(axis=1).replace(0, np.nan), axis=0)
    figure = go.Figure(
        go.Heatmap(
            z=normalised.to_numpy(),
            x=list(normalised.columns),
            y=list(normalised.index),
            # Capped well below full emerald so the white counts stay legible
            # on the diagonal, where the cells are darkest in value terms.
            colorscale=[[0, theme.SURFACE], [0.5, "rgba(34,201,138,0.26)"], [1, "rgba(34,201,138,0.62)"]],
            text=matrix.to_numpy(),
            texttemplate="%{text}",
            textfont=dict(size=12, family=theme.FONT_MONO, color=theme.INK),
            hovertemplate="true %{y}<br>predicted %{x}<br>%{z:.1%}<extra></extra>",
            colorbar=dict(title="share", tickformat=".0%", outlinewidth=0),
        )
    )
    figure.update_layout(
        **theme.layout(
            height=400,
            title=dict(text="Held-out episodes: where the model confuses classes", font=dict(size=13, color=theme.INK)),
            xaxis=dict(title="Predicted", gridcolor="rgba(0,0,0,0)"),
            yaxis=dict(title="True", autorange="reversed", gridcolor="rgba(0,0,0,0)"),
            showlegend=False,
        )
    )
    return figure


def rules_vs_model_chart(table: pd.DataFrame) -> go.Figure:
    """Recall and false-alarm rate for the rules and the model."""
    figure = go.Figure()
    for metric, colour, label in (
        ("fault_recall", theme.EMERALD, "fault recall"),
        ("fault_type_accuracy", theme.STEEL, "correct fault type"),
        ("false_alarm_rate", theme.CRITICAL, "false alarm rate"),
    ):
        figure.add_trace(
            go.Bar(
                x=table["method"],
                y=table[metric],
                name=label,
                marker_color=colour,
                hovertemplate="%{x}<br>" + label + " %{y:.3f}<extra></extra>",
            )
        )
    figure.update_layout(
        **theme.layout(
            height=340,
            barmode="group",
            title=dict(
                text="Threshold rules never cry wolf, and miss 40% of fault samples",
                font=dict(size=13, color=theme.INK),
            ),
            xaxis=dict(title=None),
            yaxis=dict(title="Share", range=[0, 1.05]),
            legend=dict(orientation="h", y=-0.16),
        )
    )
    return figure


def feature_importance_chart(table: pd.DataFrame, top: int = 12) -> go.Figure:
    """Top features of a forest fitted on every episode."""
    head = table.head(top).iloc[::-1]
    figure = go.Figure(
        go.Bar(
            x=head["importance"],
            y=head["feature"],
            orientation="h",
            marker_color=theme.EMERALD,
            hovertemplate="%{y}<br>%{x:.3f}<extra></extra>",
        )
    )
    figure.update_layout(
        **theme.layout(
            height=420,
            showlegend=False,
            title=dict(
                text="The engineered curve residual outranks every raw channel",
                font=dict(size=13, color=theme.INK),
            ),
            xaxis=dict(title="Impurity importance (rough ordering only)"),
            yaxis=dict(title=None, tickfont=dict(size=10, family=theme.FONT_MONO)),
            margin=dict(l=200, r=20, t=50, b=40),
        )
    )
    return figure


def health_gauge(health: int, severity: str) -> go.Figure:
    """Illustrative health index as a compact gauge."""
    colour = {"HEALTHY": theme.EMERALD, "ATTENTION": theme.GOLD, "CRITICAL": theme.CRITICAL}[severity]
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=health,
            number=dict(font=dict(size=34, family=theme.FONT_MONO, color=theme.INK), suffix=""),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor=theme.LINE, tickfont=dict(size=9)),
                bar=dict(color=colour, thickness=0.7),
                bgcolor=theme.SURFACE_2,
                borderwidth=0,
                steps=[
                    dict(range=[0, 55], color="rgba(240,97,109,0.14)"),
                    dict(range=[55, 80], color="rgba(230,185,74,0.14)"),
                    dict(range=[80, 100], color="rgba(34,201,138,0.14)"),
                ],
            ),
        )
    )
    figure.update_layout(**theme.layout(height=190, showlegend=False, margin=dict(l=20, r=20, t=16, b=8)))
    return figure


def class_balance_chart(summary: pd.DataFrame) -> go.Figure:
    """Episodes and degrading samples per class in the shipped dataset."""
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=summary["label"],
            y=summary["samples"],
            name="samples in episode",
            marker_color=theme.SURFACE_2,
            marker_line=dict(color=theme.LINE, width=1),
            hovertemplate="%{x}<br>%{y:,} samples<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=summary["label"],
            y=summary["degrading_samples"],
            name="samples after onset",
            marker_color=theme.EMERALD,
            hovertemplate="%{x}<br>%{y:,} after onset<extra></extra>",
        )
    )
    figure.update_layout(
        **theme.layout(
            height=330,
            barmode="overlay",
            title=dict(text="Simulated dataset: 24 episodes, one fault each at most", font=dict(size=13, color=theme.INK)),
            xaxis=dict(title=None),
            yaxis=dict(title="Samples (1 per minute)"),
            legend=dict(orientation="h", y=-0.16),
        )
    )
    return figure
