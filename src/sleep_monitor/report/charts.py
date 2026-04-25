"""Plotly figure factories.

Every factory returns an HTML snippet (``<div>...</div>``) with the figure's
JS wired to a pre-included Plotly runtime (``include_plotlyjs=False``). The
template injects plotly.js once at the top of the page.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go


def _fig_html(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=None)


_CLASS_COLORS = {
    "full_night": "#1b7f3a",
    "partial_night": "#d4a017",
    "none": "#b03a2e",
}


def cohort_calendar_heatmap(nights_df: pd.DataFrame) -> str:
    """Heatmap: Y = patients (display id), X = dates, cell = coverage_ratio."""
    if nights_df.empty:
        return "<p class='empty'>No nights data yet.</p>"

    pivot = nights_df.pivot_table(
        index="patient_id", columns="local_date", values="coverage_ratio", aggfunc="max"
    )
    # Fill missing dates in the observed range so the heatmap shows gaps.
    all_dates = sorted(nights_df["local_date"].unique())
    pivot = pivot.reindex(columns=all_dates)

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(d) for d in pivot.columns],
            y=[str(pid) for pid in pivot.index],
            colorscale="YlGn",
            zmin=0,
            zmax=1,
            colorbar={"title": "coverage"},
            hovertemplate="patient %{y}<br>%{x}<br>coverage %{z:.0%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Cohort night coverage",
        xaxis_title="local date",
        yaxis_title="patient",
        height=max(200, 28 * len(pivot.index) + 120),
        margin=dict(l=80, r=20, t=60, b=60),
    )
    return _fig_html(fig)


def patient_night_bars(patient_nights: pd.DataFrame) -> str:
    """Bar chart: one bar per night, height = coverage ratio, color by class."""
    if patient_nights.empty:
        return "<p class='empty'>No nights for this patient.</p>"
    df = patient_nights.sort_values("local_date")
    colors = [_CLASS_COLORS.get(c, "#888") for c in df["classification"]]
    fig = go.Figure(
        data=go.Bar(
            x=df["local_date"].astype(str),
            y=df["coverage_ratio"],
            marker_color=colors,
            hovertemplate=(
                "%{x}<br>coverage %{y:.0%}<br>"
                "class=%{customdata[0]}<br>largest_gap=%{customdata[1]:.0f}s<extra></extra>"
            ),
            customdata=df[["classification", "largest_gap_s"]].values,
        )
    )
    fig.update_layout(
        title="Nightly coverage",
        xaxis_title="local date",
        yaxis_title="coverage ratio",
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        height=320,
        margin=dict(l=60, r=20, t=50, b=60),
    )
    return _fig_html(fig)


def patient_session_gantt(patient_sessions: pd.DataFrame) -> str:
    """Horizontal Gantt of this patient's sessions (time vs. date)."""
    if patient_sessions.empty:
        return "<p class='empty'>No sessions for this patient.</p>"
    df = patient_sessions.sort_values("start_utc")
    starts = pd.to_datetime(df["start_utc"], utc=True)
    ends = pd.to_datetime(df["end_utc"], utc=True)
    fig = go.Figure()
    for i, (s, e, fc) in enumerate(zip(starts, ends, df["file_count"])):
        fig.add_trace(go.Bar(
            base=s.isoformat(),
            x=[(e - s).total_seconds() * 1000],  # width in ms
            y=[f"s{i}"],
            orientation="h",
            marker_color="#1f77b4",
            hovertemplate=(
                f"{s.isoformat()}<br>→ {e.isoformat()}<br>"
                f"files={fc}<br>span={(e - s).total_seconds() / 3600:.2f}h<extra></extra>"
            ),
            showlegend=False,
        ))
    fig.update_layout(
        title="Sessions (continuity-grouped recordings)",
        xaxis_title="UTC time",
        yaxis_title="",
        yaxis=dict(visible=False),
        xaxis=dict(type="date"),
        height=max(200, 18 * len(df) + 120),
        margin=dict(l=30, r=20, t=50, b=60),
        barmode="stack",
    )
    return _fig_html(fig)


def patient_coverage_histogram(patient_nights: pd.DataFrame) -> str:
    if patient_nights.empty:
        return ""
    fig = go.Figure(
        data=go.Histogram(
            x=patient_nights["coverage_ratio"],
            xbins=dict(start=0, end=1.01, size=0.05),
            marker_color="#4a7abc",
        )
    )
    fig.update_layout(
        title="Night coverage distribution",
        xaxis_title="coverage ratio",
        yaxis_title="count",
        xaxis=dict(range=[0, 1], tickformat=".0%"),
        height=280,
        margin=dict(l=60, r=20, t=50, b=60),
    )
    return _fig_html(fig)
