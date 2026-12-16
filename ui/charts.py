"""Plotly charts. They draw numbers that reserving/ has already calculated."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from reserving.backtest import BacktestResult
from reserving.chain_ladder import ChainLadderResult

# A color always means the same thing in every chart. Both sets were checked
# for color blindness. The tables beside the charts give the same values.
COLORS = {
    "light": {"Original": "#257de0", "Adjusted": "#f47230", "Actual": "#00b894"},
    "dark": {"Original": "#338ced", "Adjusted": "#e76624", "Actual": "#00a888"},
}
HEIGHT = 280
HEADROOM = 0.08
RANGE_ROW_HEIGHT = 70
RANGE_MARGIN = 90
CONFIG = {"displayModeBar": False}


def reserve_chart(
    result: ChainLadderResult, version: str, value_range: list[float], key: str
) -> None:
    series = {f"{version} reserve": (result.summary["Reserve"], version)}
    _bar_chart(series, value_range, key)


def backtest_chart(
    test: BacktestResult, version: str, value_range: list[float], key: str
) -> None:
    series = {
        f"{version} prediction": (test.by_year["PredictedReserve"], version),
        "Actual": (test.by_year["ActualReserve"], "Actual"),
    }
    _bar_chart(series, value_range, key)


def range_chart(versions: list, actual: float | None, key: str) -> None:
    """Each version's two ranges on one axis, with what was really paid."""
    colors = COLORS["dark" if st.context.theme.type == "dark" else "light"]
    figure = go.Figure()
    for name, version in versions:
        reserve = version.result.total_reserve
        for label, limits, width in (
            ("Wide range (95%)", version.uncertainty.wide, 2),
            ("Likely range (80%)", version.uncertainty.likely, 14),
        ):
            figure.add_scatter(
                x=[limits.low, limits.high],
                y=[name, name],
                name=label,
                mode="lines",
                line={"color": colors[name], "width": width},
                hovertemplate=f"{label}: %{{x:,.0f}}<extra>{name}</extra>",
            )
        figure.add_scatter(
            x=[reserve],
            y=[name],
            name="Best estimate",
            mode="markers",
            marker={"color": "white", "size": 12, "line": {"color": colors[name], "width": 3}},
            hovertemplate=f"Best estimate: %{{x:,.0f}}<extra>{name}</extra>",
        )
        if actual is not None:
            figure.add_scatter(
                x=[actual],
                y=[name],
                name="Actual reserve",
                mode="markers",
                marker={
                    "color": colors["Actual"],
                    "size": 14,
                    "symbol": "diamond",
                    "line": {"color": "white", "width": 2},
                },
                hovertemplate="Actual reserve: %{x:,.0f}<extra></extra>",
            )
    figure.update_layout(
        height=RANGE_MARGIN + RANGE_ROW_HEIGHT * len(versions),
        margin={"l": 8, "r": 24, "t": 8, "b": 8},
        showlegend=False,
        hovermode="closest",
        xaxis={"title": "Reserve", "tickformat": "~s", "fixedrange": True},
        yaxis={"type": "category", "autorange": "reversed", "fixedrange": True},
    )
    st.plotly_chart(figure, key=key, config=CONFIG)


def shared_range(*series: pd.Series) -> list[float]:
    """One y range for charts shown side by side, so bar heights can be compared."""
    low = min(0.0, *(float(values.min()) for values in series))
    high = max(0.0, *(float(values.max()) for values in series))
    if low == high:
        return [0.0, 1.0]
    room = (high - low) * HEADROOM
    return [low - room if low < 0 else 0.0, high + room if high > 0 else 0.0]


def _bar_chart(
    series: dict[str, tuple[pd.Series, str]], value_range: list[float], key: str
) -> None:
    colors = COLORS["dark" if st.context.theme.type == "dark" else "light"]
    figure = go.Figure(
        [
            go.Bar(
                name=name,
                x=values.index.astype(str).tolist(),
                y=(values.round() + 0.0).tolist(),
                marker={"color": colors[entity], "cornerradius": 4},
                hovertemplate="%{y:,.0f}",
            )
            for name, (values, entity) in series.items()
        ]
    )
    figure.update_layout(
        height=HEIGHT,
        margin={"l": 8, "r": 8, "t": 32, "b": 8},
        barmode="group",
        bargap=0.7 if len(series) == 1 else 0.45,
        bargroupgap=0.1,
        hovermode="x unified",
        showlegend=len(series) > 1,
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
        xaxis={"title": "Accident year", "type": "category", "fixedrange": True},
        yaxis={"range": value_range, "tickformat": "~s", "fixedrange": True},
    )
    st.plotly_chart(figure, key=key, config=CONFIG)
