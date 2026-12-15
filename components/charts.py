"""Plotly charts on the app's palette. Every chart renders from real data."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from components.theme import current_mode

# Plotly draws on a canvas, so it cannot inherit CSS variables: the palette is
# resolved per render from the active theme instead.
_PALETTE = {
    "dark": {
        "accent": "#F0684B", "accent2": "#5BB8C9", "text": "#D8D8E0",
        "muted": "#9BA0AA", "grid": "rgba(255,255,255,0.055)",
        "bar_low": "#3a2018",
        "sequence": ["#F0684B", "#5BB8C9", "#4FB477", "#60A5FA", "#F472B6", "#34D399", "#D4523A"],
    },
    "light": {
        "accent": "#C8452B", "accent2": "#2F6F7E", "text": "#2A2C33",
        "muted": "#5F636B", "grid": "rgba(20,21,26,0.10)",
        "bar_low": "#F0DCD6",
        "sequence": ["#C8452B", "#2F6F7E", "#2F855A", "#2563EB", "#BE185D", "#0F766E", "#A6351F"],
    },
}


def _p() -> dict:
    return _PALETTE["light" if current_mode() == "Light" else "dark"]


ACCENT = "#F0684B"          # defaults for module-level use
ACCENT2 = "#5BB8C9"
MUTED = "#9BA0AA"
GRID = "rgba(255,255,255,0.055)"
SEQUENCE = _PALETTE["dark"]["sequence"]


def _base(fig: go.Figure, height: int = 320) -> go.Figure:
    pal = _p()
    light = current_mode() == "Light"
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=28, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal["text"], size=11.5, family="Inter, sans-serif"),
        showlegend=False,
        hoverlabel=dict(
            bgcolor="#FFFFFF" if light else "#1D2027",
            bordercolor=pal["grid"],
            font=dict(color=pal["text"]),
        ),
    )
    fig.update_xaxes(gridcolor=pal["grid"], zeroline=False, linecolor=pal["grid"])
    fig.update_yaxes(gridcolor=pal["grid"], zeroline=False, linecolor=pal["grid"])
    return fig


def genre_bar(frame: pd.DataFrame, *, title: str = "Genre affinity", height: int = 340) -> go.Figure:
    """Horizontal bar of genre weights (highest at the top)."""
    if frame.empty:
        return _empty("No genre data yet")

    data = frame.sort_values("score", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=data["score"],
            y=data["genre"],
            orientation="h",
            marker=dict(color=data["score"], colorscale=[[0, _p()["bar_low"]], [1, _p()["accent"]]],
                        line=dict(width=0)),
            hovertemplate="%{y}: %{x:.1f}<extra></extra>",
        )
    )
    fig.update_layout(title=dict(text=title, font=dict(size=13, color=_p()["muted"])), bargap=0.35)
    return _base(fig, height)


def collection_donut(counts: dict[str, int], *, height: int = 300) -> go.Figure:
    if not counts or sum(counts.values()) == 0:
        return _empty("Nothing saved yet")

    labels = list(counts)
    values = [counts[k] for k in labels]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.62,
            marker=dict(colors=_p()["sequence"][: len(labels)], line=dict(color="rgba(0,0,0,0)", width=2)),
            textinfo="none",
            hovertemplate="%{label}: %{value}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Watchlist collections", font=dict(size=13, color=_p()["muted"])),
        annotations=[dict(text=f"{sum(values)}", font=dict(size=22, color=_p()["text"]),
                          showarrow=False, y=0.5)],
    )
    return _base(fig, height)


def activity_line(frame: pd.DataFrame, *, height: int = 260) -> go.Figure:
    if frame.empty:
        return _empty("No activity yet")

    fig = go.Figure(
        go.Scatter(
            x=frame["date"],
            y=frame["saved"],
            mode="lines+markers",
            line=dict(color=_p()["accent2"], width=2.5, shape="spline"),
            marker=dict(size=6, color=_p()["accent2"]),
            fill="tozeroy",
            fillcolor="rgba(47,111,126,0.12)" if current_mode() == "Light" else "rgba(91,184,201,0.14)",
            hovertemplate="%{x}: %{y} saved<extra></extra>",
        )
    )
    fig.update_layout(title=dict(text="Movies saved per day", font=dict(size=13, color=_p()["muted"])))
    return _base(fig, height)


def score_bars(titles: list[str], scores: list[float], *, height: int = 300) -> go.Figure:
    if not titles:
        return _empty("No recommendations yet")

    data = list(zip(titles, scores))[::-1]
    fig = go.Figure(
        go.Bar(
            x=[s for _t, s in data],
            y=[t for t, _s in data],
            orientation="h",
            marker=dict(color=_p()["accent"], line=dict(width=0)),
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(title=dict(text="Similarity scores", font=dict(size=13, color=_p()["muted"])),
                      bargap=0.3)
    fig.update_xaxes(range=[0, max(scores) * 1.15 if scores else 1])
    return _base(fig, height)


def compare_radar(left: dict, right: dict, genres: list[str], *, height: int = 340) -> go.Figure:
    """Genre presence radar — a neutral view, not a quality score."""
    if not genres:
        return _empty("No shared genre axis")

    def vector(gs: list[str]) -> list[int]:
        return [1 if g in gs else 0 for g in genres]

    fig = go.Figure()
    pal = _p()
    for name, gs, color in (
        (left["title"], left["genres"], pal["accent"]),
        (right["title"], right["genres"], pal["accent2"]),
    ):
        fig.add_trace(
            go.Scatterpolar(
                r=vector(gs),
                theta=genres,
                fill="toself",
                name=str(name)[:28],
                line=dict(color=color, width=2),
                fillcolor=color,
                opacity=0.28,
                hovertemplate="%{theta}: %{r}<extra></extra>",
            )
        )
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", y=-0.12, font=dict(size=11, color=pal["muted"])),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 1], showticklabels=False, gridcolor=pal["grid"]),
            angularaxis=dict(gridcolor=pal["grid"], tickfont=dict(size=11, color=pal["muted"])),
        ),
        title=dict(text="Genre overlap", font=dict(size=13, color=pal["muted"])),
    )
    return _base(fig, height)


def _empty(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, showarrow=False, font=dict(size=13, color=_p()["muted"]), x=0.5, y=0.5
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _base(fig, 220)
