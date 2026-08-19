"""
visualize.py
============
Reusable Plotly chart builders shared by `main.py` (static PNG/HTML export to
outputs/figures) and `app.py` (live interactive Streamlit dashboard).

Keeping all chart-construction logic here means the CLI pipeline and the
dashboard always render the exact same visuals from the same data.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CLASS_COLORS = {"A": "#e63946", "B": "#f4a261", "C": "#457b9d"}


# --------------------------------------------------------------------------- #
# ABC / Pareto curve
# --------------------------------------------------------------------------- #

def plot_abc_curve(abc_df: pd.DataFrame) -> go.Figure:
    """Cumulative pick-contribution Pareto curve with A/B/C shaded bands."""
    df = abc_df.sort_values("Cumulative_Pct").reset_index(drop=True)
    df["SKU_Rank"] = range(1, len(df) + 1)
    df["SKU_Rank_Pct"] = df["SKU_Rank"] / len(df) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["SKU_Rank_Pct"], y=df["Cumulative_Pct"] * 100,
        mode="lines", name="Cumulative Picks %",
        line=dict(color="#1d3557", width=3),
    ))

    for cls, color in CLASS_COLORS.items():
        sub = df[df["ABC_Class"] == cls]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["SKU_Rank_Pct"], y=sub["Cumulative_Pct"] * 100,
            mode="markers", name=f"Class {cls}",
            marker=dict(color=color, size=5),
        ))

    fig.update_layout(
        title="ABC / Pareto Curve — Cumulative Pick Contribution",
        xaxis_title="Cumulative % of SKUs (ranked by velocity)",
        yaxis_title="Cumulative % of Total Picks",
        legend_title="Series",
        template="plotly_white",
        hovermode="x unified",
    )
    return fig


def plot_velocity_distribution(abc_df: pd.DataFrame) -> go.Figure:
    """Bar chart: number of SKUs and pick share per ABC class."""
    summary = abc_df.groupby("ABC_Class").agg(
        SKU_Count=("SKU_ID", "count"),
        Pick_Share_Pct=("Pick_Share_Pct", "sum"),
    ).reindex(["A", "B", "C"]).reset_index()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=summary["ABC_Class"], y=summary["SKU_Count"], name="# of SKUs",
        marker_color=[CLASS_COLORS[c] for c in summary["ABC_Class"]],
        yaxis="y1",
    ))
    fig.add_trace(go.Scatter(
        x=summary["ABC_Class"], y=summary["Pick_Share_Pct"], name="% of Total Picks",
        mode="lines+markers", marker=dict(size=10, color="black"), yaxis="y2",
    ))

    fig.update_layout(
        title="SKU Count vs. Pick-Volume Share by ABC Class",
        xaxis_title="ABC Class",
        yaxis=dict(title="# of SKUs"),
        yaxis2=dict(title="% of Total Picks", overlaying="y", side="right", range=[0, 100]),
        template="plotly_white",
        legend=dict(orientation="h", y=1.1),
    )
    return fig


# --------------------------------------------------------------------------- #
# Warehouse 2D heatmap
# --------------------------------------------------------------------------- #

def plot_warehouse_heatmap(slotting_map: pd.DataFrame, layout: pd.DataFrame, title: str) -> go.Figure:
    """
    2D scatter "heatmap" of the warehouse floor: each point is a storage
    location, colored by ABC class (velocity) of the SKU currently slotted
    there, sized by pick volume. Dispatch dock is marked at the origin.
    """
    merged = slotting_map.merge(
        layout[["Location_ID", "X_Coord_m", "Y_Coord_m"]], on="Location_ID", how="left",
        suffixes=("", "_layout"),
    )
    if "X_Coord_m_layout" in merged.columns:
        merged["X_Coord_m"] = merged["X_Coord_m_layout"]
        merged["Y_Coord_m"] = merged["Y_Coord_m_layout"]

    fig = px.scatter(
        merged, x="X_Coord_m", y="Y_Coord_m", color="ABC_Class",
        size="Total_Picks", size_max=14,
        color_discrete_map=CLASS_COLORS,
        hover_data=["SKU_ID", "Item_Name", "Location_ID", "Total_Picks"],
        title=title,
    )
    fig.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers+text", text=["DISPATCH"], textposition="top center",
        marker=dict(symbol="star", size=18, color="black"), name="Dispatch Dock",
    ))
    fig.update_layout(
        xaxis_title="Warehouse Width (m)", yaxis_title="Aisle Depth (m)",
        template="plotly_white",
    )
    return fig


# --------------------------------------------------------------------------- #
# Before / after KPI comparison
# --------------------------------------------------------------------------- #

def plot_before_after_bar(baseline_summary: dict, optimized_summary: dict) -> go.Figure:
    metrics = [
        ("Avg. Travel Distance (m)", "avg_distance_m"),
        ("Avg. Pick Cycle Time (s)", "avg_cycle_time_sec"),
        ("Avg. Throughput (orders/hr)", "avg_orders_per_hour"),
    ]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Baseline (Legacy)",
        x=[m[0] for m in metrics],
        y=[baseline_summary[m[1]] for m in metrics],
        marker_color="#adb5bd",
    ))
    fig.add_trace(go.Bar(
        name="Optimized (ABC Slotting)",
        x=[m[0] for m in metrics],
        y=[optimized_summary[m[1]] for m in metrics],
        marker_color="#2a9d8f",
    ))
    fig.update_layout(
        title="Baseline vs. Optimized — Key Operational Metrics",
        barmode="group", template="plotly_white",
    )
    return fig


def plot_batch_distance_trend(baseline_batches: pd.DataFrame, optimized_batches: pd.DataFrame) -> go.Figure:
    """Line chart comparing per-batch travel distance across simulated batches."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=baseline_batches["distance_m"], mode="lines", name="Baseline",
        line=dict(color="#adb5bd"),
    ))
    fig.add_trace(go.Scatter(
        y=optimized_batches["distance_m"], mode="lines", name="Optimized",
        line=dict(color="#2a9d8f"),
    ))
    fig.update_layout(
        title="Per-Batch Travel Distance: Baseline vs. Optimized",
        xaxis_title="Batch #", yaxis_title="Distance (m)",
        template="plotly_white",
    )
    return fig
