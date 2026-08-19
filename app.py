"""
app.py
======
Streamlit dashboard for the Warehouse Management and Operations Optimization
project.

Tabs:
    1. Overview / KPI Cards
    2. Warehouse Heatmap (Before vs After)
    3. ABC Curve & Velocity Distribution
    4. Simulation Playground (interactive sliders, live recalculation)

Run:
    streamlit run app.py
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from src.data_generator import generate_all
from src.slotting_optimization import run_slotting_pipeline
from src.simulation import SimulationConfig, run_simulation
from src import visualize as viz

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")

st.set_page_config(
    page_title="Warehouse Ops Optimization",
    page_icon="📦",
    layout="wide",
)

# --------------------------------------------------------------------------- #
# Data loading (cached)
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner="Preparing warehouse datasets...")
def load_or_generate_data(n_skus: int, n_orders: int, seed: int):
    raw_files_exist = all(
        os.path.exists(os.path.join(RAW_DIR, f))
        for f in ("inventory.csv", "warehouse_layout.csv", "order_history.csv")
    )
    if raw_files_exist:
        inventory = pd.read_csv(os.path.join(RAW_DIR, "inventory.csv"))
        layout = pd.read_csv(os.path.join(RAW_DIR, "warehouse_layout.csv"))
        orders = pd.read_csv(os.path.join(RAW_DIR, "order_history.csv"))
        if len(inventory) != n_skus:
            data = generate_all(n_skus=n_skus, n_orders=n_orders, seed=seed, out_dir=RAW_DIR)
            inventory, layout, orders = data["inventory"], data["layout"], data["orders"]
    else:
        data = generate_all(n_skus=n_skus, n_orders=n_orders, seed=seed, out_dir=RAW_DIR)
        inventory, layout, orders = data["inventory"], data["layout"], data["orders"]
    return inventory, layout, orders


@st.cache_data(show_spinner="Running ABC classification & slotting optimization...")
def compute_slotting(inventory: pd.DataFrame, layout: pd.DataFrame, orders: pd.DataFrame, seed: int):
    result = run_slotting_pipeline(inventory, layout, orders, out_dir=PROCESSED_DIR, seed=seed)
    return result["abc"], result["baseline"], result["optimized"]


@st.cache_data(show_spinner="Simulating pick routes...")
def compute_simulation(orders, layout, baseline_map, optimized_map, batch_size, routing_strategy, max_batches, seed):
    config = SimulationConfig(
        batch_size=batch_size,
        routing_strategy=routing_strategy,
        max_batches=max_batches,
        seed=seed,
    )
    return run_simulation(orders, layout, baseline_map, optimized_map, config)


# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #

st.sidebar.title("📦 Warehouse Ops Optimization")
st.sidebar.markdown("Configure the dataset & simulation, then explore the tabs →")

with st.sidebar.expander("Dataset settings", expanded=False):
    n_skus = st.number_input("Number of SKUs", min_value=50, max_value=2000, value=500, step=50)
    n_orders = st.number_input("Number of historical orders", min_value=1000, max_value=100000, value=20000, step=1000)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

st.sidebar.subheader("Simulation Playground")
batch_size = st.sidebar.slider("Order batch size (orders per pick trip)", 1, 20, 5)
routing_strategy = st.sidebar.selectbox(
    "Routing strategy",
    options=["s_shape", "nearest_neighbor"],
    format_func=lambda x: "S-Shape (Serpentine)" if x == "s_shape" else "Nearest-Neighbor (Greedy TSP)",
)
max_batches = st.sidebar.slider("Batches to simulate", 20, 1000, 300, step=20)

# --------------------------------------------------------------------------- #
# Pipeline execution
# --------------------------------------------------------------------------- #

inventory, layout, orders = load_or_generate_data(n_skus, n_orders, seed)
abc_df, baseline_map, optimized_map = compute_slotting(inventory, layout, orders, seed)
sim_results = compute_simulation(
    orders, layout, baseline_map, optimized_map,
    batch_size, routing_strategy, max_batches, seed,
)

baseline_summary = sim_results["baseline_summary"]
optimized_summary = sim_results["optimized_summary"]
improvement = sim_results["improvement"]

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #

tab_overview, tab_heatmap, tab_abc, tab_playground = st.tabs([
    "🏠 Overview", "🗺️ Warehouse Heatmap", "📈 ABC Curve", "🎛️ Simulation Playground",
])

# --- Tab 1: Overview ---------------------------------------------------------
with tab_overview:
    st.title("Warehouse Management & Operations Optimization")
    st.markdown(
        "ABC (Pareto) slotting optimization compared against a legacy / random "
        "layout, evaluated through simulated batch-picking routes."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total SKUs", f"{len(inventory):,}")
    c2.metric(
        "Avg. Pick Distance (Baseline → Optimized)",
        f"{optimized_summary['avg_distance_m']:.0f} m",
        delta=f"{-improvement['distance_improvement_pct']:.1f}%",
        delta_color="inverse",
    )
    c3.metric(
        "Avg. Pick Cycle Time",
        f"{optimized_summary['avg_cycle_time_sec']:.0f} s",
        delta=f"{-improvement['cycle_time_improvement_pct']:.1f}%",
        delta_color="inverse",
    )
    c4.metric(
        "Order Throughput",
        f"{optimized_summary['avg_orders_per_hour']:.1f} orders/hr",
        delta=f"{improvement['throughput_improvement_pct']:.1f}%",
    )

    st.divider()
    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.plotly_chart(
            viz.plot_before_after_bar(baseline_summary, optimized_summary),
            use_container_width=True,
        )
    with col_b:
        st.subheader("Headline Results")
        st.success(
            f"**{improvement['distance_improvement_pct']:.1f}% reduction** in average travel distance"
        )
        st.success(
            f"**{improvement['cycle_time_improvement_pct']:.1f}% reduction** in pick cycle time"
        )
        st.success(
            f"**{improvement['throughput_improvement_pct']:.1f}% increase** in order throughput"
        )
        st.caption(
            "Baseline = random/legacy slotting. Optimized = ABC-based slotting "
            "placing high-velocity SKUs closest to the dispatch dock."
        )

    with st.expander("Raw datasets"):
        st.write("**Inventory (sample)**")
        st.dataframe(inventory.head(10), use_container_width=True)
        st.write("**Warehouse layout (sample)**")
        st.dataframe(layout.head(10), use_container_width=True)
        st.write("**Order history (sample)**")
        st.dataframe(orders.head(10), use_container_width=True)

# --- Tab 2: Heatmap -----------------------------------------------------------
with tab_heatmap:
    st.header("Warehouse 2D Map — SKU Velocity Distribution")
    st.caption(
        "Each dot is a storage location, colored by ABC class and sized by pick "
        "volume. The black star marks the dispatch dock."
    )
    hc1, hc2 = st.columns(2)
    with hc1:
        st.plotly_chart(
            viz.plot_warehouse_heatmap(baseline_map, layout, "Baseline Layout (Legacy Slotting)"),
            use_container_width=True,
        )
    with hc2:
        st.plotly_chart(
            viz.plot_warehouse_heatmap(optimized_map, layout, "Optimized Layout (ABC Slotting)"),
            use_container_width=True,
        )
    st.info(
        "In the optimized layout, red (Class A) points cluster tightly near the "
        "dispatch dock (origin), while blue (Class C) points are pushed to the "
        "warehouse perimeter — minimizing travel for the highest-frequency SKUs."
    )

# --- Tab 3: ABC Curve ----------------------------------------------------------
with tab_abc:
    st.header("ABC Classification & Velocity Distribution")
    st.plotly_chart(viz.plot_abc_curve(abc_df), use_container_width=True)
    st.plotly_chart(viz.plot_velocity_distribution(abc_df), use_container_width=True)

    class_summary = abc_df.groupby("ABC_Class").agg(
        SKU_Count=("SKU_ID", "count"),
        Total_Picks=("Total_Picks", "sum"),
        Pick_Share_Pct=("Pick_Share_Pct", "sum"),
    ).reindex(["A", "B", "C"])
    st.subheader("Class Summary")
    st.dataframe(class_summary.style.format({
        "Total_Picks": "{:,.0f}", "Pick_Share_Pct": "{:.1f}%",
    }), use_container_width=True)

# --- Tab 4: Simulation Playground ---------------------------------------------
with tab_playground:
    st.header("Simulation Playground")
    st.caption(
        "Adjust batch size and routing strategy in the sidebar — all charts on "
        "this page recalculate live."
    )

    p1, p2, p3 = st.columns(3)
    p1.metric("Distance Improvement", f"{improvement['distance_improvement_pct']:.1f}%")
    p2.metric("Cycle-Time Improvement", f"{improvement['cycle_time_improvement_pct']:.1f}%")
    p3.metric("Throughput Improvement", f"{improvement['throughput_improvement_pct']:.1f}%")

    st.plotly_chart(
        viz.plot_batch_distance_trend(sim_results["baseline_batches"], sim_results["optimized_batches"]),
        use_container_width=True,
    )

    st.subheader("Per-Batch Metrics")
    bc1, bc2 = st.columns(2)
    with bc1:
        st.write("**Baseline**")
        st.dataframe(sim_results["baseline_batches"].describe().T, use_container_width=True)
    with bc2:
        st.write("**Optimized**")
        st.dataframe(sim_results["optimized_batches"].describe().T, use_container_width=True)

    st.subheader("Try different scenarios")
    st.markdown(
        "Use the **Simulation Playground** controls in the sidebar to test:\n"
        "- Larger batch sizes (more orders combined per pick trip) — typically "
        "improves distance-per-order efficiency.\n"
        "- Routing strategy — S-Shape vs. greedy Nearest-Neighbor TSP.\n"
        "- Number of simulated batches — trade off statistical stability vs. speed."
    )

st.sidebar.divider()
st.sidebar.caption("Built with Streamlit + Plotly · Warehouse Ops Optimization project")
