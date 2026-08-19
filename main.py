"""
main.py
=======
End-to-end CLI pipeline for the Warehouse Management and Operations
Optimization project.

Stages:
    1. Generate synthetic data              (src/data_generator.py)
    2. ABC classification + slotting        (src/slotting_optimization.py)
    3. Pick-route simulation & comparison   (src/simulation.py)
    4. Export static figures                (src/visualize.py)

Usage:
    python main.py --n_skus 500 --n_orders 20000 --batch_size 5 \
                    --routing_strategy s_shape
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from src.data_generator import generate_all
from src.slotting_optimization import run_slotting_pipeline
from src.simulation import SimulationConfig, run_simulation
from src import visualize as viz

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
FIGURES_DIR = os.path.join("outputs", "figures")


def main():
    parser = argparse.ArgumentParser(description="Run the full warehouse optimization pipeline.")
    parser.add_argument("--n_skus", type=int, default=500)
    parser.add_argument("--n_orders", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--routing_strategy", type=str, default="s_shape",
                         choices=["s_shape", "nearest_neighbor"])
    parser.add_argument("--max_batches", type=int, default=300)
    parser.add_argument("--skip_generate", action="store_true",
                         help="Reuse existing data/raw CSVs instead of regenerating.")
    args = parser.parse_args()

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # --- Stage 1: Data generation ------------------------------------------------
    print("[1/4] Generating synthetic warehouse datasets...")
    if args.skip_generate and all(
        os.path.exists(os.path.join(RAW_DIR, f))
        for f in ("inventory.csv", "warehouse_layout.csv", "order_history.csv")
    ):
        inventory = pd.read_csv(os.path.join(RAW_DIR, "inventory.csv"))
        layout = pd.read_csv(os.path.join(RAW_DIR, "warehouse_layout.csv"))
        orders = pd.read_csv(os.path.join(RAW_DIR, "order_history.csv"))
        print("    Reused existing data/raw CSVs.")
    else:
        data = generate_all(n_skus=args.n_skus, n_orders=args.n_orders, seed=args.seed, out_dir=RAW_DIR)
        inventory, layout, orders = data["inventory"], data["layout"], data["orders"]
        print(f"    {len(inventory)} SKUs | {len(layout)} locations | {len(orders)} order lines")

    # --- Stage 2: ABC classification + slotting -----------------------------------
    print("[2/4] Running ABC classification & slotting optimization...")
    slotting_result = run_slotting_pipeline(inventory, layout, orders, out_dir=PROCESSED_DIR, seed=args.seed)
    abc_df = slotting_result["abc"]
    baseline_map = slotting_result["baseline"]
    optimized_map = slotting_result["optimized"]
    print("    Class distribution:")
    print(abc_df["ABC_Class"].value_counts().to_string())

    # --- Stage 3: Simulation -------------------------------------------------------
    print("[3/4] Simulating pick routes (baseline vs. optimized)...")
    config = SimulationConfig(
        batch_size=args.batch_size,
        routing_strategy=args.routing_strategy,
        max_batches=args.max_batches,
        seed=args.seed,
    )
    sim_results = run_simulation(orders, layout, baseline_map, optimized_map, config)

    improvement = sim_results["improvement"]
    print(f"    Distance improvement:   {improvement['distance_improvement_pct']:.1f}%")
    print(f"    Cycle-time improvement: {improvement['cycle_time_improvement_pct']:.1f}%")
    print(f"    Throughput improvement: {improvement['throughput_improvement_pct']:.1f}%")

    summary_path = os.path.join(PROCESSED_DIR, "simulation_summary.csv")
    pd.DataFrame([
        {"scenario": "baseline", **sim_results["baseline_summary"]},
        {"scenario": "optimized", **sim_results["optimized_summary"]},
    ]).to_csv(summary_path, index=False)

    with open(os.path.join(PROCESSED_DIR, "improvement_metrics.json"), "w") as f:
        json.dump(improvement, f, indent=2)

    # --- Stage 4: Export figures -----------------------------------------------------
    print("[4/4] Exporting figures to outputs/figures ...")
    figs = {
        "abc_curve.html": viz.plot_abc_curve(abc_df),
        "velocity_distribution.html": viz.plot_velocity_distribution(abc_df),
        "warehouse_heatmap_baseline.html": viz.plot_warehouse_heatmap(baseline_map, layout, "Baseline Layout — SKU Velocity Heatmap"),
        "warehouse_heatmap_optimized.html": viz.plot_warehouse_heatmap(optimized_map, layout, "Optimized (ABC) Layout — SKU Velocity Heatmap"),
        "before_after_kpis.html": viz.plot_before_after_bar(sim_results["baseline_summary"], sim_results["optimized_summary"]),
        "batch_distance_trend.html": viz.plot_batch_distance_trend(sim_results["baseline_batches"], sim_results["optimized_batches"]),
    }
    for filename, fig in figs.items():
        fig.write_html(os.path.join(FIGURES_DIR, filename))
    print(f"    Saved {len(figs)} interactive figures.")

    print("\nPipeline complete. Launch the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main()
