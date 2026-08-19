"""
simulation.py
==============
Simulates order-picking workflows over a warehouse layout + slotting map and
quantifies operational KPIs: total travel distance, pick cycle time, and
order throughput.

Two routing heuristics are implemented:

    * "s_shape"          -> Classic S-Shape (Serpentine) routing: the picker
                             traverses each aisle that contains a pick fully,
                             snaking left-to-right through the warehouse.
    * "nearest_neighbor"  -> Greedy nearest-neighbor TSP heuristic: from the
                             current position, always travel to the closest
                             unvisited pick location.

Orders are grouped into "pick batches" of `batch_size` orders (batch
picking), which is standard practice for improving picker productivity.

The module exposes `run_simulation(...)` which can be called both from the
CLI (`main.py`) and interactively from the Streamlit app (for the
"Simulation Playground" tab), so the two stay perfectly consistent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PROCESSED_DIR = os.path.join("data", "processed")

# --------------------------------------------------------------------------- #
# Operational assumptions (tweakable from the Streamlit playground)
# --------------------------------------------------------------------------- #

DEFAULT_PICKER_SPEED_MPS = 1.3       # average walking speed, meters/second
DEFAULT_PICK_TIME_SEC = 8.0          # time to pick+scan one order line
DEFAULT_SETUP_TIME_SEC = 30.0        # time to start/close a pick batch


@dataclass
class SimulationConfig:
    batch_size: int = 5              # orders combined per pick batch (batch picking)
    routing_strategy: str = "s_shape"  # "s_shape" | "nearest_neighbor"
    picker_speed_mps: float = DEFAULT_PICKER_SPEED_MPS
    pick_time_sec: float = DEFAULT_PICK_TIME_SEC
    setup_time_sec: float = DEFAULT_SETUP_TIME_SEC
    max_batches: int | None = 300     # cap batches simulated for speed; None = all
    seed: int = 42


# --------------------------------------------------------------------------- #
# Routing distance heuristics
# --------------------------------------------------------------------------- #

def _s_shape_distance(points: pd.DataFrame) -> float:
    """
    Simplified S-Shape / serpentine routing distance.

    `points` must contain X_Coord_m (aisle position) and Y_Coord_m (depth
    into the aisle) for every pick location in the batch. The picker starts
    and ends at the dispatch dock (0, 0).

    Model:
      - Group picks by aisle (unique X coordinate).
      - Within each visited aisle, the picker must travel to the deepest
        required pick and back out: vertical cost = 2 * max(Y) per aisle.
      - The picker moves horizontally between dispatch and the visited
        aisles in ascending order, then returns to dispatch: horizontal
        cost = sum of consecutive distances along the path
        [0, x_1, x_2, ..., x_n, 0].
    """
    if points.empty:
        return 0.0

    aisle_depth = points.groupby("X_Coord_m")["Y_Coord_m"].max()
    vertical = 2.0 * aisle_depth.sum()

    xs = sorted(aisle_depth.index.tolist())
    path = [0.0] + xs + [0.0]
    horizontal = sum(abs(path[i + 1] - path[i]) for i in range(len(path) - 1))

    return float(horizontal + vertical)


def _nearest_neighbor_distance(points: pd.DataFrame) -> float:
    """
    Greedy nearest-neighbor TSP heuristic starting and ending at dispatch
    (0, 0). Distances are Manhattan (aligned with warehouse aisle travel).
    """
    if points.empty:
        return 0.0

    coords = points[["X_Coord_m", "Y_Coord_m"]].to_numpy()
    unvisited = list(range(len(coords)))
    current = np.array([0.0, 0.0])
    total = 0.0

    while unvisited:
        dists = [np.abs(coords[i] - current).sum() for i in unvisited]
        nearest_idx = int(np.argmin(dists))
        chosen = unvisited.pop(nearest_idx)
        total += dists[nearest_idx]
        current = coords[chosen]

    total += float(np.abs(current).sum())  # return to dispatch
    return total


def compute_route_distance(points: pd.DataFrame, strategy: str) -> float:
    if strategy == "s_shape":
        return _s_shape_distance(points)
    elif strategy == "nearest_neighbor":
        return _nearest_neighbor_distance(points)
    raise ValueError(f"Unknown routing strategy: {strategy}")


# --------------------------------------------------------------------------- #
# Batch construction & simulation
# --------------------------------------------------------------------------- #

def _build_batches(orders: pd.DataFrame, batch_size: int, seed: int) -> list[list[str]]:
    """Group Order_IDs into fixed-size batches (batch picking)."""
    order_ids = orders["Order_ID"].drop_duplicates().tolist()
    rng = np.random.default_rng(seed)
    rng.shuffle(order_ids)
    return [order_ids[i:i + batch_size] for i in range(0, len(order_ids), batch_size)]


def simulate_layout(
    orders: pd.DataFrame,
    slotting_map: pd.DataFrame,
    layout: pd.DataFrame,
    config: SimulationConfig,
) -> pd.DataFrame:
    """
    Run the pick-batch simulation for a given slotting map (baseline or
    optimized) and return a per-batch metrics DataFrame.
    """
    loc_lookup = slotting_map.set_index("SKU_ID")[["Location_ID"]]
    coord_lookup = layout.set_index("Location_ID")[["X_Coord_m", "Y_Coord_m", "Distance_to_Dispatch_m"]]

    order_sku = orders.merge(loc_lookup, on="SKU_ID", how="inner")
    order_sku = order_sku.merge(coord_lookup, on="Location_ID", how="left")

    batches = _build_batches(orders, config.batch_size, config.seed)
    if config.max_batches:
        batches = batches[: config.max_batches]

    records = []
    grouped = {oid: df for oid, df in order_sku.groupby("Order_ID")}

    for batch_orders in batches:
        batch_lines = pd.concat(
            [grouped[o] for o in batch_orders if o in grouped],
            ignore_index=True,
        ) if any(o in grouped for o in batch_orders) else pd.DataFrame()

        if batch_lines.empty:
            continue

        unique_locations = batch_lines.drop_duplicates(subset="Location_ID")
        distance = compute_route_distance(unique_locations, config.routing_strategy)

        n_lines = len(batch_lines)
        n_orders_in_batch = batch_lines["Order_ID"].nunique()

        travel_time_sec = distance / config.picker_speed_mps
        pick_time_sec = n_lines * config.pick_time_sec
        total_time_sec = travel_time_sec + pick_time_sec + config.setup_time_sec

        records.append({
            "n_orders": n_orders_in_batch,
            "n_lines": n_lines,
            "n_locations": len(unique_locations),
            "distance_m": distance,
            "travel_time_sec": travel_time_sec,
            "pick_time_sec": pick_time_sec,
            "total_time_sec": total_time_sec,
            "orders_per_hour": n_orders_in_batch / (total_time_sec / 3600.0) if total_time_sec > 0 else 0.0,
        })

    return pd.DataFrame(records)


def summarize(batch_metrics: pd.DataFrame) -> dict:
    if batch_metrics.empty:
        return {k: 0.0 for k in [
            "avg_distance_m", "avg_cycle_time_sec", "avg_orders_per_hour",
            "total_distance_m", "total_time_sec", "n_batches",
        ]}
    return {
        "avg_distance_m": batch_metrics["distance_m"].mean(),
        "avg_cycle_time_sec": batch_metrics["total_time_sec"].mean(),
        "avg_orders_per_hour": batch_metrics["orders_per_hour"].mean(),
        "total_distance_m": batch_metrics["distance_m"].sum(),
        "total_time_sec": batch_metrics["total_time_sec"].sum(),
        "n_batches": len(batch_metrics),
    }


def compare_layouts(
    orders: pd.DataFrame,
    baseline_map: pd.DataFrame,
    optimized_map: pd.DataFrame,
    layout: pd.DataFrame,
    config: SimulationConfig,
) -> dict:
    """
    Run the simulation for both baseline and optimized slotting maps under
    identical order batches / config, and compute % improvement KPIs.
    """
    baseline_metrics = simulate_layout(orders, baseline_map, layout, config)
    optimized_metrics = simulate_layout(orders, optimized_map, layout, config)

    baseline_summary = summarize(baseline_metrics)
    optimized_summary = summarize(optimized_metrics)

    def pct_reduction(before, after):
        """% decrease from before -> after (used for distance & cycle time, where lower is better)."""
        if before == 0:
            return 0.0
        return (before - after) / before * 100.0

    def pct_increase(before, after):
        """% increase from before -> after (used for throughput, where higher is better)."""
        if before == 0:
            return 0.0
        return (after - before) / before * 100.0

    improvement = {
        "distance_improvement_pct": pct_reduction(
            baseline_summary["avg_distance_m"], optimized_summary["avg_distance_m"]),
        "cycle_time_improvement_pct": pct_reduction(
            baseline_summary["avg_cycle_time_sec"], optimized_summary["avg_cycle_time_sec"]),
        "throughput_improvement_pct": pct_increase(
            baseline_summary["avg_orders_per_hour"], optimized_summary["avg_orders_per_hour"]),
    }

    return {
        "baseline_batches": baseline_metrics,
        "optimized_batches": optimized_metrics,
        "baseline_summary": baseline_summary,
        "optimized_summary": optimized_summary,
        "improvement": improvement,
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run_simulation(
    orders: pd.DataFrame,
    layout: pd.DataFrame,
    baseline_map: pd.DataFrame,
    optimized_map: pd.DataFrame,
    config: SimulationConfig | None = None,
) -> dict:
    config = config or SimulationConfig()
    return compare_layouts(orders, baseline_map, optimized_map, layout, config)


def main():
    orders = pd.read_csv(os.path.join("data", "raw", "order_history.csv"))
    layout = pd.read_csv(os.path.join("data", "raw", "warehouse_layout.csv"))
    baseline_map = pd.read_csv(os.path.join(PROCESSED_DIR, "baseline_slotting.csv"))
    optimized_map = pd.read_csv(os.path.join(PROCESSED_DIR, "optimized_slotting.csv"))

    config = SimulationConfig(batch_size=5, routing_strategy="s_shape", max_batches=300)
    results = run_simulation(orders, layout, baseline_map, optimized_map, config)

    print("=== Baseline (legacy slotting) ===")
    print(results["baseline_summary"])
    print("\n=== Optimized (ABC slotting) ===")
    print(results["optimized_summary"])
    print("\n=== Improvement ===")
    print(results["improvement"])

    out_path = os.path.join(PROCESSED_DIR, "simulation_summary.csv")
    pd.DataFrame([
        {"scenario": "baseline", **results["baseline_summary"]},
        {"scenario": "optimized", **results["optimized_summary"]},
    ]).to_csv(out_path, index=False)
    print(f"\nSaved summary -> {out_path}")


if __name__ == "__main__":
    main()
