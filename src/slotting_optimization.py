"""
slotting_optimization.py
=========================
ABC (Pareto) classification of SKUs based on pick velocity, and slotting
optimization that assigns high-velocity (Class A) SKUs to the storage
locations closest to the dispatch dock.

Two slotting strategies are produced so they can be compared later in
`simulation.py`:

    * BASELINE  -> "legacy" / random assignment (no attempt to align
                   velocity with distance -- typical of many real-world
                   warehouses that slot by arrival date or category only).
    * OPTIMIZED -> ABC-based slotting: Class A closest to dispatch,
                   Class B in the middle band, Class C farthest away.

Outputs:
    data/processed/abc_classification.csv
    data/processed/baseline_slotting.csv
    data/processed/optimized_slotting.csv
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

PROCESSED_DIR = os.path.join("data", "processed")


# --------------------------------------------------------------------------- #
# ABC Classification
# --------------------------------------------------------------------------- #

def compute_abc_classification(
    inventory: pd.DataFrame,
    orders: pd.DataFrame,
    class_a_cutoff: float = 0.80,
    class_b_cutoff: float = 0.95,
) -> pd.DataFrame:
    """
    Classify SKUs into A/B/C classes using cumulative pick-volume Pareto
    analysis derived from actual order history (more realistic than relying
    purely on the synthetic `Pick_Frequency` field).

    Class A: SKUs making up the first `class_a_cutoff` (default 80%) of total picks.
    Class B: SKUs making up the next slice up to `class_b_cutoff` (default 95%).
    Class C: the remaining ~5% of picks (long tail).
    """
    picks = (
        orders.groupby("SKU_ID")["Quantity_Ordered"]
        .sum()
        .rename("Total_Picks")
        .reset_index()
    )

    df = inventory.merge(picks, on="SKU_ID", how="left")
    df["Total_Picks"] = df["Total_Picks"].fillna(0)

    df = df.sort_values("Total_Picks", ascending=False).reset_index(drop=True)
    total_picks = df["Total_Picks"].sum()
    df["Cumulative_Picks"] = df["Total_Picks"].cumsum()
    df["Cumulative_Pct"] = df["Cumulative_Picks"] / total_picks

    def classify(pct: float) -> str:
        if pct <= class_a_cutoff:
            return "A"
        elif pct <= class_b_cutoff:
            return "B"
        return "C"

    df["ABC_Class"] = df["Cumulative_Pct"].apply(classify)
    df["Pick_Share_Pct"] = (df["Total_Picks"] / total_picks * 100).round(3)

    return df[[
        "SKU_ID", "Item_Name", "Category", "Unit_Volume_m3", "Weight_kg",
        "Unit_Cost", "Total_Picks", "Pick_Share_Pct", "Cumulative_Pct", "ABC_Class",
    ]]


# --------------------------------------------------------------------------- #
# Slotting strategies
# --------------------------------------------------------------------------- #

def baseline_slotting(abc_df: pd.DataFrame, layout: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Legacy / random slotting: SKUs assigned to available locations in random
    order, independent of pick velocity. This represents a typical
    un-optimized warehouse where slotting was never revisited after initial
    receiving (e.g. slotted by arrival date / whatever bin was free).

    IMPORTANT: the candidate location pool is restricted to the *same* set of
    nearest locations used by `optimized_slotting` (rather than the full,
    larger warehouse footprint). This isolates the effect of *how SKUs are
    arranged* within the operational footprint -- the real lever slotting
    optimization controls -- from the unrelated effect of simply using less
    total storage. Both scenarios therefore occupy an identical set of
    locations; only the SKU-to-location assignment differs.
    """
    n_skus = len(abc_df)

    nearest_pool = layout.sort_values("Distance_to_Dispatch_m").iloc[:n_skus].reset_index(drop=True)
    # Use two INDEPENDENT permutations (different seeds) for locations vs. SKUs.
    # Using the same seed/random_state for both would (since both source frames
    # are pre-sorted -- one by proximity, one by velocity) apply an identical
    # positional shuffle to each and accidentally reconstruct a rank-aligned
    # (i.e. optimized) pairing. Independent permutations guarantee a genuinely
    # velocity-agnostic assignment.
    locations = nearest_pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    skus_shuffled = abc_df.sample(frac=1.0, random_state=seed + 12345).reset_index(drop=True)

    merged = pd.concat([skus_shuffled, locations], axis=1)
    merged = merged.rename(columns={"Distance_to_Dispatch_m": "Distance_to_Dispatch_m"})

    return merged[[
        "SKU_ID", "Item_Name", "ABC_Class", "Total_Picks",
        "Location_ID", "Zone", "Aisle", "Rack", "Shelf", "Distance_to_Dispatch_m",
    ]].rename(columns={"Total_Picks": "Total_Picks"})


def optimized_slotting(abc_df: pd.DataFrame, layout: pd.DataFrame) -> pd.DataFrame:
    """
    ABC-optimized slotting: sort locations by ascending distance to dispatch,
    then fill them in order with SKUs sorted by descending pick velocity.
    This guarantees Class A (highest velocity) SKUs occupy the nearest
    ("golden zone") slots, Class B the mid-band, and Class C the farthest
    locations -- the classic slotting heuristic used in real DC operations.
    """
    skus_sorted = abc_df.sort_values(
        ["ABC_Class", "Total_Picks"],
        ascending=[True, False],
        key=lambda col: col.map({"A": 0, "B": 1, "C": 2}) if col.name == "ABC_Class" else col,
    ).reset_index(drop=True)

    locations_sorted = layout.sort_values("Distance_to_Dispatch_m").reset_index(drop=True)
    locations_sorted = locations_sorted.iloc[: len(skus_sorted)].reset_index(drop=True)

    merged = pd.concat([skus_sorted, locations_sorted], axis=1)

    return merged[[
        "SKU_ID", "Item_Name", "ABC_Class", "Total_Picks",
        "Location_ID", "Zone", "Aisle", "Rack", "Shelf", "Distance_to_Dispatch_m",
    ]]


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run_slotting_pipeline(
    inventory: pd.DataFrame,
    layout: pd.DataFrame,
    orders: pd.DataFrame,
    out_dir: str = PROCESSED_DIR,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    os.makedirs(out_dir, exist_ok=True)

    abc_df = compute_abc_classification(inventory, orders)
    baseline = baseline_slotting(abc_df, layout, seed=seed)
    optimized = optimized_slotting(abc_df, layout)

    abc_df.to_csv(os.path.join(out_dir, "abc_classification.csv"), index=False)
    baseline.to_csv(os.path.join(out_dir, "baseline_slotting.csv"), index=False)
    optimized.to_csv(os.path.join(out_dir, "optimized_slotting.csv"), index=False)

    return {"abc": abc_df, "baseline": baseline, "optimized": optimized}


def main():
    inventory = pd.read_csv(os.path.join("data", "raw", "inventory.csv"))
    layout = pd.read_csv(os.path.join("data", "raw", "warehouse_layout.csv"))
    orders = pd.read_csv(os.path.join("data", "raw", "order_history.csv"))

    result = run_slotting_pipeline(inventory, layout, orders)

    class_counts = result["abc"]["ABC_Class"].value_counts()
    print("ABC classification complete:")
    print(class_counts)
    print(f"\nSaved: abc_classification.csv, baseline_slotting.csv, optimized_slotting.csv -> {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
