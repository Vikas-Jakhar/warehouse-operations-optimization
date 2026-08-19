"""
data_generator.py
==================
Generates realistic synthetic warehouse datasets:

    1. inventory.csv        -> SKU master data (volume, weight, cost, pick frequency)
    2. warehouse_layout.csv -> Physical storage locations (zone/aisle/rack/shelf, distances)
    3. order_history.csv    -> Historical customer orders (SKU-level order lines)

The generator uses a Zipf / power-law popularity distribution for SKU pick
frequency, which mirrors real-world warehouse demand skew (a small number of
SKUs account for the majority of picks) -- exactly the property that makes
ABC / slotting optimization worthwhile.

Run directly:
    python -m src.data_generator --n_skus 500 --n_orders 20000 --seed 42
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

CATEGORIES = [
    "Electronics", "Grocery", "Apparel", "Home & Garden", "Toys",
    "Sporting Goods", "Office Supplies", "Health & Beauty", "Automotive",
    "Pet Supplies",
]

RAW_DIR = os.path.join("data", "raw")


@dataclass
class WarehouseConfig:
    """Physical warehouse dimensions used for layout generation."""
    n_zones: int = 5                 # Zones A..E (A closest to dispatch)
    aisles_per_zone: int = 6
    racks_per_aisle: int = 8
    shelves_per_rack: int = 4
    aisle_width_m: float = 3.0       # horizontal spacing between aisles
    rack_depth_m: float = 1.2        # depth spacing between racks along an aisle
    shelf_height_penalty_m: float = 0.4  # small extra "reach" cost per shelf level
    zone_gap_m: float = 6.0          # extra horizontal gap between zones


# --------------------------------------------------------------------------- #
# Inventory generation
# --------------------------------------------------------------------------- #

def generate_inventory(n_skus: int, seed: int = 42) -> pd.DataFrame:
    """Generate SKU master data with a Zipf-distributed pick frequency."""
    rng = np.random.default_rng(seed)

    sku_ids = [f"SKU-{i:05d}" for i in range(1, n_skus + 1)]
    categories = rng.choice(CATEGORIES, size=n_skus)
    item_names = [f"{cat} Item {i}" for i, cat in zip(range(1, n_skus + 1), categories)]

    # Zipf-like popularity: rank-based power law, then shuffled so popularity
    # isn't trivially correlated with SKU id order.
    ranks = np.arange(1, n_skus + 1)
    raw_popularity = 1.0 / np.power(ranks, 0.9)
    rng.shuffle(raw_popularity)
    pick_frequency = raw_popularity / raw_popularity.sum()

    unit_volume = rng.lognormal(mean=-2.0, sigma=0.8, size=n_skus).round(4)   # m^3
    unit_volume = np.clip(unit_volume, 0.001, 2.0)
    weight = (unit_volume * rng.uniform(150, 900, size=n_skus)).round(2)       # kg proxy
    unit_cost = rng.lognormal(mean=2.5, sigma=1.0, size=n_skus).round(2)       # currency

    df = pd.DataFrame({
        "SKU_ID": sku_ids,
        "Item_Name": item_names,
        "Category": categories,
        "Unit_Volume_m3": unit_volume,
        "Weight_kg": weight,
        "Unit_Cost": unit_cost,
        "Pick_Frequency": pick_frequency,
    })
    df = df.sort_values("Pick_Frequency", ascending=False).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Warehouse layout generation
# --------------------------------------------------------------------------- #

def generate_warehouse_layout(cfg: WarehouseConfig = WarehouseConfig(), seed: int = 42) -> pd.DataFrame:
    """
    Generate physical storage locations arranged as Zone -> Aisle -> Rack -> Shelf.

    Dispatch / depot is fixed at coordinate (0, 0). Zone A is placed closest to
    dispatch, subsequent zones (B, C, D, E ...) progressively farther away --
    mimicking a real warehouse where "golden zones" nearest the dock are
    the most desirable (and expensive) real estate.
    """
    rng = np.random.default_rng(seed)
    zone_letters = [chr(ord("A") + i) for i in range(cfg.n_zones)]

    records = []
    loc_counter = 1
    for zi, zone in enumerate(zone_letters):
        zone_x_offset = zi * (cfg.aisles_per_zone * cfg.aisle_width_m + cfg.zone_gap_m)
        for aisle in range(1, cfg.aisles_per_zone + 1):
            x = zone_x_offset + aisle * cfg.aisle_width_m
            for rack in range(1, cfg.racks_per_aisle + 1):
                y = rack * cfg.rack_depth_m
                for shelf in range(1, cfg.shelves_per_rack + 1):
                    location_id = f"LOC-{loc_counter:05d}"
                    # Manhattan distance from dispatch dock at (0, 0), plus a
                    # small penalty for higher (harder to reach) shelves.
                    distance = x + y + shelf * cfg.shelf_height_penalty_m
                    capacity = int(rng.integers(20, 200))
                    records.append({
                        "Location_ID": location_id,
                        "Zone": zone,
                        "Aisle": aisle,
                        "Rack": rack,
                        "Shelf": shelf,
                        "X_Coord_m": round(x, 2),
                        "Y_Coord_m": round(y, 2),
                        "Distance_to_Dispatch_m": round(distance, 2),
                        "Capacity_Units": capacity,
                    })
                    loc_counter += 1

    df = pd.DataFrame(records)
    return df.sort_values("Distance_to_Dispatch_m").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Order history generation
# --------------------------------------------------------------------------- #

def generate_order_history(
    inventory: pd.DataFrame,
    n_orders: int = 20000,
    start_date: str = "2024-01-01",
    days: int = 180,
    seed: int = 42,
    max_lines_per_order: int = 5,
) -> pd.DataFrame:
    """
    Generate order-line-level transaction history. SKUs are sampled according
    to their `Pick_Frequency` weight, producing the Pareto demand skew that
    ABC classification is designed to exploit.
    """
    rng = np.random.default_rng(seed)

    sku_ids = inventory["SKU_ID"].values
    weights = inventory["Pick_Frequency"].values
    weights = weights / weights.sum()

    start = pd.Timestamp(start_date)
    order_ids, timestamps, skus, qtys = [], [], [], []

    for order_num in range(1, n_orders + 1):
        order_id = f"ORD-{order_num:06d}"
        ts = start + pd.Timedelta(seconds=int(rng.integers(0, days * 24 * 3600)))
        n_lines = int(rng.integers(1, max_lines_per_order + 1))
        chosen_skus = rng.choice(sku_ids, size=n_lines, replace=False, p=weights)
        for sku in chosen_skus:
            order_ids.append(order_id)
            timestamps.append(ts)
            skus.append(sku)
            qtys.append(int(rng.integers(1, 10)))

    df = pd.DataFrame({
        "Order_ID": order_ids,
        "Timestamp": timestamps,
        "SKU_ID": skus,
        "Quantity_Ordered": qtys,
    })
    return df.sort_values("Timestamp").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def generate_all(n_skus: int = 500, n_orders: int = 20000, seed: int = 42,
                  out_dir: str = RAW_DIR) -> dict[str, pd.DataFrame]:
    os.makedirs(out_dir, exist_ok=True)

    inventory = generate_inventory(n_skus=n_skus, seed=seed)
    layout = generate_warehouse_layout(cfg=WarehouseConfig(), seed=seed)

    if len(layout) < len(inventory):
        raise ValueError(
            f"Warehouse layout has {len(layout)} locations but there are "
            f"{len(inventory)} SKUs. Increase WarehouseConfig dimensions."
        )

    orders = generate_order_history(inventory, n_orders=n_orders, seed=seed)

    inventory.to_csv(os.path.join(out_dir, "inventory.csv"), index=False)
    layout.to_csv(os.path.join(out_dir, "warehouse_layout.csv"), index=False)
    orders.to_csv(os.path.join(out_dir, "order_history.csv"), index=False)

    return {"inventory": inventory, "layout": layout, "orders": orders}


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic warehouse datasets.")
    parser.add_argument("--n_skus", type=int, default=500)
    parser.add_argument("--n_orders", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default=RAW_DIR)
    args = parser.parse_args()

    data = generate_all(n_skus=args.n_skus, n_orders=args.n_orders, seed=args.seed, out_dir=args.out_dir)
    print(f"Generated {len(data['inventory'])} SKUs, {len(data['layout'])} locations, "
          f"{len(data['orders'])} order lines -> {args.out_dir}")


if __name__ == "__main__":
    main()
