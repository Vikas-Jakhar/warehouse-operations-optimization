# 📦 Warehouse Management and Operations Optimization

An end-to-end, GitHub-ready project that simulates a distribution-center
warehouse, applies **ABC (Pareto) classification and slotting optimization**,
and quantifies the operational impact through **pick-route simulation** —
all wrapped in an **interactive Streamlit dashboard**.

> **Headline result:** ABC-optimized slotting reduces average pick-travel
> distance and cycle time by **~15–20%** and increases order throughput by a
> comparable margin, versus a random/legacy slotting baseline — reproducible
> end-to-end from synthetic data.

---

## 🧭 Project Overview

Warehouses lose enormous productivity to **travel time** — the time pickers
spend walking between storage locations rather than picking. This project
demonstrates a classic, high-ROI operations research lever: **slot your
fastest-moving SKUs closest to the dispatch dock**.

The pipeline:

1. **Generate** realistic inventory, warehouse layout, and order-history data
   (Zipf-distributed demand, mirroring real warehouse skew).
2. **Classify** SKUs into A/B/C velocity tiers via Pareto analysis of actual
   order history.
3. **Optimize slotting**: reassign Class A SKUs to the nearest locations,
   Class C to the farthest.
4. **Simulate** batch-picking routes (S-Shape or Nearest-Neighbor TSP
   heuristics) over both the baseline and optimized layouts.
5. **Visualize** everything in an interactive Streamlit dashboard, including
   a live "Simulation Playground."

---

## 🗂️ Repository Structure

```text
warehouse-operations-optimization/
│
├── data/
│   ├── raw/                  # Generated: inventory.csv, warehouse_layout.csv, order_history.csv
│   └── processed/            # Generated: abc_classification.csv, *_slotting.csv, simulation_summary.csv
├── src/
│   ├── __init__.py
│   ├── data_generator.py     # Synthetic data generation
│   ├── slotting_optimization.py  # ABC classification + slotting
│   ├── simulation.py         # Pick-route simulation & KPI evaluation
│   └── visualize.py          # Shared Plotly chart builders
├── app.py                    # Streamlit interactive dashboard
├── outputs/
│   └── figures/               # Exported interactive HTML charts
├── main.py                   # End-to-end CLI pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/<your-username>/warehouse-operations-optimization.git
cd warehouse-operations-optimization

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

---

## 🚀 Usage

### Option A — Run the full CLI pipeline

```bash
python main.py --n_skus 500 --n_orders 20000 --batch_size 5 --routing_strategy s_shape
```

This will:
- Generate datasets into `data/raw/`
- Produce ABC classification & slotting maps into `data/processed/`
- Run the baseline-vs-optimized simulation and print improvement KPIs
- Export interactive charts into `outputs/figures/`

### Option B — Launch the interactive dashboard

```bash
streamlit run app.py
```

The app auto-generates data on first run (cached), and lets you tune the
simulation (batch size, routing strategy) live from the sidebar.

### Individual module usage

```bash
python -m src.data_generator --n_skus 500 --n_orders 20000
python -m src.slotting_optimization
python -m src.simulation
```

---

## 🧮 Methodology

### 1. Data Generation
- **Inventory**: SKU ID, item name, category, unit volume (m³), weight,
  unit cost, and a Zipf/power-law-distributed pick frequency (a small % of
  SKUs drive most demand — realistic warehouse skew).
- **Warehouse layout**: Zones (A–E) → Aisles → Racks → Shelves, with each
  location's Manhattan distance to the dispatch dock computed from its
  physical coordinates.
- **Order history**: Order lines sampled with probability proportional to
  each SKU's pick frequency, over a configurable historical window.

### 2. ABC Classification
Cumulative-percentage Pareto analysis on **actual pick volume** from order
history (not just the synthetic frequency label):
- **Class A**: SKUs contributing the first ~80% of total picks
- **Class B**: next ~15% (up to ~95% cumulative)
- **Class C**: remaining ~5% (long tail)

### 3. Slotting Optimization
- **Baseline**: SKUs randomly assigned to locations (simulates a legacy
  warehouse with no velocity-based slotting).
- **Optimized**: Locations sorted by ascending distance-to-dispatch; SKUs
  sorted by ABC class then pick volume; filled in matching order so Class A
  occupies the "golden zone" nearest the dock.

### 4. Pick-Route Simulation
Orders are grouped into **pick batches** (configurable batch size). For each
batch, the unique pick locations are routed using one of two heuristics:

- **S-Shape (Serpentine)**: the picker traverses each aisle containing a
  pick location fully, snaking through the warehouse — the most common
  real-world manual-picking strategy.
- **Nearest-Neighbor (Greedy TSP)**: from the current position, always
  travel to the nearest unvisited pick — a stronger heuristic used in
  more sophisticated pick-path optimization systems.

Cycle time = travel time (distance ÷ picker speed) + pick time (per line) +
batch setup time. Throughput = orders completed ÷ total cycle time.

### 5. KPI Comparison
The same order batches are run against both the baseline and optimized
slotting maps, isolating the effect of slotting strategy alone, and
producing:
- % reduction in average travel distance
- % reduction in average pick cycle time
- % increase in order throughput (orders/hour)

---

## 📊 Dashboard Preview

The Streamlit app (`app.py`) has four tabs:

| Tab | Contents |
|---|---|
| 🏠 **Overview** | KPI cards (SKUs, distance, cycle time, throughput), before/after bar chart, raw data preview |
| 🗺️ **Warehouse Heatmap** | Side-by-side 2D scatter maps of baseline vs. optimized SKU velocity placement |
| 📈 **ABC Curve** | Interactive Pareto curve + SKU-count/pick-share bar chart by class |
| 🎛️ **Simulation Playground** | Sliders for batch size & routing strategy, live-recalculated savings and per-batch distance trend |

---

## 🔧 Configuration Reference

| Parameter | Location | Default | Description |
|---|---|---|---|
| `n_skus` | CLI / sidebar | 500 | Number of SKUs to generate |
| `n_orders` | CLI / sidebar | 20,000 | Number of historical order lines |
| `batch_size` | CLI / sidebar | 5 | Orders combined per pick trip (batch picking) |
| `routing_strategy` | CLI / sidebar | `s_shape` | `s_shape` or `nearest_neighbor` |
| `max_batches` | CLI / sidebar | 300 | Batches simulated (caps runtime) |
| `picker_speed_mps` | `SimulationConfig` | 1.3 m/s | Average walking speed |
| `pick_time_sec` | `SimulationConfig` | 8.0 s | Time per order line picked |

---

## 🧱 Tech Stack

- **Python 3.10+**
- **pandas / numpy** — data generation & analysis
- **Streamlit** — interactive dashboard
- **Plotly** — interactive charts (ABC curve, heatmaps, KPI bars)

---

## 📈 Extending the Project

- Swap the synthetic generator for a real dataset (e.g., the *Online Retail
  II* Kaggle dataset) by mapping its `StockCode`/`InvoiceNo`/`Quantity`
  columns into the `inventory.csv` / `order_history.csv` schema.
- Add a genuine 2-opt or OR-Tools VRP solver for pick-path routing.
- Model multiple simultaneous pickers / congestion.
- Add seasonality or promotional demand spikes to the order generator.

---

## 📄 License

MIT — free to use, modify, and extend for educational or portfolio purposes.
