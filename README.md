# Matchmaking & Team Formation from a Player Queue (1v1, 2v2, 3v3)

**Course:** CSE 620 — Combinatorial Optimization  
**Author:** Diego Emilio Chequer Cabrera  
**Semester:** Fall 2026  

---

## Overview
This project formulates multi-mode online game matchmaking (**1v1**, **2v2**, **3v3**) from a waiting player queue as a constrained combinatorial partitioning optimization problem. Using real ranked Rocket League player and match metadata collected via the Ballchasing API (mixing the author's uploaded replays and public ranked replays across Bronze I through Supersonic Legend), we compare four optimization methods under a unified evaluation budget:

1. **Greedy / FIFO Baseline (`solve_greedy_fifo`)** — processes units in descending wait-time order and greedily assigns matches.
2. **Hill Climbing with Random Restarts (`solve_hill_climbing`)** — stochastic local search over a feasibility-preserving unit-swap neighborhood.
3. **Simulated Annealing (`solve_simulated_annealing`)** — geometric cooling schedule over the unit-swap neighborhood.
4. **Grouping Genetic Algorithm (`solve_genetic_algorithm`)** — match-preserving GGA crossover, duo-safe decoding, swap mutation, tournament selection, and elitism.

---

## Directory Structure

```text
.
├── data/
│   └── processed/
│       ├── player_pool.pkl            # Fast pickled DataFrame of unique real players
│       ├── player_pool.csv            # Human-readable normalized player pool
│       ├── real_matches.pkl           # Pickled real Ballchasing match metadata
│       ├── real_matches.csv           # Human-readable real match metadata
│       ├── instances.pkl              # Pickled benchmark queue snapshots (1v1/2v2/3v3 x N=24,60,120 x 10 seeds)
│       └── sample_instances/          # Sample queue JSON snapshots for inspection
├── notebooks/
│   └── matchmaking_experiments.ipynb  # Interactive notebook, single-instance inspection, and benchmarks
├── outputs/
│   ├── figures/                       # Plots (fig1_*.png .. fig5_*.png)
│   ├── samples/                       # Sample formed matchups (CSV) and metric summaries (JSON)
│   ├── exp1_benchmark.csv             # Main benchmark results (90 instances x 4 algorithms)
│   ├── exp2_ga_sweep.csv              # GA hyperparameter sweep results
│   ├── exp2_sa_sweep.csv              # SA hyperparameter sweep results
│   ├── exp3_party_density.csv         # Party/duo density experiment results
│   └── exp3_weight_presets.csv        # Objective weight trade-off results
├── src/
│   ├── spike_ballchasing.py           # Initial API schema & endpoint verification spike
│   ├── data_prep.py                   # Ballchasing ingestion, normalization, queue generator, & pickling
│   ├── solvers.py                     # Problem representation, cost function, & 4 optimization algorithms
│   └── experiments.py                 # Full experimental suite, sample outputs, & figure generation
├── PROJECT_TRACKER.md                 # Live roadmap & deliverable checklist
└── README.md                          # This file
```

---

## Setup & Installation

Requirements: Python 3.11+ (tested on Python 3.14) and `uv` (or standard `pip`).

```bash
uv venv .venv
uv pip install --python .venv/bin/python numpy pandas matplotlib requests jupyter ipykernel python-dotenv
```

*(Optional — only needed if re-fetching raw data from Ballchasing API)*: create a `.env` file in the project root containing:
```text
BALLCHASING_TOKEN=your_ballchasing_api_token
```

---

## How to Run

### 1. Data Ingestion & Pickling *(Already precomputed in `data/processed/`)*
```bash
.venv/bin/python src/data_prep.py
```
- **Inputs:** `BALLCHASING_TOKEN` in `.env`; queries `ranked-duels` (1v1), `ranked-doubles` (2v2), and `ranked-standard` (3v3).
- **Preconditions:** Active internet connection and valid Ballchasing API token.
- **Outputs:** `data/processed/player_pool.{pkl,csv}`, `real_matches.{pkl,csv}`, `instances.pkl`, and `sample_instances/*.json`.

### 2. Full Experimental Suite
```bash
.venv/bin/python -u src/experiments.py
```
- **Inputs:** Pickled files in `data/processed/`.
- **Parameters:** `eval_budget = 15000`, `N in {24, 60, 120}`, `modes in {1v1, 2v2, 3v3}`, `10` seeds per `(mode, N)` for Experiment 1, `5` seeds for Experiments 2–3.
- **Outputs:** `outputs/exp*.csv`, `outputs/samples/*.{csv,json}`, and `outputs/figures/fig*.png`.

### 3. Interactive Jupyter Notebook
```
Run through the notebook.
```

---

## Input & Output Formats

- **Player Pool (`player_pool.csv`):** Each row is a deduplicated Rocket League player with `mode` (`1v1`/`2v2`/`3v3`), `team_size` (`1`/`2`/`3`), `player_uid`, `name`, `region`, `tier`, `division`, `rank_name`, `mmr`, average match stats (`goals_per_game`, `assists_per_game`, `saves_per_game`, `shots_per_game`, `score_per_game`, `pct_offensive_third`, `pct_defensive_third`), and derived `playstyle` (`Striker`, `Playmaker`, `Anchor`).
- **Queue Snapshot (`sample_queue_*.json`):** List of $N$ queued player dictionaries adding simulated `wait_time` (seconds) and `party_id` (`null` or `duo_k`).
- **Sample Matchups (`outputs/samples/sample_*_N24_*.csv`):** Each row represents one formed match (`match`, `team_a`, `team_b`, `avg_mmr_a`, `avg_mmr_b`, `mmr_gap`, `lobby_spread`).
- **Precondition on $N$:** Queue size $N$ must be divisible by $2k$ (where $k \in \{1, 2, 3\}$ is team size), and total duo count must not exceed $2M = N / k$.
