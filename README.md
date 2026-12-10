# Pac-Man Adversarial Search Lab

A lightweight, cross-platform (Windows & Linux) Python simulator built for a **University Artificial Intelligence Course Project** comparing two classical adversarial game-tree search algorithms:

- **System A:** Standard Multi-Agent Minimax
- **System B:** Multi-Agent Minimax with Alpha-Beta Pruning (Default & 1-Step Move Ordering)

Modeled on standard multi-agent Pac-Man search rules (`+10` pellet, `+500` maze clear, `-1` per step, `-500` caught by ghost) with **zero external dependencies** required to run the simulator.

---

## Quick Start (Windows & Linux)

- **Windows:** Double-click `run_windows.bat` (or run `py -3 pacman_sim.py` in PowerShell / CMD).
- **Linux / macOS:** Run `./run_linux.sh` (or `python3 pacman_sim.py`).

See [SETUP_WINDOWS_AND_LINUX.md](SETUP_WINDOWS_AND_LINUX.md) for full setup instructions and CLI flags.

---

## Interactive All-Roles Practice Modes

Every team member can launch `pacman_sim.py` and step through every part of the project:

| Menu Option | CLI Flag | Focus Area | What You Learn |
| :---: | :--- | :--- | :--- |
| **1** | `--compare` | **Role 1: Project Lead** | Live PEAS scoring + side-by-side node/runtime comparison proving 100% identical root decisions. |
| **2** | `--explain` | **Role 2: System A (Minimax)** | Term-by-term breakdown of `Eval(s)` (`score`, `food_bonus`, `remaining_food`, `ghost_penalty`) and exhaustive `O(b^m)` search. |
| **3** | `--trace` | **Role 3: System B (Alpha-Beta)** | Indented live trace of `alpha` / `beta` bounds and exact cutoffs across `Pac-Man -> Ghost 1 -> Ghost 2`. |
| **4** | `--timed-race` | **Role 3: Real-Time Budget** | Live 100 ms iterative-deepening depth race showing how many extra plies Alpha-Beta reaches. |
| **5** | `--play` | **Live ASCII Practice** | Watch Pac-Man navigate `miniClassic`, `smallClassic`, or `mediumClassic` against chasing or random ghosts. |
| **6** | `--quiz` | **All Members: Defense Drill** | Interactive 20-question oral defense practice covering all roles, theory, results, and ethics. |
| **7** | `--benchmark` | **Full Empirical Suite** | Reproduces all RQ1 / RQ2 / RQ3 measurements into `results.json` and `results_summary.csv`. |

---

## Summary of Empirical Benchmark Findings

1. **Node Reduction (RQ1):** On `smallClassic` (2 ghosts) at depth 4, Ordered Alpha-Beta cuts expanded nodes by **92.5%** (`110,861` down to `8,300`) and runs **6.7x faster** (`300.1 ms` down to `44.8 ms`) while returning **100% identical root minimax decisions**.
2. **100 ms Per-Move Cap (RQ2):** Under iterative deepening with a 100 ms limit, Alpha-Beta consistently completes **~1.1 full plies deeper** than Standard Minimax (`4.60` vs. `3.51` plies on `smallClassic`; `4.25` vs. `3.14` on `mediumClassic`).
3. **Ghost Policies (RQ3):** Depth-2 agents win **80%** of matches against random wandering ghosts vs. **10%** against coordinated chasing ghosts, with Alpha-Beta cutting ~70% of nodes per move.

---

## Repository Contents

```text
.
├── pacman_sim.py                  # Core zero-dependency simulator & interactive all-roles lab
├── generate_charts.py             # Monochrome 300 DPI matplotlib chart generator (optional)
├── run_windows.bat                # One-click Windows launcher
├── run_linux.sh                   # Linux / macOS bash launcher
├── requirements-charts.txt        # Optional chart dependencies (matplotlib, pillow)
├── SETUP_WINDOWS_AND_LINUX.md     # Cross-platform installation & CLI walkthrough
├── results.json                   # Complete raw empirical benchmark output
├── results_summary.csv            # Experiment 1 node & runtime summary CSV
└── charts/                        # Monochrome empirical figures (RQ1, RQ2, RQ3)
```
