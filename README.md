# Pac-Man Adversarial Search Lab

A lightweight, cross-platform (Windows & Linux) Python simulator built for a **University Artificial Intelligence Course Project** comparing two classical adversarial game-tree search algorithms:

- **System A:** Standard Multi-Agent Minimax
- **System B:** Multi-Agent Minimax with Alpha-Beta Pruning (Default & 1-Step Move Ordering)

Modeled on the **UC Berkeley CS188 Pac-Man AI Projects** multi-agent benchmark formulation (DeNero & Klein, 2010) and standard adversarial search theory (Russell & Norvig, 2020; Knuth & Moore, 1975), with `+10` pellet, `+200` scared ghost capture, `+500` maze clear, `-1` per step, `-500` active ghost capture, legal `{North, South, East, West, Stop}` Pac-Man moves, power capsules (`o`), and per-ghost scared timers (`SCARED_TIME = 12`), written as a clean-room simulator with **zero external dependencies**.

---

## Quick Start (Windows & Linux)

### Option A: Interactive Web GUI Visualizer & Tracer (Recommended)
- **Windows:** Double-click `run_web_windows.bat` (or run `py -3 web_lab.py` / `py -3 pacman_sim.py --web`).
- **Linux / macOS:** Run `./run_web_linux.sh` (or `python3 web_lab.py` / `python3 pacman_sim.py --web`).
- Opens `http://127.0.0.1:8765` in your browser with zero external packages: live animated Pac-Man maze canvas, ghost danger zones, step scrubber, score/nodes timeline chart, inline metric calculation explanations (`Outcome/CAP`, `Score`, `Move (Val)`, `Nodes`, `Cutoffs`, `Avg ms/Move`), **multi-core Parallel Simulation (All 3 Algorithms Simultaneously)**, **auto-saved `.json.gz` simulation presets (`saved_runs/`)** for instant replay and sharing, configurable timeouts & live Cancel, Role 1/2/3 analyzers, interactive Alpha-Beta cutoff tree tracer, 100 ms race, live RQ1-RQ3 benchmarks, 20-question defense quiz, full Game Rules & Research Verification reference, and CSV/JSON session run tracker.

### Option B: Terminal CLI Interactive Menu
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
| **8** | `--web` | **Web GUI & Tracer** | Launches the local browser GUI (`web_lab.py`) with animated maze, cutoff tree explorer, timeline charts & run tracker. |

---

## Summary of Empirical Benchmark Findings

1. **Node Reduction (RQ1):** On `smallClassic` (2 ghosts) at depth 4, Ordered Alpha-Beta cuts expanded nodes by **97.6%** (`508,639` down to `11,991`) and runs **19.6x faster** (`1,588.7 ms` down to `81.1 ms`, the only setup fitting inside a `100 ms` real-time budget) while returning **100% identical root minimax decisions**.
2. **100 ms Per-Move Cap (RQ2):** Under iterative deepening with a 100 ms limit, Ordered Alpha-Beta completes **+1.25 to +1.35 full plies deeper** than Standard Minimax (`4.30` vs. `2.95` plies on `smallClassic`; `4.17` vs. `2.92` plies on `mediumClassic`, lifting `mediumClassic` score from `+239.4` to `+321.2`).
3. **Ghost Policies (RQ3):** Against random wandering ghosts, agents achieve **60%-80%** win rates (`+723.2` to `+815.4` average scores) vs. **0%-20%** (`-405.8` to `-57.3`) against coordinated chasing ghosts, with depth-2 Ordered Alpha-Beta cutting **78.4%-78.8%** of expanded nodes per move.

---

## Repository Contents

```text
.
├── pacman_sim.py                  # Core zero-dependency simulator & interactive all-roles lab
├── web_lab.py                     # Zero-dependency Web GUI visualizer, tree tracer & run tracker
├── generate_charts.py             # Monochrome 300 DPI matplotlib chart generator (optional)
├── run_windows.bat                # One-click Windows CLI launcher
├── run_linux.sh                   # Linux / macOS bash CLI launcher
├── run_web_windows.bat            # One-click Windows Web GUI launcher
├── run_web_linux.sh               # Linux / macOS bash Web GUI launcher
├── requirements-charts.txt        # Optional chart dependencies (matplotlib, pillow)
├── SETUP_WINDOWS_AND_LINUX.md     # Cross-platform installation & CLI walkthrough
├── REFERENCES.md                  # Full credits, code attribution, 10 academic papers & BibTeX
├── RESEARCH_VERIFICATION.md       # Game rules, PEAS spec, Eval(s), metrics & research alignment audit
├── results.json                   # Complete raw empirical benchmark output
├── results_summary.csv            # Experiment 1 node & runtime summary CSV
├── saved_runs/                    # Git-tracked gzipped (.json.gz) saved simulation presets & replays
└── charts/                        # Monochrome empirical figures (RQ1, RQ2, RQ3)
```

---

## Credits, Attribution & Academic References

Full citations, codebase mappings, and BibTeX entries are maintained in [REFERENCES.md](REFERENCES.md).

### Benchmark, Game & Code Credits
- **UC Berkeley CS188 Pac-Man AI Projects (John DeNero, Dan Klein, Pieter Abbeel, & CS188 Staff):** Inspired the multi-agent Pac-Man problem formulation (`1 MAX` vs. `k MIN` ghosts), scoring rules, and maze naming conventions (`miniClassic`, `smallClassic`, `mediumClassic`) via [CS188](https://inst.eecs.berkeley.edu/~cs188/) and DeNero & Klein (EAAI-10, 2010). `pacman_sim.py` is an independent clean-room Python 3 re-implementation; no CS188 source files were copied.
- **Original Pac-Man Game:** Created by **Toru Iwatani / Namco** (1980, now Bandai Namco Entertainment). Educational use only; not affiliated with Bandai Namco.
- **Simulator & Benchmark Implementation:** Authored and maintained by **M7md3b** and the **University AI Course Project Team** (Roles 1-3; personal identities intentionally omitted for privacy).
- **Open-Source Ecosystem:** Python Software Foundation (Python 3 Standard Library), Matplotlib Development Team (founded by John D. Hunter), NumPy Developers, and Pillow / PIL contributors (Alex Clark, Fredrik Lundh, et al.).

### Foundational Study Papers & Textbooks
1. **Von Neumann, J. (1928).** *Zur Theorie der Gesellschaftsspiele [On the Theory of Games of Strategy]*. *Mathematische Annalen*, 100(1), 295-320.
2. **Shannon, C. E. (1950).** *Programming a Computer for Playing Chess*. *Philosophical Magazine*, Series 7, 41(314), 256-275.
3. **Edwards, D. J., & Hart, T. P. (1963).** *The Alpha-Beta Heuristic*. MIT Artificial Intelligence Project Memo No. 30, MIT.
4. **Knuth, D. E., & Moore, R. W. (1975).** *An Analysis of Alpha-Beta Pruning*. *Artificial Intelligence*, 6(4), 293-326.
5. **Pearl, J. (1982).** *The Solution for the Branching Factor of the Alpha-Beta Pruning Algorithm and Its Optimality*. *Communications of the ACM*, 25(8), 559-564.
6. **Campbell, M., Hoane, A. J., & Hsu, F. H. (2002).** *Deep Blue*. *Artificial Intelligence*, 134(1-2), 57-83.
7. **Sturtevant, N. R. (2008).** *An Analysis of Multi-Player Evaluation Functions*. *Computational Intelligence*, 24(4), 269-296.
8. **DeNero, J., & Klein, D. (2010).** *Teaching Introductory Artificial Intelligence with Pac-Man*. *Proceedings of EAAI-10*, pp. 1885-1889.
9. **Rohlfshagen, P., Liu, J., Perez-Liebana, D., & Lucas, S. M. (2018).** *Pac-Manverse: A Review of the State of the Art in Pac-Man AI*. *IEEE Transactions on Games*, 10(2), 119-133.
10. **Russell, S., & Norvig, P. (2020).** *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
