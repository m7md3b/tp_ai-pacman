# Setup Guide: Windows & Linux

The core Pac-Man Adversarial Search Lab (`pacman_sim.py`) uses **Python 3 standard library only** (no `pip install` needed).

---

## Windows (10 / 11)

1. **Install Python 3** (skip if already installed):
   - Download Python 3.10+ from https://www.python.org/downloads/
   - On the first installer screen, check **"Add python.exe to PATH"** before clicking Install.
2. **Verify Python** (open PowerShell or Command Prompt):
   ```powershell
   py --version
   ```
3. **Run the Interactive Web GUI Visualizer (Recommended) or Terminal Lab:**
   - **Web GUI (Easiest):** Double-click `run_web_windows.bat` (opens `http://127.0.0.1:8765` in your browser).
   - **Terminal Menu:** Double-click `run_windows.bat` (or run `py -3 pacman_sim.py` / `py -3 pacman_sim.py --web`).
4. **Optional (only if you want to regenerate PNG charts):**
   ```powershell
   py -3 -m pip install -r requirements-charts.txt
   py -3 generate_charts.py
   ```

---

## Linux / macOS

1. **Verify Python 3:**
   ```bash
   python3 --version
   ```
2. **Run the Interactive Web GUI Visualizer or Terminal Lab:**
   ```bash
   chmod +x run_linux.sh run_web_linux.sh
   ./run_web_linux.sh     # Launches Web GUI Visualizer & Tracer at http://127.0.0.1:8765
   # OR terminal menu:
   ./run_linux.sh
   ```
3. **Optional (only if you want to regenerate PNG charts):**
   ```bash
   python3 -m pip install -r requirements-charts.txt
   python3 generate_charts.py
   ```

---

## Useful Direct CLI Commands (Windows & Linux)

Replace `python3` with `py -3` on Windows:

```bash
# Launch interactive Web GUI Visualizer, Tree Tracer & Session Tracker (http://127.0.0.1:8765)
python3 web_lab.py
# Or via pacman_sim.py flag:
python3 pacman_sim.py --web

# Interactive terminal menu covering all 3 roles + oral Q&A quiz
python3 pacman_sim.py

# Role 1: Live side-by-side comparison (Minimax vs. Alpha-Beta) + PEAS score log
python3 pacman_sim.py --compare --maze smallClassic --depth 3

# Role 2: Standard Minimax & Eval(s) term-by-term move inspector
python3 pacman_sim.py --explain --maze miniClassic --depth 2

# Role 3A: Live multi-agent Alpha-Beta cutoff tree trace (1 MAX vs. 2 MIN ghosts)
python3 pacman_sim.py --trace --maze smallClassic --depth 2

# Role 3B: Live 100 ms iterative-deepening depth race
python3 pacman_sim.py --timed-race --maze smallClassic

# Play an animated ASCII game
python3 pacman_sim.py --play --agent alphabeta_ordered --depth 3 --maze smallClassic --ghosts random

# Oral defense practice drill (20 full-project Q&As)
python3 pacman_sim.py --quiz

# Re-run the full RQ1 / RQ2 / RQ3 benchmark suite (updates results.json & results_summary.csv)
python3 pacman_sim.py --benchmark
```
