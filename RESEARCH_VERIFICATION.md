# Game Rules, Metrics Specification, and Research Alignment Audit

This document verifies that every rule, search step, evaluation term, and pruning condition in `pacman_sim.py` and `web_lab.py` aligns with the cited academic literature and the UC Berkeley CS188 multi-agent Pac-Man benchmark conventions.

---

## 1. Pac-Man Game Rules & PEAS Specification

Following **Russell & Norvig (2020, Ch. 2 & Ch. 5)** and the **UC Berkeley CS188** multi-agent Pac-Man formulation (**DeNero & Klein, 2010**):

- **Environment:** Closed 2D discrete grid composed of impassable walls (`%`), open corridors (` `), food dots (`.`), power capsules (`o`), one maximizing Pac-Man agent (`P`, agent index `0`), and `k` minimizing ghosts (`G1..Gk`, agent indices `1..k`).
  - `miniClassic`: 7x7 grid, 1 ghost, 17 food dots, 1 power capsule
  - `smallClassic`: 11x7 grid, 2 ghosts, 30 food dots, 2 power capsules
  - `mediumClassic`: 15x9 grid, 2 ghosts, 61 food dots, 2 power capsules
- **Sensors (Fully Observable):** Exact coordinates of Pac-Man and every ghost, **per-ghost scared timers (`scared_timers`)**, full wall/food/capsule grids, remaining dot count, and current score.
- **Actuators (Legal Moves):**
  - Pac-Man (`agent 0`): `{North, South, East, West, Stop}` into non-wall neighboring cells (evaluated in canonical order `North, South, East, West, Stop`).
  - Ghosts (`agents 1..k`): `{North, South, East, West}` into non-wall neighboring cells (standard CS188 convention).
- **Turn Order (Multi-Agent Ply):** One full ply consists of Pac-Man moving first (`agent 0`), followed sequentially by `Ghost 1`, `Ghost 2`, ..., `Ghost k`. The remaining depth counter decreases by `1` only after the last ghost finishes its turn.
- **Power Capsules & Scared Ghost Timers (`SCARED_TIME = 12`):**
  - Eating a power capsule (`o`) removes the capsule and sets all ghosts' `scared_timers` to `12` turns (rendered blue with countdown `S12..S1` in the Web UI).
  - Each time a ghost moves, its scared timer decrements by `1` down to `0`.
  - Colliding with a **scared** ghost (`scared_timer > 0`) awards **`+200`**, resets that ghost to its initial spawn coordinate, and resets its `scared_timer` to `0`.
  - Colliding with an **active** ghost (`scared_timer == 0`) inflicts **`-500`** and terminates the game immediately (`CAUGHT`).
- **Performance Measure (PEAS Scoring):**
  - Each Pac-Man step (including `Stop`): **`-1`** time cost (discourages stalling)
  - Eat a food dot (`.`): **`+10`** (net `+9` on a pellet-eating step)
  - Eat a scared ghost (`timer > 0`): **`+200`** + ghost respawns at start tile with timer `0`
  - Clear all food dots (`WIN`): **`+500`** bonus and game ends immediately
  - Collide with an active ghost (`CAUGHT`): **`-500`** penalty and game ends immediately (active ghost collision takes precedence over eating food)
- **Simulation Outcomes:**
  - **`WIN`**: `not caught` and `len(food) == 0`
  - **`CAUGHT`**: Pac-Man collides with an active ghost (`scared_timer == 0`)
  - **`CAP`**: Step limit (`max_steps`) reached while Pac-Man is still alive with pellets remaining (not an error; prevents infinite defensive loops)
- **Opponent Ghost Policies (RQ3):**
  - **`chasing`**: With probability `0.70`, chooses a legal move minimizing Manhattan distance to Pac-Man when active (`scared_timer == 0`) or maximizing Manhattan distance to flee when scared (`scared_timer > 0`); with probability `0.30`, moves uniformly at random (scatter behavior).
  - **`random`**: Chooses uniformly among all legal non-wall moves.
- **Shared Static Leaf Heuristic `Eval(s)` (Shannon, 1950):**
  - Terminal Win: `Score + 1000`
  - Terminal Loss: `Score - 1000`
  - Non-terminal depth cutoff:
    `Eval(s) = Score + 10 / (d_food + 1) - 4 * |Food| - 20 * |Capsules| + GhostTerm`
    where `d_food` is Manhattan distance to the nearest pellet, `|Food|` is remaining dots, `|Capsules|` is remaining power capsules, and for each ghost at Manhattan distance `d` with scared timer `t`:
    - Active (`t == 0`), `d <= 1`: `-250.0` (imminent capture danger)
    - Active (`t == 0`), `d == 2`: `-30.0` (adjacent threat buffer)
    - Active (`t == 0`), `d >= 3`: `-2.0 / (d + 1)` (mild distance pressure)
    - Scared (`t > 0`), `d <= t`: `+25.0 / (d + 1)` (rewards chasing reachable edible ghosts)

---

## 2. Algorithm & Research Verification Table

| Component | Research Source | Exact Rule in Literature | Implementation in `pacman_sim.py` | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Standard Minimax** | Von Neumann (1928); Russell & Norvig (2020, Fig. 5.3) | Depth-first recursion: MAX takes `max`, MIN takes `min`, time `O(b^m)`, space `O(b*m)`. | `MinimaxAgent._value()`: `v = -inf` (MAX) / `+inf` (MIN), DFS stack only. | Verified |
| **Depth Cutoff & Eval(s)** | Shannon (1950) | Stop recursion at depth `0` or terminal state and evaluate leaves via static `Eval(s)`. | `if state.is_terminal() or depth_left == 0: return evaluate_state(state)`. | Verified |
| **Alpha-Beta Bounds & Cutoffs** | Edwards & Hart (1963); Russell & Norvig (2020, Fig. 5.7) | `alpha = -inf` (MAX lower bound), `beta = +inf` (MIN upper bound); prune MIN if `v <= alpha`, prune MAX if `v >= beta`. | `AlphaBetaAgent._value()`: exact `v >= beta` at MAX, `v <= alpha` at MIN. | Verified |
| **Root Action Selection Safety** | Knuth & Moore (1975); Russell & Norvig (2020, Ch. 5) | Intermediate pruned node values may be incomplete; track `best_action` directly at root when `val > best_val` and update `alpha = max(alpha, best_val)`. | `AlphaBetaAgent.get_action()` maintains `best_action`/`best_val` directly at root loop. | Verified |
| **Exact Root Equivalence** | Knuth & Moore (1975) | Alpha-Beta returns the exact same minimax root value as unpruned Minimax. | Verified `0/36` root value mismatches across depths 1-3 including scared ghost states and `Stop` (`verify_root_equivalence()`). | Verified |
| **Move Ordering** | Knuth & Moore (1975); Pearl (1982) | Worst ordering stays `O(b^m)`; optimal ordering reaches `O(b^(m/2))`. | `_ordered_actions()` sorts child moves by 1-step `Eval(s)` (descending MAX, ascending MIN). | Verified |
| **Multi-Agent Pac-Man Ply** | DeNero & Klein (2010); Sturtevant (2008) | 1 MAX turn followed sequentially by `k` MIN ghost turns; depth decrements when turn wraps to MAX; paranoid coalition shares `[alpha, beta]`. | `next_agent = (agent_index + 1) % num_agents; next_depth = depth_left - 1 if next_agent == 0 else depth_left`. | Verified |
| **Iterative Deepening Cap** | Campbell et al. (2002); Russell & Norvig (2020) | Search `d = 1, 2, ...` under wall-clock limit; discard incomplete depth on timeout and return last completed depth move. | `TimedSearchAgent.get_action()` raises `SearchTimeout` on deadline and returns last fully completed depth. | Verified |

---

## 3. Transparently Documented Modeling Notes

This simulator implements the complete multi-agent PEAS environment (including `Stop`, power capsules `o`, and per-ghost `scared_timers`) while isolating search-tree pruning (`System A` vs. `System B`) as the sole experimental variable:
1. **Compact Scared Timer Duration (`SCARED_TIME = 12`):** Scaled to our 7x7, 11x7, and 15x9 grids so scared ghost timers both enable tactical `+200` ghost captures and tick back to `0` naturally within normal episodes.
2. **Manhattan Distance Heuristic:** `Eval(s)` uses fast `O(1)` Manhattan distance rather than BFS wall-aware shortest-path distance (noted as a study limitation in RQ2/RQ3 analysis).
3. **Equal-Value Tie-Breaking:** While `AlphaBetaAgent(move_ordering=True)` always preserves the exact optimal minimax root **value**, sorting children can pick an alternate equally optimal action on exact ties.
