#!/usr/bin/env python3
"""
Pac-Man Adversarial Search Lab & Benchmark Suite
University AI Course Project: Standard Minimax vs. Alpha-Beta Pruning

Author / Maintainer:
  Clean-room Python 3 implementation by M7md3b & University AI Course Project Team
  (Roles 1-3; personal identities omitted for privacy).

Credits & Academic Attribution (see REFERENCES.md for full citations & BibTeX):
  - Multi-agent Pac-Man benchmark formulation & scoring conventions inspired by
    the UC Berkeley CS188 Pac-Man AI Projects (John DeNero, Dan Klein, Pieter
    Abbeel, & CS188 Staff; DeNero & Klein, EAAI-10, 2010). No CS188 source code
    was copied; this is an independent zero-dependency re-implementation.
  - Original Pac-Man game concept by Toru Iwatani / Namco (1980; educational use).
  - Foundational algorithms & theory credited to:
    * Von Neumann (1928) - Minimax theorem for zero-sum games
    * Shannon (1950) - Depth-limited cutoffs & static heuristic Eval(s)
    * Edwards & Hart (1963) - Alpha-Beta path bounds (MIT AI Memo 30)
    * Knuth & Moore (1975) - Alpha-Beta root equivalence & O(b^(m/2)) bound
    * Pearl (1982) - Branching factor & asymptotic optimality of Alpha-Beta
    * Campbell, Hoane, & Hsu (2002) - Deep Blue / real-time search & ordering
    * Sturtevant (2008) - Multi-player paranoid coalition assumption
    * Rohlfshagen, Liu, Perez-Liebana, & Lucas (2018) - Pac-Manverse survey
    * Russell & Norvig (2020) - Artificial Intelligence: A Modern Approach (4th ed.)

Cross-platform (Windows & Linux) zero-dependency Python 3 simulator built so
every team member can run, inspect, and master every role in the project:
  - Role 1 (Project Lead): Problem formulation, PEAS, & side-by-side comparison
  - Role 2 (System A):     Standard Minimax & heuristic Eval(s) inspector
  - Role 3 (System B):     Alpha-Beta Pruning, cutoff tracer, & multi-agent tree
  - All Roles:             Interactive 20-question oral defense drill

Quick Usage:
  python pacman_sim.py                    # Launch interactive all-roles menu
  python pacman_sim.py --compare          # Role 1: Side-by-side live comparison
  python pacman_sim.py --explain          # Role 2: Minimax + Eval(s) breakdown
  python pacman_sim.py --trace            # Role 3: Live alpha-beta cutoff trace
  python pacman_sim.py --timed-race       # Role 3: Live 100 ms depth race
  python pacman_sim.py --quiz             # All:    20-question defense drill
  python pacman_sim.py --benchmark        # Full RQ1 / RQ2 / RQ3 benchmark suite
  python pacman_sim.py --web              # Launch interactive Web GUI & Tracer
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent


def setup_console() -> None:
    """Ensure clean UTF-8 / ASCII rendering on both Windows CMD/PowerShell and Linux."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if os.name == "nt":
        os.system("")  # Enable VT100 escape sequences on Windows 10/11


def clear_screen() -> None:
    if sys.stdout.isatty():
        os.system("cls" if os.name == "nt" else "clear")


# ----------------------------------------------------------------------------
# 1. MAZE LAYOUTS (% = wall, . = food dot, o = power capsule, P = Pac-Man, G = Ghost)
# ----------------------------------------------------------------------------
SCARED_TIME = 12  # Turns ghosts stay scared after Pac-Man eats a power capsule

MAZES: Dict[str, List[str]] = {
    "miniClassic": [
        "%%%%%%%",
        "%P...G%",
        "%.%.%.%",
        "%.....%",
        "%.%.%.%",
        "%o... %",
        "%%%%%%%",
    ],
    "smallClassic": [
        "%%%%%%%%%%%",
        "%P.......o%",
        "%.%%.%.%%.%",
        "%...G.G...%",
        "%.%%.%.%%.%",
        "%o........%",
        "%%%%%%%%%%%",
    ],
    "mediumClassic": [
        "%%%%%%%%%%%%%%%",
        "%P...........o%",
        "%.%%.%%%%%.%%.%",
        "%....G...G....%",
        "%.%%.%.%.%.%%.%",
        "%.............%",
        "%.%%.%%%%%.%%.%",
        "%o............%",
        "%%%%%%%%%%%%%%%",
    ],
}

ACTIONS = {
    "North": (0, -1),
    "South": (0, 1),
    "East": (1, 0),
    "West": (-1, 0),
    "Stop": (0, 0),
}
PACMAN_ACTION_ORDER = ["North", "South", "East", "West", "Stop"]
GHOST_ACTION_ORDER = ["North", "South", "East", "West"]
ACTION_ORDER = PACMAN_ACTION_ORDER


# ----------------------------------------------------------------------------
# 2. GAME STATE MODEL (PEAS Environment & Deterministic Transition Model)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class GameState:
    walls: frozenset
    width: int
    height: int
    pacman: Tuple[int, int]
    ghosts: Tuple[Tuple[int, int], ...]
    ghost_spawns: Tuple[Tuple[int, int], ...]
    scared_timers: Tuple[int, ...]
    food: frozenset
    capsules: frozenset
    score: int
    steps: int = 0
    caught: bool = False

    def is_win(self) -> bool:
        return (not self.caught) and len(self.food) == 0

    def is_lose(self) -> bool:
        return self.caught

    def is_terminal(self) -> bool:
        return self.is_win() or self.is_lose()

    def num_agents(self) -> int:
        return 1 + len(self.ghosts)

    def legal_actions(self, agent_index: int) -> List[str]:
        if self.is_terminal():
            return []
        if agent_index == 0:
            x, y = self.pacman
            order = PACMAN_ACTION_ORDER
        else:
            x, y = self.ghosts[agent_index - 1]
            order = GHOST_ACTION_ORDER
        moves = []
        for name in order:
            dx, dy = ACTIONS[name]
            nx, ny = x + dx, y + dy
            if (nx, ny) not in self.walls and 0 <= nx < self.width and 0 <= ny < self.height:
                moves.append(name)
        return moves

    def generate_successor(self, agent_index: int, action: str) -> "GameState":
        dx, dy = ACTIONS[action]
        if agent_index == 0:
            nx, ny = self.pacman[0] + dx, self.pacman[1] + dy
            new_pac = (nx, ny)
            new_score = self.score - 1  # -1 per time step (including Stop)
            new_food = self.food
            new_capsules = self.capsules
            ghosts_list = list(self.ghosts)
            timers_list = list(self.scared_timers)
            caught = False

            # Check ghost collision first: active ghost catches Pac-Man (-500),
            # scared ghost is eaten (+200) and returns to its spawn tile.
            for idx, gpos in enumerate(ghosts_list):
                if gpos == new_pac:
                    if timers_list[idx] == 0:
                        caught = True
                        new_score -= 500
                        break
                    else:
                        new_score += 200
                        ghosts_list[idx] = self.ghost_spawns[idx]
                        timers_list[idx] = 0

            if not caught:
                if new_pac in new_food:
                    new_food = new_food - {new_pac}
                    new_score += 10
                    if len(new_food) == 0:
                        new_score += 500
                if new_pac in new_capsules:
                    new_capsules = new_capsules - {new_pac}
                    timers_list = [SCARED_TIME for _ in ghosts_list]

            return GameState(
                walls=self.walls,
                width=self.width,
                height=self.height,
                pacman=new_pac,
                ghosts=tuple(ghosts_list),
                ghost_spawns=self.ghost_spawns,
                scared_timers=tuple(timers_list),
                food=new_food,
                capsules=new_capsules,
                score=new_score,
                steps=self.steps + 1,
                caught=caught,
            )
        else:
            g_idx = agent_index - 1
            gx, gy = self.ghosts[g_idx]
            new_g = (gx + dx, gy + dy)
            ghosts_list = list(self.ghosts)
            timers_list = list(self.scared_timers)
            was_scared = timers_list[g_idx] > 0
            ghosts_list[g_idx] = new_g
            timers_list[g_idx] = max(0, timers_list[g_idx] - 1)

            caught = False
            new_score = self.score
            if new_g == self.pacman:
                if was_scared:
                    new_score += 200
                    ghosts_list[g_idx] = self.ghost_spawns[g_idx]
                    timers_list[g_idx] = 0
                else:
                    caught = True
                    new_score -= 500

            return GameState(
                walls=self.walls,
                width=self.width,
                height=self.height,
                pacman=self.pacman,
                ghosts=tuple(ghosts_list),
                ghost_spawns=self.ghost_spawns,
                scared_timers=tuple(timers_list),
                food=self.food,
                capsules=self.capsules,
                score=new_score,
                steps=self.steps,
                caught=caught,
            )

    def render(self) -> str:
        grid = [[" " for _ in range(self.width)] for _ in range(self.height)]
        for x, y in self.walls:
            grid[y][x] = "#"
        for x, y in self.food:
            grid[y][x] = "."
        for x, y in self.capsules:
            grid[y][x] = "o"
        for idx, (x, y) in enumerate(self.ghosts):
            grid[y][x] = "g" if self.scared_timers[idx] > 0 else "G"
        px, py = self.pacman
        grid[py][px] = "X" if self.caught else "P"
        return "\n".join("".join(row) for row in grid)


def load_maze(name: str) -> GameState:
    layout = MAZES[name]
    height = len(layout)
    width = len(layout[0])
    walls = set()
    food = set()
    capsules = set()
    pacman = (1, 1)
    ghosts = []
    for y, row in enumerate(layout):
        for x, ch in enumerate(row):
            if ch == "%":
                walls.add((x, y))
            elif ch == ".":
                food.add((x, y))
            elif ch == "o":
                capsules.add((x, y))
            elif ch == "P":
                pacman = (x, y)
            elif ch == "G":
                ghosts.append((x, y))
    ghost_tuple = tuple(ghosts)
    return GameState(
        walls=frozenset(walls),
        width=width,
        height=height,
        pacman=pacman,
        ghosts=ghost_tuple,
        ghost_spawns=ghost_tuple,
        scared_timers=tuple(0 for _ in ghost_tuple),
        food=frozenset(food),
        capsules=frozenset(capsules),
        score=0,
        steps=0,
        caught=False,
    )


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ----------------------------------------------------------------------------
# 3. SHARED HEURISTIC EVALUATION FUNCTION (Identical for System A & System B)
# ----------------------------------------------------------------------------
def evaluate_state_breakdown(state: GameState) -> Dict[str, float]:
    """Return every additive term of Eval(s) so students can inspect how moves are scored."""
    if state.is_win():
        return {"score": float(state.score), "terminal": 1000.0, "food_bonus": 0.0, "food_left_pen": 0.0, "capsule_pen": 0.0, "ghost_pen": 0.0, "total": float(state.score) + 1000.0}
    if state.is_lose():
        return {"score": float(state.score), "terminal": -1000.0, "food_bonus": 0.0, "food_left_pen": 0.0, "capsule_pen": 0.0, "ghost_pen": 0.0, "total": float(state.score) - 1000.0}

    px, py = state.pacman
    food_bonus = 0.0
    food_left_pen = 0.0
    if state.food:
        min_food = min(abs(px - fx) + abs(py - fy) for fx, fy in state.food)
        food_bonus = 10.0 / (min_food + 1.0)
        food_left_pen = -4.0 * len(state.food)

    capsule_pen = -20.0 * len(state.capsules)

    ghost_pen = 0.0
    for idx, (gx, gy) in enumerate(state.ghosts):
        d = abs(px - gx) + abs(py - gy)
        timer = state.scared_timers[idx]
        if timer > 0:
            if d <= timer:
                ghost_pen += 25.0 / (d + 1.0)
        else:
            if d <= 1:
                ghost_pen -= 250.0
            elif d == 2:
                ghost_pen -= 30.0
            else:
                ghost_pen -= 2.0 / (d + 1.0)

    total = float(state.score) + food_bonus + food_left_pen + capsule_pen + ghost_pen
    return {
        "score": float(state.score),
        "terminal": 0.0,
        "food_bonus": round(food_bonus, 2),
        "food_left_pen": round(food_left_pen, 2),
        "capsule_pen": round(capsule_pen, 2),
        "ghost_pen": round(ghost_pen, 2),
        "total": round(total, 2),
    }


def evaluate_state(state: GameState) -> float:
    """Fast static heuristic Eval(s) shared by both Standard Minimax and Alpha-Beta."""
    if state.is_win():
        return float(state.score) + 1000.0
    if state.is_lose():
        return float(state.score) - 1000.0

    val = float(state.score)
    px, py = state.pacman

    if state.food:
        min_food = min(abs(px - fx) + abs(py - fy) for fx, fy in state.food)
        val += 10.0 / (min_food + 1.0)
        val -= 4.0 * len(state.food)

    if state.capsules:
        val -= 20.0 * len(state.capsules)

    timers = state.scared_timers
    for idx, (gx, gy) in enumerate(state.ghosts):
        d = abs(px - gx) + abs(py - gy)
        timer = timers[idx]
        if timer > 0:
            if d <= timer:
                val += 25.0 / (d + 1.0)
        else:
            if d <= 1:
                val -= 250.0
            elif d == 2:
                val -= 30.0
            else:
                val -= 2.0 / (d + 1.0)

    return val


# ----------------------------------------------------------------------------
# 4. SYSTEM A: STANDARD MULTI-AGENT MINIMAX AGENT
# ----------------------------------------------------------------------------
class SearchTimeout(Exception):
    pass


class MinimaxAgent:
    """System A: Unpruned multi-agent depth-limited Minimax (1 MAX vs. k MIN ghosts)."""

    def __init__(self, depth: int = 2):
        self.depth = depth
        self.nodes_expanded = 0
        self.last_action_values: Dict[str, float] = {}

    def get_action(self, state: GameState, deadline: Optional[float] = None) -> Tuple[str, float, int]:
        self.nodes_expanded = 0
        self.last_action_values = {}
        best_action = state.legal_actions(0)[0]
        best_val = -math.inf

        for action in state.legal_actions(0):
            if deadline and time.perf_counter() >= deadline:
                raise SearchTimeout()
            succ = state.generate_successor(0, action)
            val = self._value(succ, agent_index=1 % state.num_agents(), depth_left=self.depth, deadline=deadline)
            self.last_action_values[action] = val
            if val > best_val:
                best_val = val
                best_action = action

        return best_action, best_val, self.nodes_expanded

    def _value(self, state: GameState, agent_index: int, depth_left: int, deadline: Optional[float]) -> float:
        self.nodes_expanded += 1
        if deadline and (self.nodes_expanded & 255) == 0 and time.perf_counter() >= deadline:
            raise SearchTimeout()

        if state.is_terminal() or depth_left == 0:
            return evaluate_state(state)

        next_agent = (agent_index + 1) % state.num_agents()
        next_depth = depth_left - 1 if next_agent == 0 else depth_left

        if agent_index == 0:
            v = -math.inf
            for action in state.legal_actions(0):
                succ = state.generate_successor(0, action)
                v = max(v, self._value(succ, next_agent, next_depth, deadline))
            return v
        else:
            v = math.inf
            for action in state.legal_actions(agent_index):
                succ = state.generate_successor(agent_index, action)
                v = min(v, self._value(succ, next_agent, next_depth, deadline))
            return v


# ----------------------------------------------------------------------------
# 5. SYSTEM B: MULTI-AGENT ALPHA-BETA PRUNING AGENT
# ----------------------------------------------------------------------------
class AlphaBetaAgent:
    """System B: Multi-agent depth-limited Minimax with Alpha-Beta Pruning."""

    def __init__(self, depth: int = 2, move_ordering: bool = False):
        self.depth = depth
        self.move_ordering = move_ordering
        self.nodes_expanded = 0
        self.cutoffs = 0

    def _ordered_actions(self, state: GameState, agent_index: int) -> List[Tuple[str, GameState]]:
        pairs = [(a, state.generate_successor(agent_index, a)) for a in state.legal_actions(agent_index)]
        if self.move_ordering and len(pairs) > 1:
            reverse = (agent_index == 0)
            pairs.sort(key=lambda pair: evaluate_state(pair[1]), reverse=reverse)
        return pairs

    def get_action(
        self,
        state: GameState,
        deadline: Optional[float] = None,
        trace_log: Optional[List[str]] = None,
        trace_max_lines: int = 65,
    ) -> Tuple[str, float, int]:
        self.nodes_expanded = 0
        self.cutoffs = 0
        alpha = -math.inf
        beta = math.inf
        best_action = state.legal_actions(0)[0]
        best_val = -math.inf

        if trace_log is not None:
            trace_log.append(f"ROOT MAX (Pac-Man at {state.pacman}) | start alpha=-inf, beta=+inf, depth={self.depth}")

        for action, succ in self._ordered_actions(state, 0):
            if deadline and time.perf_counter() >= deadline:
                raise SearchTimeout()
            if trace_log is not None and len(trace_log) < trace_max_lines:
                trace_log.append(f"  -> Pac-Man tries {action} (pass alpha={alpha:.1f}, beta={beta:.1f})")
            val = self._value(
                succ,
                agent_index=1 % state.num_agents(),
                depth_left=self.depth,
                alpha=alpha,
                beta=beta,
                deadline=deadline,
                trace_log=trace_log,
                trace_max_lines=trace_max_lines,
                indent=2,
            )
            if val > best_val:
                best_val = val
                best_action = action
            alpha = max(alpha, best_val)
            if trace_log is not None and len(trace_log) < trace_max_lines:
                trace_log.append(f"  <- Branch {action} returned {val:.1f} | ROOT alpha updated to {alpha:.1f}")

        return best_action, best_val, self.nodes_expanded

    def _value(
        self,
        state: GameState,
        agent_index: int,
        depth_left: int,
        alpha: float,
        beta: float,
        deadline: Optional[float],
        trace_log: Optional[List[str]] = None,
        trace_max_lines: int = 65,
        indent: int = 2,
    ) -> float:
        self.nodes_expanded += 1
        if deadline and (self.nodes_expanded & 255) == 0 and time.perf_counter() >= deadline:
            raise SearchTimeout()

        if state.is_terminal() or depth_left == 0:
            return evaluate_state(state)

        next_agent = (agent_index + 1) % state.num_agents()
        next_depth = depth_left - 1 if next_agent == 0 else depth_left
        pad = "  " * indent

        if agent_index == 0:
            v = -math.inf
            children = self._ordered_actions(state, 0)
            for idx, (act, succ) in enumerate(children):
                v = max(v, self._value(succ, next_agent, next_depth, alpha, beta, deadline, trace_log, trace_max_lines, indent + 1))
                if v >= beta:
                    self.cutoffs += 1
                    if trace_log is not None and len(trace_log) < trace_max_lines:
                        skipped = len(children) - idx - 1
                        trace_log.append(f"{pad}[BETA CUTOFF at MAX] after {act}: v={v:.1f} >= beta={beta:.1f} (pruned {skipped} sibling(s))")
                    return v
                alpha = max(alpha, v)
            return v
        else:
            v = math.inf
            children = self._ordered_actions(state, agent_index)
            for idx, (act, succ) in enumerate(children):
                v = min(v, self._value(succ, next_agent, next_depth, alpha, beta, deadline, trace_log, trace_max_lines, indent + 1))
                if v <= alpha:
                    self.cutoffs += 1
                    if trace_log is not None and len(trace_log) < trace_max_lines:
                        skipped = len(children) - idx - 1
                        trace_log.append(f"{pad}[ALPHA CUTOFF at Ghost {agent_index} MIN] after {act}: v={v:.1f} <= alpha={alpha:.1f} (pruned {skipped} sibling(s))")
                    return v
                beta = min(beta, v)
            return v


# ----------------------------------------------------------------------------
# 6. ITERATIVE DEEPENING TIME-LIMITED WRAPPER (100 ms per-move budget - RQ2)
# ----------------------------------------------------------------------------
class TimedSearchAgent:
    """Runs iterative deepening (d = 1, 2, ...) until time_limit_ms is reached."""

    def __init__(self, agent_kind: str, time_limit_ms: float = 100.0, max_depth: int = 8):
        self.agent_kind = agent_kind
        self.time_limit_ms = time_limit_ms
        self.max_depth = max_depth

    def get_action(self, state: GameState) -> Tuple[str, float, int, int, float]:
        t0 = time.perf_counter()
        deadline = t0 + (self.time_limit_ms / 1000.0)
        best_action = state.legal_actions(0)[0]
        best_val = -math.inf
        total_nodes = 0
        completed_depth = 0

        for d in range(1, self.max_depth + 1):
            if self.agent_kind == "minimax":
                worker = MinimaxAgent(depth=d)
            elif self.agent_kind == "alphabeta":
                worker = AlphaBetaAgent(depth=d, move_ordering=False)
            else:
                worker = AlphaBetaAgent(depth=d, move_ordering=True)
            try:
                act, val, nodes = worker.get_action(state, deadline=deadline)
                best_action = act
                best_val = val
                total_nodes += nodes
                completed_depth = d
            except SearchTimeout:
                total_nodes += worker.nodes_expanded
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return best_action, best_val, total_nodes, completed_depth, elapsed_ms


# ----------------------------------------------------------------------------
# 7. GHOST POLICIES (Chasing Predator vs. Random Wandering - RQ3)
# ----------------------------------------------------------------------------
def ghost_action(state: GameState, ghost_agent_index: int, policy: str, rng: random.Random) -> str:
    legal = state.legal_actions(ghost_agent_index)
    if policy == "random":
        return rng.choice(legal)
    g_idx = ghost_agent_index - 1
    is_scared = state.scared_timers[g_idx] > 0
    best_dist = -math.inf if is_scared else math.inf
    best_moves = []
    for act in legal:
        dx, dy = ACTIONS[act]
        gx, gy = state.ghosts[g_idx]
        d = manhattan((gx + dx, gy + dy), state.pacman)
        if (is_scared and d > best_dist) or ((not is_scared) and d < best_dist):
            best_dist = d
            best_moves = [act]
        elif d == best_dist:
            best_moves.append(act)
    if rng.random() < 0.70:
        return rng.choice(best_moves)
    return rng.choice(legal)


# ----------------------------------------------------------------------------
# 8. ALL-ROLES INTERACTIVE PRACTICE MODES (So Every Member Learns Every Role)
# ----------------------------------------------------------------------------
def run_role1_side_by_side(maze_name: str = "smallClassic", depth: int = 3, ghost_policy: str = "chasing", steps_limit: int = 12, interactive_step: bool = False) -> None:
    """Role 1 Lab: Live head-to-head comparison & PEAS event log on identical game states."""
    rng = random.Random(42)
    state = load_maze(maze_name)
    print("\n" + "=" * 74)
    print(f" ROLE 1 LAB: SIDE-BY-SIDE COMPARISON & PEAS ({maze_name}, depth={depth}, ghosts={ghost_policy})")
    print("=" * 74)
    print(" PEAS Rules: +10 eat food | +200 eat scared ghost | +500 clear | -1 step | -500 caught")
    print("-" * 74)

    mm = MinimaxAgent(depth=depth)
    ab_def = AlphaBetaAgent(depth=depth, move_ordering=False)
    ab_ord = AlphaBetaAgent(depth=depth, move_ordering=True)

    tot_mm, tot_ab, tot_ao = 0, 0, 0
    all_matched = True

    for step in range(1, steps_limit + 1):
        if state.is_terminal():
            break

        t0 = time.perf_counter()
        a_mm, v_mm, n_mm = mm.get_action(state)
        ms_mm = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        a_ab, v_ab, n_ab = ab_def.get_action(state)
        ms_ab = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        a_ao, v_ao, n_ao = ab_ord.get_action(state)
        ms_ao = (time.perf_counter() - t0) * 1000.0

        match = (abs(v_mm - v_ab) < 1e-9) and (abs(v_mm - v_ao) < 1e-9)
        all_matched = all_matched and match
        tot_mm += n_mm
        tot_ab += n_ab
        tot_ao += n_ao
        red_ord = 100.0 * (1.0 - n_ao / max(n_mm, 1))

        prev_score = state.score
        state = state.generate_successor(0, a_ao)
        delta = state.score - prev_score

        print(f"\n[Step {step:02d}] Chosen Move: {a_ao:<5s} | Root Val={v_mm:7.2f} | Exact Match={match} | Score={state.score} ({delta:+d})")
        print(f"   Standard Minimax   : {n_mm:6d} nodes | {ms_mm:6.2f} ms")
        print(f"   Alpha-Beta Default : {n_ab:6d} nodes | {ms_ab:6.2f} ms | cutoffs={ab_def.cutoffs}")
        print(f"   Alpha-Beta Ordered : {n_ao:6d} nodes | {ms_ao:6.2f} ms | cutoffs={ab_ord.cutoffs} | -{red_ord:5.1f}% nodes")
        print(state.render())

        if state.is_terminal():
            break
        for g in range(1, state.num_agents()):
            state = state.generate_successor(g, ghost_action(state, g, ghost_policy, rng))
            if state.is_terminal():
                break

        if interactive_step and sys.stdin.isatty():
            resp = input("Press [Enter] for next step, or 'q' to finish early: ").strip().lower()
            if resp == "q":
                break

    overall_red = 100.0 * (1.0 - tot_ao / max(tot_mm, 1))
    print("\n" + "-" * 74)
    print(f" SUMMARY: All Root Values Matched = {all_matched}")
    print(f" Total Nodes -> Minimax: {tot_mm:,} | AB-Default: {tot_ab:,} | AB-Ordered: {tot_ao:,} (-{overall_red:.1f}%)")
    print("-" * 74)


def run_role2_minimax_inspector(maze_name: str = "miniClassic", depth: int = 2, ghost_policy: str = "chasing", steps_limit: int = 10, interactive_step: bool = False) -> None:
    """Role 2 Lab: Inspect Standard Minimax candidate action values and Eval(s) terms."""
    rng = random.Random(42)
    state = load_maze(maze_name)
    agent = MinimaxAgent(depth=depth)

    print("\n" + "=" * 74)
    print(f" ROLE 2 LAB: STANDARD MINIMAX & Eval(s) INSPECTOR ({maze_name}, depth={depth})")
    print("=" * 74)
    print(" Eval(s) = Score + 10/(d_food+1) - 4*|Food| - 20*|Capsules| + GhostTerm(active/scared)")
    print("-" * 74)

    for step in range(1, steps_limit + 1):
        if state.is_terminal():
            break
        t0 = time.perf_counter()
        best_act, best_val, nodes = agent.get_action(state)
        ms = (time.perf_counter() - t0) * 1000.0

        print(f"\n[Step {step:02d}] Pac-Man at {state.pacman} | Ghosts={state.ghosts} | Remaining food={len(state.food)}")
        print(f"  Minimax explored {nodes} nodes in {ms:.2f} ms -> Best move: {best_act} (Backed-up V={best_val:.2f})")
        print("  Candidate 1-step Eval(s) vs. Depth-Backed Minimax Value:")
        for act in state.legal_actions(0):
            succ = state.generate_successor(0, act)
            bd = evaluate_state_breakdown(succ)
            mm_v = agent.last_action_values.get(act, 0.0)
            marker = " <-- CHOSEN" if act == best_act else ""
            print(
                f"    {act:<5s} | 1-step Eval={bd['total']:7.2f} "
                f"(score={bd['score']:.0f}, food={bd['food_bonus']:+.2f}, left={bd['food_left_pen']:.0f}, cap={bd['capsule_pen']:.0f}, ghost={bd['ghost_pen']:+.1f}) "
                f"| Minimax(d={depth})={mm_v:7.2f}{marker}"
            )
        state = state.generate_successor(0, best_act)
        print(state.render())
        if state.is_terminal():
            break
        for g in range(1, state.num_agents()):
            state = state.generate_successor(g, ghost_action(state, g, ghost_policy, rng))
            if state.is_terminal():
                break
        if interactive_step and sys.stdin.isatty():
            resp = input("Press [Enter] for next step, or 'q' to finish: ").strip().lower()
            if resp == "q":
                break


def run_role3_alphabeta_trace(maze_name: str = "smallClassic", depth: int = 2) -> None:
    """Role 3A Lab: Print live alpha/beta cutoff trace across Pac-Man -> Ghost 1 -> Ghost 2."""
    state = load_maze(maze_name)
    mm = MinimaxAgent(depth=depth)
    ab_ord = AlphaBetaAgent(depth=depth, move_ordering=True)

    _, v_mm, n_mm = mm.get_action(state)
    trace: List[str] = []
    act, v_ab, n_ab = ab_ord.get_action(state, trace_log=trace, trace_max_lines=45)
    red = 100.0 * (1.0 - n_ab / max(n_mm, 1))

    print("\n" + "=" * 74)
    print(f" ROLE 3 LAB (PART A): MULTI-AGENT ALPHA-BETA CUTOFF TRACE ({maze_name}, depth={depth})")
    print("=" * 74)
    print(state.render())
    print("-" * 74)
    for line in trace:
        print(line)
    if len(trace) >= 45:
        print("  ... (trace output truncated for readability)")
    print("-" * 74)
    print(f" Decision: {act} | Minimax Val={v_mm:.2f} == Alpha-Beta Val={v_ab:.2f}")
    print(f" Nodes   : Minimax={n_mm} vs. Ordered Alpha-Beta={n_ab} (-{red:.1f}%, {ab_ord.cutoffs} cutoffs)")
    print("=" * 74)


def run_role3_timed_race(maze_name: str = "smallClassic", time_limit_ms: float = 100.0) -> None:
    """Role 3B Lab: Live 100 ms iterative-deepening depth race between all 3 agents."""
    state = load_maze(maze_name)
    print("\n" + "=" * 74)
    print(f" ROLE 3 LAB (PART B): LIVE {time_limit_ms:.0f} ms ITERATIVE-DEEPENING RACE ({maze_name})")
    print("=" * 74)
    print(state.render())
    print("-" * 74)
    for kind, label in [
        ("minimax", "System A: Standard Minimax"),
        ("alphabeta", "System B1: Alpha-Beta (Default)"),
        ("alphabeta_ordered", "System B2: Alpha-Beta (Ordered)"),
    ]:
        racer = TimedSearchAgent(agent_kind=kind, time_limit_ms=time_limit_ms, max_depth=8)
        act, val, nodes, depth_done, ms = racer.get_action(state)
        print(f" {label:<33s} | Completed Depth={depth_done} plies | Move={act:<5s} | Nodes={nodes:6d} | Time={ms:5.1f} ms")
    print("=" * 74)


# ----------------------------------------------------------------------------
# 9. ALL-ROLES ORAL DEFENSE Q&A DRILL (Privacy-Clean, Covers Whole Project)
# ----------------------------------------------------------------------------
DEFENSE_QA: List[Tuple[str, str, str]] = [
    ("Role 1 - Problem", "Why do simple reactive rules fail in Pac-Man?",
     "Reacting only to adjacent tiles leads Pac-Man into dead ends where ghosts trap it; multi-step lookahead prevents traps."),
    ("Role 1 - PEAS", "List the 4 PEAS components for our Pac-Man agent.",
     "P: +10 dot, +200 scared ghost, +500 win, -1 step, -500 caught by active ghost; E: 2D grid, walls, dots, power capsules, ghosts; A: North/South/East/West/Stop; S: coordinates, ghost scared timers, food/capsules, score."),
    ("Role 1 - Environment", "How is the Pac-Man environment classified (Chapter 2)?",
     "Fully observable, discrete, sequential, multi-agent competitive; deterministic with fixed chasing ghosts, stochastic with random ghosts."),
    ("Role 1 - Fairness", "Why is our comparison between Minimax and Alpha-Beta strictly fair?",
     "Both use identical mazes, ghost seeds, rules, and static heuristic Eval(s); only the branch-pruning rule changes."),
    ("Role 2 - Search", "Why can't we just use BFS or A* Search once ghosts enter the maze?",
     "BFS/A* assume a static world where one fixed path works; ghosts actively respond after every move, requiring an adversarial game-tree policy."),
    ("Role 2 - Game Theory", "Why is Pac-Man modeled as a zero-sum game?",
     "Pac-Man (MAX) and chasing ghosts (MIN) have directly opposite goals, so one utility value captures both sides' opposing objectives."),
    ("Role 2 - Complexity", "What are Standard Minimax's time and space complexities, and why is space linear?",
     "Time is O(b^m) and space is O(b * m) because recursive depth-first traversal stores only the active root-to-leaf path and sibling moves."),
    ("Role 2 - Cutoff", "Why do we need a depth limit and static Eval(s) in Pac-Man?",
     "A full Pac-Man match lasts hundreds of steps, making complete search to win/loss computationally impossible inside a real-time move limit (Shannon, 1950)."),
    ("Role 2 - Horizon", "What is the horizon effect?",
     "When search stops at depth d, a dangerous ghost trap occurring at depth d+1 remains invisible until it is too late."),
    ("Role 3 - Bounds", "What are alpha and beta, and what are their initial values?",
     "Alpha is the best (highest) score MAX can already guarantee along the path (starts at -inf); Beta is the lowest score MIN can force (starts at +inf)."),
    ("Role 3 - Cutoffs", "State the exact cutoff rules at MIN and MAX nodes.",
     "At a MIN node, prune remaining children if v <= alpha; at a MAX node, prune remaining children if v >= beta."),
    ("Role 3 - Equivalence", "Does Alpha-Beta Pruning ever pick a different move than Standard Minimax at the same depth?",
     "No. Knuth & Moore (1975) proved exact root equivalence, and our simulator verified 100% identical root values across every test state."),
    ("Role 3 - Ordering", "How does move ordering change Alpha-Beta's time complexity?",
     "Worst ordering stays O(b^m) with zero cutoffs; optimal ordering drops complexity to O(b^(m/2)), shrinking effective branching to sqrt(b) and roughly doubling depth."),
    ("Role 3 - Multi-Agent", "How does a multi-agent Pac-Man tree differ from Chess?",
     "Each ply runs 1 MAX layer (Pac-Man) followed sequentially by k MIN layers (Ghost 1..k); depth decrements only after the last ghost moves."),
    ("Results - RQ1", "How many nodes did Ordered Alpha-Beta cut on smallClassic at depth 4?",
     "97.6% reduction: from 508,639 nodes (1,588.7 ms, failing 100 ms cap by ~16x) down to 11,991 nodes (81.1 ms, 19.6x faster, fitting inside 100 ms)."),
    ("Results - RQ2", "How much deeper did Alpha-Beta search under the 100 ms per-move limit?",
     "Roughly +1.25 to +1.35 full plies deeper: smallClassic 4.30 vs. 2.95 plies (+1.35) and mediumClassic 4.17 vs. 2.92 plies (+1.25, raising score from +239.4 to +321.2)."),
    ("Results - Discussion", "Why didn't searching deeper in 100 ms raise score on every single maze?",
     "Two reasons: on tight mazes like smallClassic, paranoid worst-case assumptions (Sturtevant, 2008) cause cautious retreat against scatter ghosts (-1/step), and Manhattan distance ignores walls (heuristic ceiling)."),
    ("Results - RQ3", "How did both systems perform against random ghosts vs. chasing ghosts, and what algorithm fits random ghosts better?",
     "60%-80% win rates (+723 to +815 avg score) against random ghosts vs. 0%-20% (-406 to -57) against coordinated chasing ghosts, while Alpha-Beta cut ~78%-79% nodes/move at depth 2; Expectimax fits purely random ghosts better."),
    ("Ethics & Safety", "What safety issue arises if worst-case Minimax is deployed in physical autonomous vehicles?",
     "Treating nearby drivers or pedestrians as optimal adversaries causes overly defensive freezing or sudden braking; however, tree search stays transparently auditable."),
    ("Recommendation", "What is our final practical recommendation?",
     "Use Alpha-Beta Pruning with move ordering for adversarial search at depth >= 3; keep unpruned Minimax only for tiny depth <= 2 demos or correctness test oracles."),
]


def run_defense_quiz(num_questions: int = 5) -> None:
    print("\n" + "=" * 74)
    print(" ALL-ROLES ORAL DEFENSE DRILL (Master Every Part of the Project)")
    print("=" * 74)
    pool = list(DEFENSE_QA)
    random.shuffle(pool)
    selected = pool[: min(num_questions, len(pool))]
    for idx, (tag, q_text, ans) in enumerate(selected, 1):
        print(f"\nQ{idx}/{len(selected)} [{tag}]: {q_text}")
        if sys.stdin.isatty():
            resp = input("  Think of your answer, then press [Enter] to reveal (or 'q' to quit): ").strip().lower()
            if resp == "q":
                break
        print(f"  -> Model Answer: {ans}")
    print("\n" + "=" * 74)


# ----------------------------------------------------------------------------
# 10. GAME RUNNERS & FULL REPRODUCIBLE BENCHMARK SUITE (RQ1, RQ2, RQ3)
# ----------------------------------------------------------------------------
def run_fixed_depth_game(
    maze_name: str,
    agent_kind: str,
    depth: int,
    ghost_policy: str = "chasing",
    seed: int = 42,
    max_steps: int = 120,
    verbose: bool = False,
) -> dict:
    rng = random.Random(seed)
    state = load_maze(maze_name)
    total_nodes = 0
    total_ms = 0.0
    moves_made = 0

    if agent_kind == "minimax":
        agent = MinimaxAgent(depth=depth)
    elif agent_kind == "alphabeta":
        agent = AlphaBetaAgent(depth=depth, move_ordering=False)
    else:
        agent = AlphaBetaAgent(depth=depth, move_ordering=True)

    while not state.is_terminal() and moves_made < max_steps:
        t0 = time.perf_counter()
        action, root_val, nodes = agent.get_action(state)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        total_nodes += nodes
        total_ms += dt_ms
        moves_made += 1
        state = state.generate_successor(0, action)

        if verbose:
            print(f"\nStep {moves_made} | Action: {action} | Val: {root_val:.1f} | Nodes: {nodes} | {dt_ms:.2f} ms | Score: {state.score}")
            print(state.render())
            time.sleep(0.10)

        if state.is_terminal():
            break

        for g in range(1, state.num_agents()):
            g_act = ghost_action(state, g, ghost_policy, rng)
            state = state.generate_successor(g, g_act)
            if state.is_terminal():
                break

    return {
        "maze": maze_name,
        "agent": agent_kind,
        "depth": depth,
        "ghost_policy": ghost_policy,
        "won": state.is_win(),
        "score": state.score,
        "steps": moves_made,
        "total_nodes": total_nodes,
        "avg_nodes_per_move": round(total_nodes / max(moves_made, 1), 2),
        "avg_ms_per_move": round(total_ms / max(moves_made, 1), 3),
        "total_ms": round(total_ms, 2),
    }


def run_timed_game(
    maze_name: str,
    agent_kind: str,
    time_limit_ms: float = 100.0,
    ghost_policy: str = "chasing",
    seed: int = 42,
    max_steps: int = 65,
) -> dict:
    rng = random.Random(seed)
    state = load_maze(maze_name)
    agent = TimedSearchAgent(agent_kind=agent_kind, time_limit_ms=time_limit_ms, max_depth=8)
    depths = []
    total_nodes = 0
    total_ms = 0.0
    moves_made = 0

    while not state.is_terminal() and moves_made < max_steps:
        action, _, nodes, comp_d, dt_ms = agent.get_action(state)
        depths.append(comp_d)
        total_nodes += nodes
        total_ms += dt_ms
        moves_made += 1
        state = state.generate_successor(0, action)
        if state.is_terminal():
            break
        for g in range(1, state.num_agents()):
            g_act = ghost_action(state, g, ghost_policy, rng)
            state = state.generate_successor(g, g_act)
            if state.is_terminal():
                break

    return {
        "maze": maze_name,
        "agent": agent_kind,
        "time_limit_ms": time_limit_ms,
        "won": state.is_win(),
        "score": state.score,
        "steps": moves_made,
        "avg_depth": round(sum(depths) / max(len(depths), 1), 2),
        "max_depth": max(depths) if depths else 0,
        "avg_nodes_per_move": round(total_nodes / max(moves_made, 1), 1),
        "avg_ms_per_move": round(total_ms / max(moves_made, 1), 2),
    }


def verify_root_equivalence() -> dict:
    checks = []
    for maze_name in ["miniClassic", "smallClassic"]:
        st = load_maze(maze_name)
        for d in [2, 3]:
            mm = MinimaxAgent(depth=d)
            ab_def = AlphaBetaAgent(depth=d, move_ordering=False)
            ab_ord = AlphaBetaAgent(depth=d, move_ordering=True)
            _, v_mm, n_mm = mm.get_action(st)
            _, v_ab, n_ab = ab_def.get_action(st)
            _, v_ord, n_ord = ab_ord.get_action(st)
            match = (abs(v_mm - v_ab) < 1e-9) and (abs(v_mm - v_ord) < 1e-9)
            assert match, f"Mismatch on {maze_name} d={d}: {v_mm}, {v_ab}, {v_ord}"
            checks.append({
                "maze": maze_name,
                "depth": d,
                "root_value": round(v_mm, 3),
                "minimax_nodes": n_mm,
                "alphabeta_default_nodes": n_ab,
                "alphabeta_ordered_nodes": n_ord,
                "exact_match": match,
            })
    return {"all_matched": all(c["exact_match"] for c in checks), "details": checks}


def run_full_benchmark() -> None:
    print("===================================================================")
    print("  University AI Course Project - Pac-Man Adversarial Benchmark")
    print("===================================================================")

    print("\n[0] Verifying Root-Value Equivalence (Minimax vs. Alpha-Beta)...")
    equiv = verify_root_equivalence()
    print(f"    Equivalence Verified: {equiv['all_matched']} ({len(equiv['details'])} test states)")

    print("\n[1] Running Experiment 1 (RQ1): Fixed-Depth Node Reduction (Depths 2, 3, 4)...")
    exp1_results = []
    for maze_name, depths in [("miniClassic", [2, 3, 4]), ("smallClassic", [2, 3])]:
        rng = random.Random(101)
        st = load_maze(maze_name)
        sample_states = [st]
        roll_agent = AlphaBetaAgent(depth=2, move_ordering=True)
        for _ in range(4):
            act, _, _ = roll_agent.get_action(st)
            st = st.generate_successor(0, act)
            if st.is_terminal():
                break
            for g in range(1, st.num_agents()):
                st = st.generate_successor(g, ghost_action(st, g, "chasing", rng))
                if st.is_terminal():
                    break
            if not st.is_terminal():
                sample_states.append(st)

        for d in depths:
            row = {"maze": maze_name, "depth": d, "sample_states": len(sample_states)}
            for kind, label in [("minimax", "minimax"), ("alphabeta", "ab_default"), ("alphabeta_ordered", "ab_ordered")]:
                nodes_list, ms_list, vals = [], [], []
                for s in sample_states:
                    if kind == "minimax":
                        ag = MinimaxAgent(depth=d)
                    elif kind == "alphabeta":
                        ag = AlphaBetaAgent(depth=d, move_ordering=False)
                    else:
                        ag = AlphaBetaAgent(depth=d, move_ordering=True)
                    t0 = time.perf_counter()
                    _, v, n = ag.get_action(s)
                    ms = (time.perf_counter() - t0) * 1000.0
                    nodes_list.append(n)
                    ms_list.append(ms)
                    vals.append(v)
                row[f"{label}_avg_nodes"] = round(sum(nodes_list) / len(nodes_list), 1)
                row[f"{label}_avg_ms"] = round(sum(ms_list) / len(ms_list), 3)
                row[f"{label}_vals"] = vals

            mm_v = row.pop("minimax_vals")
            ab_v = row.pop("ab_default_vals")
            ao_v = row.pop("ab_ordered_vals")
            row["identical_decisions"] = all(abs(a - b) < 1e-9 and abs(a - c) < 1e-9 for a, b, c in zip(mm_v, ab_v, ao_v))
            row["ab_default_reduction_pct"] = round(100.0 * (1.0 - row["ab_default_avg_nodes"] / row["minimax_avg_nodes"]), 2)
            row["ab_ordered_reduction_pct"] = round(100.0 * (1.0 - row["ab_ordered_avg_nodes"] / row["minimax_avg_nodes"]), 2)
            row["ab_default_speedup"] = round(row["minimax_avg_ms"] / max(row["ab_default_avg_ms"], 1e-6), 2)
            row["ab_ordered_speedup"] = round(row["minimax_avg_ms"] / max(row["ab_ordered_avg_ms"], 1e-6), 2)
            exp1_results.append(row)
            print(
                f"    {maze_name} d={d}: Minimax={row['minimax_avg_nodes']:.0f} nodes ({row['minimax_avg_ms']:.2f}ms) | "
                f"AB-Def={row['ab_default_avg_nodes']:.0f} (-{row['ab_default_reduction_pct']}%) | "
                f"AB-Ord={row['ab_ordered_avg_nodes']:.0f} (-{row['ab_ordered_reduction_pct']}%, {row['ab_ordered_speedup']}x faster) | "
                f"Match={row['identical_decisions']}"
            )

    st_sc = load_maze("smallClassic")
    t0 = time.perf_counter()
    _, _, n_ab4 = AlphaBetaAgent(depth=4, move_ordering=True).get_action(st_sc)
    ms_ab4 = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    _, _, n_abd4 = AlphaBetaAgent(depth=4, move_ordering=False).get_action(st_sc)
    ms_abd4 = (time.perf_counter() - t0) * 1000.0
    mm4 = MinimaxAgent(depth=4)
    t0 = time.perf_counter()
    try:
        _, _, n_mm4 = mm4.get_action(st_sc, deadline=t0 + 10.0)
        ms_mm4 = (time.perf_counter() - t0) * 1000.0
        mm4_timed_out = False
    except SearchTimeout:
        n_mm4 = mm4.nodes_expanded
        ms_mm4 = (time.perf_counter() - t0) * 1000.0
        mm4_timed_out = True
    exp1_small_d4 = {
        "maze": "smallClassic",
        "depth": 4,
        "minimax_nodes": n_mm4,
        "minimax_ms": round(ms_mm4, 1),
        "minimax_timed_out_5s": mm4_timed_out,
        "ab_default_nodes": n_abd4,
        "ab_default_ms": round(ms_abd4, 2),
        "ab_ordered_nodes": n_ab4,
        "ab_ordered_ms": round(ms_ab4, 2),
    }
    print(f"    smallClassic d=4 (2 ghosts): Minimax={n_mm4} ({ms_mm4:.1f}ms) | AB-Def={n_abd4} ({ms_abd4:.1f}ms) | AB-Ord={n_ab4} ({ms_ab4:.1f}ms)")

    print("\n[2] Running Experiment 2 (RQ2): 100 ms Time Limit Per Move (5 games/config)...")
    exp2_results = []
    for maze_name in ["smallClassic", "mediumClassic"]:
        for kind in ["minimax", "alphabeta", "alphabeta_ordered"]:
            games = [
                run_timed_game(maze_name, kind, time_limit_ms=100.0, ghost_policy="chasing", seed=200 + i, max_steps=65)
                for i in range(5)
            ]
            summary = {
                "maze": maze_name,
                "agent": kind,
                "time_limit_ms": 100.0,
                "games": len(games),
                "win_rate_pct": round(100.0 * sum(g["won"] for g in games) / len(games), 1),
                "avg_score": round(sum(g["score"] for g in games) / len(games), 1),
                "avg_depth": round(sum(g["avg_depth"] for g in games) / len(games), 2),
                "max_depth": max(g["max_depth"] for g in games),
                "avg_steps": round(sum(g["steps"] for g in games) / len(games), 1),
            }
            exp2_results.append(summary)
            print(
                f"    {maze_name} | {kind:17s} | avg_depth={summary['avg_depth']:.2f} (max {summary['max_depth']}) | "
                f"win={summary['win_rate_pct']}% | avg_score={summary['avg_score']}"
            )

    print("\n[3] Running Experiment 3 (RQ3): Chasing vs. Random Ghosts (10 games/config)...")
    exp3_results = []
    for ghost_policy in ["chasing", "random"]:
        for kind, depth in [("minimax", 2), ("alphabeta_ordered", 2), ("alphabeta_ordered", 3)]:
            games = [
                run_fixed_depth_game("smallClassic", kind, depth=depth, ghost_policy=ghost_policy, seed=300 + i)
                for i in range(10)
            ]
            summary = {
                "maze": "smallClassic",
                "ghost_policy": ghost_policy,
                "agent": kind,
                "depth": depth,
                "games": len(games),
                "win_rate_pct": round(100.0 * sum(g["won"] for g in games) / len(games), 1),
                "avg_score": round(sum(g["score"] for g in games) / len(games), 1),
                "avg_steps": round(sum(g["steps"] for g in games) / len(games), 1),
                "avg_nodes_per_move": round(sum(g["avg_nodes_per_move"] for g in games) / len(games), 1),
                "avg_ms_per_move": round(sum(g["avg_ms_per_move"] for g in games) / len(games), 2),
            }
            exp3_results.append(summary)
            print(
                f"    ghost={ghost_policy:7s} | {kind:17s} d={depth} | win={summary['win_rate_pct']:5.1f}% | "
                f"score={summary['avg_score']:6.1f} | nodes/move={summary['avg_nodes_per_move']:7.1f} ({summary['avg_ms_per_move']:.2f}ms)"
            )

    all_data = {
        "equivalence_verification": equiv,
        "exp1_fixed_depth": exp1_results,
        "exp1_smallClassic_depth4": exp1_small_d4,
        "exp2_time_budget_100ms": exp2_results,
        "exp3_ghost_policies": exp3_results,
    }
    res_json = BASE_DIR / "results.json"
    res_csv = BASE_DIR / "results_summary.csv"
    with res_json.open("w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)

    with res_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "maze", "depth", "minimax_avg_nodes", "ab_default_avg_nodes",
                "ab_ordered_avg_nodes", "ab_default_reduction_pct", "ab_ordered_reduction_pct",
                "minimax_avg_ms", "ab_default_avg_ms", "ab_ordered_avg_ms",
                "ab_default_speedup", "ab_ordered_speedup", "identical_decisions",
            ],
        )
        writer.writeheader()
        for r in exp1_results:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    print(f"\nSaved {res_json} and {res_csv}")


# ----------------------------------------------------------------------------
# 11. INTERACTIVE ALL-ROLES MENU
# ----------------------------------------------------------------------------
def run_interactive_menu() -> None:
    while True:
        print("\n" + "=" * 74)
        print("  PAC-MAN ADVERSARIAL SEARCH LAB  (University AI Course Project)")
        print("  Works on Windows & Linux - Every Member Can Practice Every Role")
        print("  Credits: Inspired by UC Berkeley CS188 (DeNero & Klein, 2010);")
        print("           Russell & Norvig (2020); Knuth & Moore (1975). See REFERENCES.md")
        print("=" * 74)
        print("  1. [Role 1 - Project Lead]   Side-by-Side Comparison & PEAS Live Demo")
        print("  2. [Role 2 - System A]       Standard Minimax & Eval(s) Step Inspector")
        print("  3. [Role 3 - System B]       Alpha-Beta Multi-Agent Cutoff Tree Tracer")
        print("  4. [Role 3 - Real-Time]      Live 100 ms Iterative-Deepening Depth Race")
        print("  5. [Play Custom Game]        Watch Pac-Man Live (Chasing vs. Random Ghosts)")
        print("  6. [All Members - Defense]   Oral Defense Q&A Practice Drill (20 Q&As)")
        print("  7. [Full Benchmark]          Run RQ1 / RQ2 / RQ3 Suite & Save CSV/JSON")
        print("  8. [Web GUI Visualizer]      Launch Browser Visualizer, Tree Tracer & Tracker")
        print("  0. Exit")
        print("-" * 74)
        choice = input("Select an option (0-8): ").strip()

        if choice == "0":
            print("Goodbye!")
            break
        elif choice == "1":
            maze = input("Maze [miniClassic / smallClassic] (default smallClassic): ").strip() or "smallClassic"
            if maze not in MAZES:
                maze = "smallClassic"
            d_str = input("Search depth [2 or 3] (default 3): ").strip() or "3"
            depth = int(d_str) if d_str.isdigit() else 3
            step_mode = input("Pause after each step? [y/N]: ").strip().lower() == "y"
            run_role1_side_by_side(maze_name=maze, depth=depth, steps_limit=10, interactive_step=step_mode)
        elif choice == "2":
            maze = input("Maze [miniClassic / smallClassic] (default miniClassic): ").strip() or "miniClassic"
            if maze not in MAZES:
                maze = "miniClassic"
            gp = input("Ghosts [chasing / random] (default chasing): ").strip() or "chasing"
            gp = gp if gp in ("chasing", "random") else "chasing"
            step_mode = input("Pause after each step? [Y/n]: ").strip().lower() != "n"
            run_role2_minimax_inspector(maze_name=maze, depth=2, ghost_policy=gp, steps_limit=8, interactive_step=step_mode)
        elif choice == "3":
            maze = input("Maze [miniClassic / smallClassic] (default smallClassic): ").strip() or "smallClassic"
            if maze not in MAZES:
                maze = "smallClassic"
            d_str = input("Search depth [2 or 3] (default 2): ").strip() or "2"
            depth = int(d_str) if d_str.isdigit() else 2
            run_role3_alphabeta_trace(maze_name=maze, depth=depth)
        elif choice == "4":
            maze = input("Maze [smallClassic / mediumClassic] (default smallClassic): ").strip() or "smallClassic"
            if maze not in MAZES:
                maze = "smallClassic"
            run_role3_timed_race(maze_name=maze, time_limit_ms=100.0)
        elif choice == "5":
            ag = input("Agent [minimax / alphabeta / alphabeta_ordered] (default alphabeta_ordered): ").strip() or "alphabeta_ordered"
            ag = ag if ag in ("minimax", "alphabeta", "alphabeta_ordered") else "alphabeta_ordered"
            maze = input("Maze [miniClassic / smallClassic / mediumClassic] (default smallClassic): ").strip() or "smallClassic"
            maze = maze if maze in MAZES else "smallClassic"
            gp = input("Ghosts [chasing / random] (default random): ").strip() or "random"
            gp = gp if gp in ("chasing", "random") else "random"
            d_str = input("Depth [2 or 3] (default 2): ").strip() or "2"
            depth = int(d_str) if d_str.isdigit() else 2
            res = run_fixed_depth_game(maze, ag, depth, gp, seed=42, max_steps=60, verbose=True)
            print("\n=== GAME SUMMARY ===")
            for k, v in res.items():
                print(f"  {k}: {v}")
        elif choice == "6":
            n_str = input("How many practice questions? (1-20, default 5): ").strip() or "5"
            n_q = int(n_str) if n_str.isdigit() else 5
            run_defense_quiz(num_questions=max(1, min(20, n_q)))
        elif choice == "7":
            run_full_benchmark()
        elif choice == "8":
            import web_lab
            web_lab.serve(port=8765, open_browser=True)
        else:
            print("Invalid option. Please choose 0 through 8.")


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(
        description="Pac-Man Adversarial Search Lab - Minimax vs. Alpha-Beta (Windows & Linux)",
        epilog="Credits: Clean-room Python 3 simulator by M7md3b; inspired by UC Berkeley CS188 (DeNero & Klein, 2010), Russell & Norvig (2020), and Knuth & Moore (1975). See REFERENCES.md for all 10 academic references.",
    )
    parser.add_argument("--menu", action="store_true", help="Launch interactive all-roles menu")
    parser.add_argument("--compare", action="store_true", help="Role 1: Side-by-side live comparison & PEAS")
    parser.add_argument("--play", action="store_true", help="Play a single ASCII game")
    parser.add_argument("--explain", action="store_true", help="Role 2: Show Eval(s) term breakdown per move")
    parser.add_argument("--trace", action="store_true", help="Role 3A: Print live alpha-beta multi-agent cutoff trace")
    parser.add_argument("--timed-race", action="store_true", help="Role 3B: Run 100 ms iterative-deepening depth race")
    parser.add_argument("--quiz", action="store_true", help="All Roles: Oral defense Q&A drill")
    parser.add_argument("--benchmark", action="store_true", help="Run full RQ1/RQ2/RQ3 empirical benchmark suite")
    parser.add_argument("--web", action="store_true", help="Launch interactive Web GUI visualizer & tracer")
    parser.add_argument("--port", type=int, default=8765, help="Port for --web server (default 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser with --web")
    parser.add_argument("--agent", choices=["minimax", "alphabeta", "alphabeta_ordered"], default="alphabeta_ordered")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--maze", choices=list(MAZES.keys()), default="smallClassic")
    parser.add_argument("--ghosts", choices=["chasing", "random"], default="chasing")
    parser.add_argument("--steps", type=int, default=8, help="Step limit for compare/explain demos")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.web:
        import web_lab
        web_lab.serve(port=args.port, open_browser=not args.no_browser)
    elif args.benchmark:
        run_full_benchmark()
    elif args.compare:
        run_role1_side_by_side(maze_name=args.maze, depth=args.depth, ghost_policy=args.ghosts, steps_limit=args.steps)
    elif args.explain:
        run_role2_minimax_inspector(maze_name=args.maze, depth=args.depth, ghost_policy=args.ghosts, steps_limit=args.steps)
    elif args.trace:
        run_role3_alphabeta_trace(maze_name=args.maze, depth=args.depth)
    elif args.timed_race:
        run_role3_timed_race(maze_name=args.maze, time_limit_ms=100.0)
    elif args.quiz:
        run_defense_quiz(num_questions=5)
    elif args.play:
        res = run_fixed_depth_game(args.maze, args.agent, args.depth, args.ghosts, args.seed, verbose=True)
        print("\n=== GAME SUMMARY ===")
        for k, v in res.items():
            print(f"  {k}: {v}")
    else:
        run_interactive_menu()


if __name__ == "__main__":
    main()
