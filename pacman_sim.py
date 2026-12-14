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
import atexit
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait as futures_wait
import csv
import json
import math
from operator import itemgetter
import os
from pathlib import Path
import random
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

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
class _MazeGeometry:
    """Precomputed static maze tables (legal moves, Manhattan rings, ghost tables).

    Shared across all GameState instances on the same layout so tree search
    performs O(1) lookups with zero wall-set checks or coordinate scans.
    """

    __slots__ = (
        "width",
        "height",
        "walls",
        "idx_to_pos",
        "pos_to_idx",
        "pac_moves",
        "pac_next_idxs",
        "pac_action_names",
        "ghost_moves",
        "ghost_next_idxs",
        "ghost_action_names",
        "food_rings",
        "dist_table",
        "active_pen_table",
        "scared_bonus_table",
    )

    def __init__(self, width: int, height: int, walls: frozenset):
        self.width = width
        self.height = height
        self.walls = walls

        n_cells = width * height
        idx_to_pos: List[Tuple[int, int]] = [(i % width, i // width) for i in range(n_cells)]
        pos_to_idx: Dict[Tuple[int, int], int] = {pos: i for i, pos in enumerate(idx_to_pos)}
        self.idx_to_pos = tuple(idx_to_pos)
        self.pos_to_idx = pos_to_idx

        open_cells = [i for i, pos in enumerate(idx_to_pos) if pos not in walls]

        pac_moves = []
        pac_next_idxs = []
        pac_action_names = []
        ghost_moves = []
        ghost_next_idxs = []
        ghost_action_names = []

        for idx in range(n_cells):
            x, y = idx_to_pos[idx]
            pm = []
            pn = []
            pa = []
            for name in PACMAN_ACTION_ORDER:
                dx, dy = ACTIONS[name]
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in walls:
                    nidx = ny * width + nx
                    pm.append((name, nidx))
                    pn.append(nidx)
                    pa.append(name)
            pac_moves.append(tuple(pm))
            pac_next_idxs.append(tuple(pn))
            pac_action_names.append(tuple(pa))

            gm = []
            gn = []
            ga = []
            for name in GHOST_ACTION_ORDER:
                dx, dy = ACTIONS[name]
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in walls:
                    nidx = ny * width + nx
                    gm.append((name, nidx))
                    gn.append(nidx)
                    ga.append(name)
            ghost_moves.append(tuple(gm))
            ghost_next_idxs.append(tuple(gn))
            ghost_action_names.append(tuple(ga))

        self.pac_moves = tuple(pac_moves)
        self.pac_next_idxs = tuple(pac_next_idxs)
        self.pac_action_names = tuple(pac_action_names)
        self.ghost_moves = tuple(ghost_moves)
        self.ghost_next_idxs = tuple(ghost_next_idxs)
        self.ghost_action_names = tuple(ghost_action_names)

        max_d = width + height
        dist_table = []
        active_pen_table = []
        food_rings = []
        for i in range(n_cells):
            xi, yi = idx_to_pos[i]
            d_row = []
            ap_row = []
            rings: Dict[int, int] = {}
            for j in range(n_cells):
                xj, yj = idx_to_pos[j]
                d = abs(xi - xj) + abs(yi - yj)
                d_row.append(d)
                if d <= 1:
                    ap_row.append(-250.0)
                elif d == 2:
                    ap_row.append(-30.0)
                else:
                    ap_row.append(-2.0 / (d + 1.0))
            for j in open_cells:
                d = d_row[j]
                rings[d] = rings.get(d, 0) | (1 << j)
            dist_table.append(tuple(d_row))
            active_pen_table.append(tuple(ap_row))
            food_rings.append(tuple((10.0 / (d + 1.0), rings[d]) for d in sorted(rings)))

        self.dist_table = tuple(dist_table)
        self.active_pen_table = tuple(active_pen_table)
        self.food_rings = tuple(food_rings)
        self.scared_bonus_table = tuple(25.0 / (d + 1.0) for d in range(max_d + 1))


_GEOM_CACHE: Dict[Tuple[int, int, frozenset], _MazeGeometry] = {}


def _get_geometry(width: int, height: int, walls: frozenset) -> _MazeGeometry:
    key = (width, height, walls)
    geom = _GEOM_CACHE.get(key)
    if geom is None:
        geom = _MazeGeometry(width, height, walls)
        _GEOM_CACHE[key] = geom
    return geom


def _mask_to_frozenset(mask: int, idx_to_pos: Tuple[Tuple[int, int], ...]) -> frozenset:
    items = []
    m = mask
    while m:
        lsb = m & -m
        items.append(idx_to_pos[lsb.bit_length() - 1])
        m ^= lsb
    return frozenset(items)


class GameState:
    """Immutable-semantics PEAS game state backed by bitmasks and static geometry."""

    __slots__ = (
        "_geom",
        "walls",
        "width",
        "height",
        "pacman",
        "ghosts",
        "ghost_spawns",
        "scared_timers",
        "_pac_idx",
        "_ghost_idxs",
        "_spawn_idxs",
        "_food_mask",
        "_food_count",
        "_cap_mask",
        "_cap_count",
        "_food_cache",
        "_cap_cache",
        "score",
        "steps",
        "caught",
    )

    def __init__(
        self,
        walls: frozenset,
        width: int,
        height: int,
        pacman: Tuple[int, int],
        ghosts: Tuple[Tuple[int, int], ...],
        ghost_spawns: Tuple[Tuple[int, int], ...],
        scared_timers: Tuple[int, ...],
        food: frozenset,
        capsules: frozenset,
        score: int,
        steps: int = 0,
        caught: bool = False,
    ):
        geom = _get_geometry(width, height, walls)
        p2i = geom.pos_to_idx
        self._geom = geom
        self.walls = walls
        self.width = width
        self.height = height
        self.pacman = pacman
        self.ghosts = ghosts
        self.ghost_spawns = ghost_spawns
        self.scared_timers = scared_timers
        self._pac_idx = p2i[pacman]
        self._ghost_idxs = tuple(p2i[g] for g in ghosts)
        self._spawn_idxs = tuple(p2i[g] for g in ghost_spawns)

        fmask = 0
        for fx, fy in food:
            fmask |= 1 << (fy * width + fx)
        cmask = 0
        for cx, cy in capsules:
            cmask |= 1 << (cy * width + cx)

        self._food_mask = fmask
        self._food_count = len(food)
        self._cap_mask = cmask
        self._cap_count = len(capsules)
        self._food_cache: Optional[frozenset] = food if isinstance(food, frozenset) else frozenset(food)
        self._cap_cache: Optional[frozenset] = capsules if isinstance(capsules, frozenset) else frozenset(capsules)
        self.score = score
        self.steps = steps
        self.caught = caught

    @classmethod
    def _fast(
        cls,
        geom: _MazeGeometry,
        pac_idx: int,
        ghost_idxs: Tuple[int, ...],
        spawn_idxs: Tuple[int, ...],
        ghost_spawns: Tuple[Tuple[int, int], ...],
        scared_timers: Tuple[int, ...],
        food_mask: int,
        food_count: int,
        cap_mask: int,
        cap_count: int,
        score: int,
        steps: int,
        caught: bool,
        food_cache: Optional[frozenset] = None,
        cap_cache: Optional[frozenset] = None,
    ) -> "GameState":
        obj = cls.__new__(cls)
        i2p = geom.idx_to_pos
        obj._geom = geom
        obj.walls = geom.walls
        obj.width = geom.width
        obj.height = geom.height
        obj.pacman = i2p[pac_idx]
        obj.ghosts = tuple(i2p[g] for g in ghost_idxs)
        obj.ghost_spawns = ghost_spawns
        obj.scared_timers = scared_timers
        obj._pac_idx = pac_idx
        obj._ghost_idxs = ghost_idxs
        obj._spawn_idxs = spawn_idxs
        obj._food_mask = food_mask
        obj._food_count = food_count
        obj._cap_mask = cap_mask
        obj._cap_count = cap_count
        obj._food_cache = food_cache
        obj._cap_cache = cap_cache
        obj.score = score
        obj.steps = steps
        obj.caught = caught
        return obj

    @property
    def food(self) -> frozenset:
        if self._food_cache is None:
            self._food_cache = _mask_to_frozenset(self._food_mask, self._geom.idx_to_pos)
        return self._food_cache

    @property
    def capsules(self) -> frozenset:
        if self._cap_cache is None:
            self._cap_cache = _mask_to_frozenset(self._cap_mask, self._geom.idx_to_pos)
        return self._cap_cache

    def is_win(self) -> bool:
        return (not self.caught) and self._food_count == 0

    def is_lose(self) -> bool:
        return self.caught

    def is_terminal(self) -> bool:
        return self.caught or self._food_count == 0

    def num_agents(self) -> int:
        return 1 + len(self._ghost_idxs)

    def legal_actions(self, agent_index: int) -> List[str]:
        if self.caught or self._food_count == 0:
            return []
        if agent_index == 0:
            return list(self._geom.pac_action_names[self._pac_idx])
        return list(self._geom.ghost_action_names[self._ghost_idxs[agent_index - 1]])

    def generate_successor(self, agent_index: int, action: str) -> "GameState":
        dx, dy = ACTIONS[action]
        geom = self._geom
        w = geom.width
        if agent_index == 0:
            nx = self.pacman[0] + dx
            ny = self.pacman[1] + dy
            new_pac_idx = ny * w + nx
            new_score = self.score - 1  # -1 per time step (including Stop)
            new_food_mask = self._food_mask
            new_food_cnt = self._food_count
            new_food_cache = self._food_cache
            new_cap_mask = self._cap_mask
            new_cap_cnt = self._cap_count
            new_cap_cache = self._cap_cache
            ghost_idxs = self._ghost_idxs
            timers = self.scared_timers
            spawn_idxs = self._spawn_idxs
            caught = False

            # Check ghost collision first: active ghost catches Pac-Man (-500),
            # scared ghost is eaten (+200) and returns to its spawn tile.
            g_mut = None
            t_mut = None
            for idx, g_idx in enumerate(ghost_idxs):
                if g_idx == new_pac_idx:
                    if timers[idx] == 0:
                        caught = True
                        new_score -= 500
                        break
                    else:
                        new_score += 200
                        if g_mut is None:
                            g_mut = list(ghost_idxs)
                            t_mut = list(timers)
                        g_mut[idx] = spawn_idxs[idx]
                        t_mut[idx] = 0

            if not caught:
                bit = 1 << new_pac_idx
                if new_food_mask & bit:
                    new_food_mask ^= bit
                    new_food_cnt -= 1
                    new_food_cache = None
                    new_score += 10
                    if new_food_cnt == 0:
                        new_score += 500
                if new_cap_mask & bit:
                    new_cap_mask ^= bit
                    new_cap_cnt -= 1
                    new_cap_cache = None
                    t_mut = [SCARED_TIME for _ in ghost_idxs]

            return GameState._fast(
                geom=geom,
                pac_idx=new_pac_idx,
                ghost_idxs=tuple(g_mut) if g_mut is not None else ghost_idxs,
                spawn_idxs=spawn_idxs,
                ghost_spawns=self.ghost_spawns,
                scared_timers=tuple(t_mut) if t_mut is not None else timers,
                food_mask=new_food_mask,
                food_count=new_food_cnt,
                cap_mask=new_cap_mask,
                cap_count=new_cap_cnt,
                score=new_score,
                steps=self.steps + 1,
                caught=caught,
                food_cache=new_food_cache,
                cap_cache=new_cap_cache,
            )
        else:
            g_i = agent_index - 1
            gx, gy = self.ghosts[g_i]
            new_g_idx = (gy + dy) * w + (gx + dx)
            ghosts_list = list(self._ghost_idxs)
            timers_list = list(self.scared_timers)
            was_scared = timers_list[g_i] > 0
            ghosts_list[g_i] = new_g_idx
            timers_list[g_i] = timers_list[g_i] - 1 if was_scared else 0

            caught = False
            new_score = self.score
            if new_g_idx == self._pac_idx:
                if was_scared:
                    new_score += 200
                    ghosts_list[g_i] = self._spawn_idxs[g_i]
                    timers_list[g_i] = 0
                else:
                    caught = True
                    new_score -= 500

            return GameState._fast(
                geom=geom,
                pac_idx=self._pac_idx,
                ghost_idxs=tuple(ghosts_list),
                spawn_idxs=self._spawn_idxs,
                ghost_spawns=self.ghost_spawns,
                scared_timers=tuple(timers_list),
                food_mask=self._food_mask,
                food_count=self._food_count,
                cap_mask=self._cap_mask,
                cap_count=self._cap_count,
                score=new_score,
                steps=self.steps,
                caught=caught,
                food_cache=self._food_cache,
                cap_cache=self._cap_cache,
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
def _food_bonus_fast(food_rings: Tuple[Tuple[Tuple[float, int], ...], ...], pac_idx: int, food_mask: int) -> float:
    for bonus, rmask in food_rings[pac_idx]:
        if food_mask & rmask:
            return bonus
    return 0.0


def _eval_fast(
    food_rings: Tuple[Tuple[Tuple[float, int], ...], ...],
    dist_table: Tuple[Tuple[int, ...], ...],
    active_pen_table: Tuple[Tuple[float, ...], ...],
    scared_bonus_table: Tuple[float, ...],
    pac_idx: int,
    g_idxs: Tuple[int, ...],
    timers: Tuple[int, ...],
    food_mask: int,
    food_cnt: int,
    cap_cnt: int,
    score: int,
    caught: bool,
    cached_food_bonus: float = -1.0,
) -> float:
    if caught:
        return float(score) - 1000.0
    if food_cnt == 0:
        return float(score) + 1000.0

    val = float(score)
    if food_mask:
        if cached_food_bonus >= 0.0:
            val += cached_food_bonus
        else:
            for bonus, rmask in food_rings[pac_idx]:
                if food_mask & rmask:
                    val += bonus
                    break
        val -= 4.0 * food_cnt

    if cap_cnt:
        val -= 20.0 * cap_cnt

    n_g = len(g_idxs)
    if n_g == 2:
        t0, t1 = timers
        g0, g1 = g_idxs
        if t0 == 0 and t1 == 0:
            ap = active_pen_table[pac_idx]
            val += ap[g0]
            val += ap[g1]
        else:
            ap = active_pen_table[pac_idx]
            dt = dist_table[pac_idx]
            if t0 > 0:
                d = dt[g0]
                if d <= t0:
                    val += scared_bonus_table[d]
            else:
                val += ap[g0]
            if t1 > 0:
                d = dt[g1]
                if d <= t1:
                    val += scared_bonus_table[d]
            else:
                val += ap[g1]
    elif n_g == 1:
        t0 = timers[0]
        g0 = g_idxs[0]
        if t0 == 0:
            val += active_pen_table[pac_idx][g0]
        else:
            d = dist_table[pac_idx][g0]
            if d <= t0:
                val += scared_bonus_table[d]
    else:
        ap = active_pen_table[pac_idx]
        dt = dist_table[pac_idx]
        for i in range(n_g):
            ti = timers[i]
            gi = g_idxs[i]
            if ti > 0:
                d = dt[gi]
                if d <= ti:
                    val += scared_bonus_table[d]
            else:
                val += ap[gi]

    return val


def evaluate_state_breakdown(state: GameState) -> Dict[str, float]:
    """Return every additive term of Eval(s) so students can inspect how moves are scored."""
    if state.is_win():
        return {"score": float(state.score), "terminal": 1000.0, "food_bonus": 0.0, "food_left_pen": 0.0, "capsule_pen": 0.0, "ghost_pen": 0.0, "total": float(state.score) + 1000.0}
    if state.is_lose():
        return {"score": float(state.score), "terminal": -1000.0, "food_bonus": 0.0, "food_left_pen": 0.0, "capsule_pen": 0.0, "ghost_pen": 0.0, "total": float(state.score) - 1000.0}

    geom = state._geom
    food_bonus = 0.0
    food_left_pen = 0.0
    if state._food_mask:
        food_bonus = _food_bonus_fast(geom.food_rings, state._pac_idx, state._food_mask)
        food_left_pen = -4.0 * state._food_count

    capsule_pen = -20.0 * state._cap_count

    ghost_pen = 0.0
    ap = geom.active_pen_table[state._pac_idx]
    dt = geom.dist_table[state._pac_idx]
    sb = geom.scared_bonus_table
    for idx, g_idx in enumerate(state._ghost_idxs):
        timer = state.scared_timers[idx]
        if timer > 0:
            d = dt[g_idx]
            if d <= timer:
                ghost_pen += sb[d]
        else:
            ghost_pen += ap[g_idx]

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
    geom = state._geom
    return _eval_fast(
        geom.food_rings,
        geom.dist_table,
        geom.active_pen_table,
        geom.scared_bonus_table,
        state._pac_idx,
        state._ghost_idxs,
        state.scared_timers,
        state._food_mask,
        state._food_count,
        state._cap_count,
        state.score,
        state.caught,
    )


# ----------------------------------------------------------------------------
# 4. SYSTEM A: STANDARD MULTI-AGENT MINIMAX AGENT (+ PURE-PYTHON MULTI-CORE)
# ----------------------------------------------------------------------------
class SearchTimeout(Exception):
    def __init__(self, nodes: int = 0, cutoffs: int = 0):
        super().__init__("Search timed out")
        self.nodes = nodes
        self.cutoffs = cutoffs


class SearchCancelled(Exception):
    def __init__(self, nodes: int = 0, cutoffs: int = 0):
        super().__init__("Search cancelled")
        self.nodes = nodes
        self.cutoffs = cutoffs


CPU_COUNT = max(1, os.cpu_count() or 1)
_POOL_LOCK = threading.Lock()
_PROCESS_POOL: Optional[ProcessPoolExecutor] = None
_POOL_WORKERS = 0


def _init_pool_worker() -> None:
    """Ignore Ctrl+C (SIGINT) inside worker processes so parent handles clean shutdown."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass


def get_process_pool(max_workers: Optional[int] = None) -> ProcessPoolExecutor:
    """Return a shared, lazily initialized cross-platform ProcessPoolExecutor."""
    global _PROCESS_POOL, _POOL_WORKERS
    target = max(1, min(int(max_workers or CPU_COUNT), CPU_COUNT))
    with _POOL_LOCK:
        if _PROCESS_POOL is None or _POOL_WORKERS < target:
            if _PROCESS_POOL is not None:
                try:
                    _PROCESS_POOL.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
            _PROCESS_POOL = ProcessPoolExecutor(max_workers=target, initializer=_init_pool_worker)
            _POOL_WORKERS = target
        return _PROCESS_POOL


def shutdown_process_pool(force_kill: bool = False, wait: bool = False) -> None:
    """Cleanly shut down (or forcibly terminate on Cancel) worker processes."""
    global _PROCESS_POOL, _POOL_WORKERS
    with _POOL_LOCK:
        pool = _PROCESS_POOL
        _PROCESS_POOL = None
        _POOL_WORKERS = 0
    if pool is None:
        return
    if force_kill:
        procs = getattr(pool, "_processes", None)
        if isinstance(procs, dict):
            for proc in list(procs.values()):
                try:
                    proc.terminate()
                except Exception:
                    pass
    try:
        pool.shutdown(wait=wait and not force_kill, cancel_futures=True)
    except Exception:
        pass


atexit.register(shutdown_process_pool)


def _step_pac_prim(
    new_pac: int,
    g_idxs: Tuple[int, ...],
    spawn_idxs: Tuple[int, ...],
    timers: Tuple[int, ...],
    full_scared: Tuple[int, ...],
    food_mask: int,
    food_cnt: int,
    cap_mask: int,
    cap_cnt: int,
    score: int,
) -> Tuple[int, Tuple[int, ...], Tuple[int, ...], int, int, int, int, int, bool]:
    ns = score - 1
    caught = False
    n_g = len(g_idxs)

    if n_g == 2:
        g0, g1 = g_idxs
        t0, t1 = timers
        if g0 == new_pac:
            if t0 == 0:
                caught = True
                ns -= 500
            else:
                ns += 200
                g0 = spawn_idxs[0]
                t0 = 0
        if (not caught) and g1 == new_pac:
            if t1 == 0:
                caught = True
                ns -= 500
            else:
                ns += 200
                g1 = spawn_idxs[1]
                t1 = 0
        ng_idxs = (g0, g1) if (g0 != g_idxs[0] or g1 != g_idxs[1]) else g_idxs
        ntimers = (t0, t1) if (t0 != timers[0] or t1 != timers[1]) else timers
    elif n_g == 1:
        g0 = g_idxs[0]
        t0 = timers[0]
        if g0 == new_pac:
            if t0 == 0:
                caught = True
                ns -= 500
                ng_idxs = g_idxs
                ntimers = timers
            else:
                ns += 200
                ng_idxs = (spawn_idxs[0],)
                ntimers = (0,)
        else:
            ng_idxs = g_idxs
            ntimers = timers
    else:
        g_mut = None
        t_mut = None
        for idx in range(n_g):
            if g_idxs[idx] == new_pac:
                if timers[idx] == 0:
                    caught = True
                    ns -= 500
                    break
                else:
                    ns += 200
                    if g_mut is None:
                        g_mut = list(g_idxs)
                        t_mut = list(timers)
                    g_mut[idx] = spawn_idxs[idx]
                    t_mut[idx] = 0
        ng_idxs = tuple(g_mut) if g_mut is not None else g_idxs
        ntimers = tuple(t_mut) if t_mut is not None else timers

    nfm = food_mask
    nfc = food_cnt
    ncm = cap_mask
    ncc = cap_cnt
    if not caught:
        bit = 1 << new_pac
        if nfm & bit:
            nfm ^= bit
            nfc -= 1
            ns += 10
            if nfc == 0:
                ns += 500
        if ncm & bit:
            ncm ^= bit
            ncc -= 1
            ntimers = full_scared

    return new_pac, ng_idxs, ntimers, nfm, nfc, ncm, ncc, ns, caught


def _step_ghost_prim(
    g_i: int,
    new_g: int,
    pac_idx: int,
    g_idxs: Tuple[int, ...],
    spawn_idxs: Tuple[int, ...],
    timers: Tuple[int, ...],
    score: int,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], int, bool]:
    t_old = timers[g_i]
    was_scared = t_old > 0
    nt = t_old - 1 if was_scared else 0
    ns = score
    caught = False
    if new_g == pac_idx:
        if was_scared:
            ns += 200
            new_g = spawn_idxs[g_i]
            nt = 0
        else:
            caught = True
            ns -= 500

    n_g = len(g_idxs)
    if n_g == 2:
        if g_i == 0:
            return (new_g, g_idxs[1]), (nt, timers[1]), ns, caught
        return (g_idxs[0], new_g), (timers[0], nt), ns, caught
    if n_g == 1:
        return (new_g,), (nt,), ns, caught
    return (
        g_idxs[:g_i] + (new_g,) + g_idxs[g_i + 1 :],
        timers[:g_i] + (nt,) + timers[g_i + 1 :],
        ns,
        caught,
    )


def _minimax_search_core(
    geom: _MazeGeometry,
    spawn_idxs: Tuple[int, ...],
    pac_idx: int,
    g_idxs: Tuple[int, ...],
    timers: Tuple[int, ...],
    food_mask: int,
    food_cnt: int,
    cap_mask: int,
    cap_cnt: int,
    score: int,
    caught: bool,
    agent_index: int,
    depth_left: int,
    deadline: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[float, int]:
    pac_next_idxs = geom.pac_next_idxs
    ghost_next_idxs = geom.ghost_next_idxs
    food_rings = geom.food_rings
    dist_table = geom.dist_table
    active_pen = geom.active_pen_table
    scared_bonus = geom.scared_bonus_table
    n_ghosts = len(g_idxs)
    n_agents = 1 + n_ghosts
    full_scared = (SCARED_TIME,) * n_ghosts
    has_deadline = deadline is not None
    has_cancel = cancel_event is not None
    perf = time.perf_counter
    eval_fast = _eval_fast
    step_pac = _step_pac_prim
    step_ghost = _step_ghost_prim
    inf = math.inf
    nodes = 0

    def search(
        p_idx: int,
        gs: Tuple[int, ...],
        ts: Tuple[int, ...],
        fm: int,
        fc: int,
        cm: int,
        cc: int,
        sc: int,
        ct: bool,
        a_idx: int,
        d_left: int,
    ) -> float:
        nonlocal nodes
        nodes += 1
        if (nodes & 255) == 0:
            if has_cancel and cancel_event.is_set():  # type: ignore[union-attr]
                raise SearchCancelled(nodes)
            if has_deadline and perf() >= deadline:  # type: ignore[operator]
                raise SearchTimeout(nodes)

        if ct or fc == 0 or d_left == 0:
            return eval_fast(
                food_rings, dist_table, active_pen, scared_bonus,
                p_idx, gs, ts, fm, fc, cc, sc, ct,
            )

        next_agent = a_idx + 1
        if next_agent == n_agents:
            next_agent = 0
            next_depth = d_left - 1
        else:
            next_depth = d_left

        if a_idx == 0:
            v = -inf
            for npac in pac_next_idxs[p_idx]:
                p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2 = step_pac(
                    npac, gs, spawn_idxs, ts, full_scared, fm, fc, cm, cc, sc,
                )
                cv = search(p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2, next_agent, next_depth)
                if cv > v:
                    v = cv
            return v
        else:
            g_i = a_idx - 1
            v = inf
            if next_depth == 0:
                f_bonus = _food_bonus_fast(food_rings, p_idx, fm) if fm else 0.0
                for ng in ghost_next_idxs[gs[g_i]]:
                    nodes += 1
                    if (nodes & 255) == 0:
                        if has_cancel and cancel_event.is_set():  # type: ignore[union-attr]
                            raise SearchCancelled(nodes)
                        if has_deadline and perf() >= deadline:  # type: ignore[operator]
                            raise SearchTimeout(nodes)
                    g2, t2, s2, c2 = step_ghost(g_i, ng, p_idx, gs, spawn_idxs, ts, sc)
                    cv = eval_fast(
                        food_rings, dist_table, active_pen, scared_bonus,
                        p_idx, g2, t2, fm, fc, cc, s2, c2, f_bonus,
                    )
                    if cv < v:
                        v = cv
                return v
            for ng in ghost_next_idxs[gs[g_i]]:
                g2, t2, s2, c2 = step_ghost(g_i, ng, p_idx, gs, spawn_idxs, ts, sc)
                cv = search(p_idx, g2, t2, fm, fc, cm, cc, s2, c2, next_agent, next_depth)
                if cv < v:
                    v = cv
            return v

    val = search(pac_idx, g_idxs, timers, food_mask, food_cnt, cap_mask, cap_cnt, score, caught, agent_index, depth_left)
    return val, nodes


_KEY0 = itemgetter(0)


def _alphabeta_search_core(
    geom: _MazeGeometry,
    spawn_idxs: Tuple[int, ...],
    pac_idx: int,
    g_idxs: Tuple[int, ...],
    timers: Tuple[int, ...],
    food_mask: int,
    food_cnt: int,
    cap_mask: int,
    cap_cnt: int,
    score: int,
    caught: bool,
    agent_index: int,
    depth_left: int,
    alpha: float,
    beta: float,
    move_ordering: bool,
    deadline: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[float, int, int]:
    pac_next_idxs = geom.pac_next_idxs
    ghost_next_idxs = geom.ghost_next_idxs
    food_rings = geom.food_rings
    dist_table = geom.dist_table
    active_pen = geom.active_pen_table
    scared_bonus = geom.scared_bonus_table
    n_ghosts = len(g_idxs)
    n_agents = 1 + n_ghosts
    full_scared = (SCARED_TIME,) * n_ghosts
    has_deadline = deadline is not None
    has_cancel = cancel_event is not None
    perf = time.perf_counter
    eval_fast = _eval_fast
    step_pac = _step_pac_prim
    step_ghost = _step_ghost_prim
    key0 = _KEY0
    inf = math.inf
    nodes = 0
    cutoffs = 0

    if not move_ordering:
        def search_ab(
            p_idx: int,
            gs: Tuple[int, ...],
            ts: Tuple[int, ...],
            fm: int,
            fc: int,
            cm: int,
            cc: int,
            sc: int,
            ct: bool,
            a_idx: int,
            d_left: int,
            a: float,
            b: float,
        ) -> float:
            nonlocal nodes, cutoffs
            nodes += 1
            if (nodes & 255) == 0:
                if has_cancel and cancel_event.is_set():  # type: ignore[union-attr]
                    raise SearchCancelled(nodes, cutoffs)
                if has_deadline and perf() >= deadline:  # type: ignore[operator]
                    raise SearchTimeout(nodes, cutoffs)

            if ct or fc == 0 or d_left == 0:
                return eval_fast(
                    food_rings, dist_table, active_pen, scared_bonus,
                    p_idx, gs, ts, fm, fc, cc, sc, ct,
                )

            next_agent = a_idx + 1
            if next_agent == n_agents:
                next_agent = 0
                next_depth = d_left - 1
            else:
                next_depth = d_left

            if a_idx == 0:
                v = -inf
                for npac in pac_next_idxs[p_idx]:
                    p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2 = step_pac(
                        npac, gs, spawn_idxs, ts, full_scared, fm, fc, cm, cc, sc,
                    )
                    cv = search_ab(p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2, next_agent, next_depth, a, b)
                    if cv > v:
                        v = cv
                    if v >= b:
                        cutoffs += 1
                        return v
                    if v > a:
                        a = v
                return v
            else:
                g_i = a_idx - 1
                v = inf
                if next_depth == 0:
                    f_bonus = _food_bonus_fast(food_rings, p_idx, fm) if fm else 0.0
                    for ng in ghost_next_idxs[gs[g_i]]:
                        nodes += 1
                        if (nodes & 255) == 0:
                            if has_cancel and cancel_event.is_set():  # type: ignore[union-attr]
                                raise SearchCancelled(nodes, cutoffs)
                            if has_deadline and perf() >= deadline:  # type: ignore[operator]
                                raise SearchTimeout(nodes, cutoffs)
                        g2, t2, s2, c2 = step_ghost(g_i, ng, p_idx, gs, spawn_idxs, ts, sc)
                        cv = eval_fast(
                            food_rings, dist_table, active_pen, scared_bonus,
                            p_idx, g2, t2, fm, fc, cc, s2, c2, f_bonus,
                        )
                        if cv < v:
                            v = cv
                        if v <= a:
                            cutoffs += 1
                            return v
                        if v < b:
                            b = v
                    return v
                for ng in ghost_next_idxs[gs[g_i]]:
                    g2, t2, s2, c2 = step_ghost(g_i, ng, p_idx, gs, spawn_idxs, ts, sc)
                    cv = search_ab(p_idx, g2, t2, fm, fc, cm, cc, s2, c2, next_agent, next_depth, a, b)
                    if cv < v:
                        v = cv
                    if v <= a:
                        cutoffs += 1
                        return v
                    if v < b:
                        b = v
                return v
    else:
        def search_ab(
            p_idx: int,
            gs: Tuple[int, ...],
            ts: Tuple[int, ...],
            fm: int,
            fc: int,
            cm: int,
            cc: int,
            sc: int,
            ct: bool,
            a_idx: int,
            d_left: int,
            a: float,
            b: float,
        ) -> float:
            nonlocal nodes, cutoffs
            nodes += 1
            if (nodes & 255) == 0:
                if has_cancel and cancel_event.is_set():  # type: ignore[union-attr]
                    raise SearchCancelled(nodes, cutoffs)
                if has_deadline and perf() >= deadline:  # type: ignore[operator]
                    raise SearchTimeout(nodes, cutoffs)

            if ct or fc == 0 or d_left == 0:
                return eval_fast(
                    food_rings, dist_table, active_pen, scared_bonus,
                    p_idx, gs, ts, fm, fc, cc, sc, ct,
                )

            next_agent = a_idx + 1
            if next_agent == n_agents:
                next_agent = 0
                next_depth = d_left - 1
            else:
                next_depth = d_left

            if a_idx == 0:
                children = []
                for npac in pac_next_idxs[p_idx]:
                    p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2 = step_pac(
                        npac, gs, spawn_idxs, ts, full_scared, fm, fc, cm, cc, sc,
                    )
                    ev = eval_fast(
                        food_rings, dist_table, active_pen, scared_bonus,
                        p2, g2, t2, fm2, fc2, cc2, s2, c2,
                    )
                    children.append((ev, p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2))
                if len(children) > 1:
                    children.sort(key=key0, reverse=True)
                v = -inf
                for _, p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2 in children:
                    cv = search_ab(p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2, next_agent, next_depth, a, b)
                    if cv > v:
                        v = cv
                    if v >= b:
                        cutoffs += 1
                        return v
                    if v > a:
                        a = v
                return v
            else:
                g_i = a_idx - 1
                f_bonus = _food_bonus_fast(food_rings, p_idx, fm) if fm else 0.0
                g_moves = ghost_next_idxs[gs[g_i]]
                if next_depth == 0:
                    evs = []
                    for ng in g_moves:
                        g2, t2, s2, c2 = step_ghost(g_i, ng, p_idx, gs, spawn_idxs, ts, sc)
                        evs.append(
                            eval_fast(
                                food_rings, dist_table, active_pen, scared_bonus,
                                p_idx, g2, t2, fm, fc, cc, s2, c2, f_bonus,
                            )
                        )
                    if len(evs) > 1:
                        evs.sort()
                    v = inf
                    for cv in evs:
                        nodes += 1
                        if (nodes & 255) == 0:
                            if has_cancel and cancel_event.is_set():  # type: ignore[union-attr]
                                raise SearchCancelled(nodes, cutoffs)
                            if has_deadline and perf() >= deadline:  # type: ignore[operator]
                                raise SearchTimeout(nodes, cutoffs)
                        if cv < v:
                            v = cv
                        if v <= a:
                            cutoffs += 1
                            return v
                        if v < b:
                            b = v
                    return v

                children_g = []
                for ng in g_moves:
                    g2, t2, s2, c2 = step_ghost(g_i, ng, p_idx, gs, spawn_idxs, ts, sc)
                    ev = eval_fast(
                        food_rings, dist_table, active_pen, scared_bonus,
                        p_idx, g2, t2, fm, fc, cc, s2, c2, f_bonus,
                    )
                    children_g.append((ev, g2, t2, s2, c2))
                if len(children_g) > 1:
                    children_g.sort(key=key0)
                v = inf
                for _, g2, t2, s2, c2 in children_g:
                    cv = search_ab(p_idx, g2, t2, fm, fc, cm, cc, s2, c2, next_agent, next_depth, a, b)
                    if cv < v:
                        v = cv
                    if v <= a:
                        cutoffs += 1
                        return v
                    if v < b:
                        b = v
                return v

    val = search_ab(
        pac_idx, g_idxs, timers, food_mask, food_cnt, cap_mask, cap_cnt,
        score, caught, agent_index, depth_left, alpha, beta,
    )
    return val, nodes, cutoffs


# Top-level picklable worker entry points (Linux forkserver & Windows spawn safe)
def _minimax_subtree_worker(payload: Tuple[Any, ...]) -> Tuple[str, float, int]:
    (width, height, walls, spawn_idxs, pac_idx, g_idxs, timers,
     food_mask, food_cnt, cap_mask, cap_cnt, score, caught,
     agent_index, depth_left, remaining_sec) = payload
    geom = _get_geometry(width, height, walls)
    local_deadline = (time.perf_counter() + remaining_sec) if remaining_sec is not None else None
    try:
        val, nodes = _minimax_search_core(
            geom, spawn_idxs, pac_idx, g_idxs, timers,
            food_mask, food_cnt, cap_mask, cap_cnt, score, caught,
            agent_index, depth_left, local_deadline, None,
        )
        return ("OK", val, nodes)
    except SearchTimeout as exc:
        return ("TIMEOUT", 0.0, exc.nodes)


def _alphabeta_subtree_worker(payload: Tuple[Any, ...]) -> Tuple[str, float, int, int]:
    (width, height, walls, spawn_idxs, pac_idx, g_idxs, timers,
     food_mask, food_cnt, cap_mask, cap_cnt, score, caught,
     agent_index, depth_left, alpha, beta, move_ordering, remaining_sec) = payload
    geom = _get_geometry(width, height, walls)
    local_deadline = (time.perf_counter() + remaining_sec) if remaining_sec is not None else None
    try:
        val, nodes, cutoffs = _alphabeta_search_core(
            geom, spawn_idxs, pac_idx, g_idxs, timers,
            food_mask, food_cnt, cap_mask, cap_cnt, score, caught,
            agent_index, depth_left, alpha, beta, move_ordering, local_deadline, None,
        )
        return ("OK", val, nodes, cutoffs)
    except SearchTimeout as exc:
        return ("TIMEOUT", 0.0, exc.nodes, exc.cutoffs)


def _single_move_worker(payload: Tuple[Any, ...]) -> Tuple[str, str, float, int, int]:
    (agent_kind, depth, width, height, walls, spawn_idxs, ghost_spawns,
     pac_idx, g_idxs, timers, food_mask, food_cnt, cap_mask, cap_cnt,
     score, steps, caught, remaining_sec) = payload
    geom = _get_geometry(width, height, walls)
    st = GameState._fast(
        geom, pac_idx, g_idxs, spawn_idxs, ghost_spawns, timers,
        food_mask, food_cnt, cap_mask, cap_cnt, score, steps, caught,
    )
    local_deadline = (time.perf_counter() + remaining_sec) if remaining_sec is not None else None
    if agent_kind == "minimax":
        ag: Any = MinimaxAgent(depth=depth, workers=1)
    elif agent_kind == "alphabeta":
        ag = AlphaBetaAgent(depth=depth, move_ordering=False, workers=1)
    else:
        ag = AlphaBetaAgent(depth=depth, move_ordering=True, workers=1)
    try:
        act, val, nodes = ag.get_action(st, deadline=local_deadline)
        return ("OK", act, val, nodes, getattr(ag, "cutoffs", 0))
    except SearchTimeout:
        return ("TIMEOUT", "", 0.0, getattr(ag, "nodes_expanded", 0), getattr(ag, "cutoffs", 0))


def _wait_futures_interruptible(
    futs: List[Any],
    deadline: Optional[float],
    cancel_event: Optional[threading.Event],
) -> None:
    """Wait for all futures while honoring cancel_event and deadline cleanly."""
    pending = set(futs)
    while pending:
        if cancel_event is not None and cancel_event.is_set():
            for f in pending:
                f.cancel()
            still_running = [f for f in pending if not f.done()]
            if still_running:
                shutdown_process_pool(force_kill=True)
            raise SearchCancelled()
        if deadline is not None:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                # Give workers a brief grace window to return their own TIMEOUT tuple cleanly
                _, pending = futures_wait(pending, timeout=0.12)
                if pending:
                    for f in pending:
                        f.cancel()
                    raise SearchTimeout()
                break
            slice_t = min(0.06, rem)
        else:
            slice_t = 0.06
        _, pending = futures_wait(pending, timeout=slice_t, return_when=FIRST_COMPLETED)


def run_single_move_in_pool(
    agent_kind: str,
    depth: int,
    state: GameState,
    deadline: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
    max_workers: Optional[int] = None,
) -> Tuple[str, float, int, int]:
    """Execute one sequential move inside the shared worker pool (bypasses Python GIL)."""
    if cancel_event is not None and cancel_event.is_set():
        raise SearchCancelled()
    rem = (deadline - time.perf_counter()) if deadline is not None else None
    if rem is not None and rem <= 0.0:
        raise SearchTimeout()
    geom = state._geom
    payload = (
        agent_kind, depth, geom.width, geom.height, geom.walls,
        state._spawn_idxs, state.ghost_spawns, state._pac_idx, state._ghost_idxs,
        state.scared_timers, state._food_mask, state._food_count,
        state._cap_mask, state._cap_count, state.score, state.steps, state.caught, rem,
    )
    pool = get_process_pool(max_workers or CPU_COUNT)
    fut = pool.submit(_single_move_worker, payload)
    _wait_futures_interruptible([fut], deadline, cancel_event)
    status, act, val, nodes, cutoffs = fut.result()
    if status == "TIMEOUT":
        raise SearchTimeout(nodes, cutoffs)
    return act, val, nodes, cutoffs


class MinimaxAgent:
    """System A: Unpruned multi-agent depth-limited Minimax (1 MAX vs. k MIN ghosts)."""

    def __init__(self, depth: int = 2, workers: int = 1):
        self.depth = depth
        self.workers = max(1, int(workers))
        self.nodes_expanded = 0
        self.last_action_values: Dict[str, float] = {}

    def get_action(
        self,
        state: GameState,
        deadline: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[str, float, int]:
        self.nodes_expanded = 0
        self.last_action_values = {}
        geom = state._geom
        n_ghosts = len(state._ghost_idxs)
        n_agents = 1 + n_ghosts
        use_parallel = (
            self.workers > 1
            and CPU_COUNT > 1
            and ((n_ghosts >= 2 and self.depth >= 4) or (n_ghosts == 1 and self.depth >= 6))
        )
        if use_parallel:
            return self._get_action_parallel(state, deadline, cancel_event)

        pac_moves = geom.pac_moves
        spawn_idxs = state._spawn_idxs
        full_scared = (SCARED_TIME,) * n_ghosts
        has_deadline = deadline is not None
        has_cancel = cancel_event is not None
        perf = time.perf_counter
        step_pac = _step_pac_prim
        inf = math.inf

        root_moves = pac_moves[state._pac_idx]
        best_action = root_moves[0][0]
        best_val = -inf
        nodes = 0

        first_next_agent = 1 % n_agents
        first_depth = self.depth - 1 if first_next_agent == 0 else self.depth
        try:
            for action, npac in root_moves:
                if has_cancel and cancel_event.is_set():  # type: ignore[union-attr]
                    raise SearchCancelled(nodes)
                if has_deadline and perf() >= deadline:  # type: ignore[operator]
                    raise SearchTimeout(nodes)
                p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2 = step_pac(
                    npac, state._ghost_idxs, spawn_idxs, state.scared_timers, full_scared,
                    state._food_mask, state._food_count, state._cap_mask, state._cap_count, state.score,
                )
                try:
                    val, sub_nodes = _minimax_search_core(
                        geom, spawn_idxs, p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2,
                        first_next_agent, first_depth, deadline, cancel_event,
                    )
                    nodes += sub_nodes
                except SearchTimeout as exc:
                    nodes += exc.nodes
                    raise SearchTimeout(nodes) from None
                except SearchCancelled as exc:
                    nodes += exc.nodes
                    raise SearchCancelled(nodes) from None
                self.last_action_values[action] = val
                if val > best_val:
                    best_val = val
                    best_action = action
        finally:
            self.nodes_expanded = nodes

        return best_action, best_val, self.nodes_expanded

    def _get_action_parallel(
        self,
        state: GameState,
        deadline: Optional[float],
        cancel_event: Optional[threading.Event],
    ) -> Tuple[str, float, int]:
        """Split independent Ply-1/Ply-2 subtrees across CPU cores with bit-exact node count."""
        geom = state._geom
        spawn_idxs = state._spawn_idxs
        n_ghosts = len(state._ghost_idxs)
        n_agents = 1 + n_ghosts
        full_scared = (SCARED_TIME,) * n_ghosts
        root_moves = geom.pac_moves[state._pac_idx]
        ghost_next_idxs = geom.ghost_next_idxs
        split_ply2 = (n_ghosts == 2 and self.depth >= 5)

        pool = get_process_pool(self.workers)
        rem = (deadline - time.perf_counter()) if deadline is not None else None
        if rem is not None and rem <= 0.0:
            raise SearchTimeout(0)

        # Build independent subtree tasks while counting exact upper-level nodes
        nodes = 0
        root_direct_vals: Dict[int, float] = {}
        # Map: root_idx -> list of (g1_idx, direct_val_or_None, list_of_futures)
        g1_groups: Dict[int, List[Tuple[Optional[float], List[Any]]]] = {}
        all_futs: List[Any] = []

        for r_idx, (action, npac) in enumerate(root_moves):
            p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2 = _step_pac_prim(
                npac, state._ghost_idxs, spawn_idxs, state.scared_timers, full_scared,
                state._food_mask, state._food_count, state._cap_mask, state._cap_count, state.score,
            )
            nodes += 1  # Ghost 1 MIN node visit
            if c2 or fc2 == 0 or self.depth == 0:
                root_direct_vals[r_idx] = _eval_fast(
                    geom.food_rings, geom.dist_table, geom.active_pen_table, geom.scared_bonus_table,
                    p2, g2, t2, fm2, fc2, cc2, s2, c2,
                )
                continue

            next_after_g1 = 2 % n_agents
            depth_after_g1 = self.depth - 1 if next_after_g1 == 0 else self.depth
            groups: List[Tuple[Optional[float], List[Any]]] = []

            for ng1 in ghost_next_idxs[g2[0]]:
                g3, t3, s3, c3 = _step_ghost_prim(0, ng1, p2, g2, spawn_idxs, t2, s2)
                if split_ply2:
                    nodes += 1  # Ghost 2 MIN node visit
                    if c3 or fc2 == 0 or depth_after_g1 == 0:
                        ev = _eval_fast(
                            geom.food_rings, geom.dist_table, geom.active_pen_table, geom.scared_bonus_table,
                            p2, g3, t3, fm2, fc2, cc2, s3, c3,
                        )
                        groups.append((ev, []))
                    else:
                        g2_futs = []
                        for ng2 in ghost_next_idxs[g3[1]]:
                            g4, t4, s4, c4 = _step_ghost_prim(1, ng2, p2, g3, spawn_idxs, t3, s3)
                            payload = (
                                geom.width, geom.height, geom.walls, spawn_idxs,
                                p2, g4, t4, fm2, fc2, cm2, cc2, s4, c4,
                                0, self.depth - 1, rem,
                            )
                            fut = pool.submit(_minimax_subtree_worker, payload)
                            g2_futs.append(fut)
                            all_futs.append(fut)
                        groups.append((None, g2_futs))
                else:
                    payload = (
                        geom.width, geom.height, geom.walls, spawn_idxs,
                        p2, g3, t3, fm2, fc2, cm2, cc2, s3, c3,
                        next_after_g1, depth_after_g1, rem,
                    )
                    fut = pool.submit(_minimax_subtree_worker, payload)
                    groups.append((None, [fut]))
                    all_futs.append(fut)

            g1_groups[r_idx] = groups

        try:
            _wait_futures_interruptible(all_futs, deadline, cancel_event)
            timed_out = False
            fut_results: Dict[Any, float] = {}
            for fut in all_futs:
                st_code, val, sub_nodes = fut.result()
                nodes += sub_nodes
                if st_code == "TIMEOUT":
                    timed_out = True
                else:
                    fut_results[fut] = val
            if timed_out:
                raise SearchTimeout(nodes)
        except SearchTimeout:
            for fut in all_futs:
                if fut.done() and not fut.cancelled():
                    try:
                        _, _, sn = fut.result()
                        nodes += sn
                    except Exception:
                        pass
            self.nodes_expanded = nodes
            raise SearchTimeout(nodes) from None
        except SearchCancelled:
            self.nodes_expanded = nodes
            raise SearchCancelled(nodes) from None

        best_action = root_moves[0][0]
        best_val = -math.inf
        for r_idx, (action, _) in enumerate(root_moves):
            if r_idx in root_direct_vals:
                val = root_direct_vals[r_idx]
            else:
                val = math.inf
                for direct_ev, futs in g1_groups[r_idx]:
                    if direct_ev is not None:
                        gv = direct_ev
                    else:
                        gv = min(fut_results[f] for f in futs)
                    if gv < val:
                        val = gv
            self.last_action_values[action] = val
            if val > best_val:
                best_val = val
                best_action = action

        self.nodes_expanded = nodes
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
# 5. SYSTEM B: MULTI-AGENT ALPHA-BETA PRUNING AGENT (+ OPTIONAL YBWC MULTI-CORE)
# ----------------------------------------------------------------------------
class AlphaBetaAgent:
    """System B: Multi-agent depth-limited Minimax with Alpha-Beta Pruning."""

    def __init__(self, depth: int = 2, move_ordering: bool = False, workers: int = 1):
        self.depth = depth
        self.move_ordering = move_ordering
        self.workers = max(1, int(workers))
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
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[str, float, int]:
        if trace_log is not None:
            return self._get_action_traced(state, deadline, trace_log, trace_max_lines)

        self.nodes_expanded = 0
        self.cutoffs = 0
        geom = state._geom
        spawn_idxs = state._spawn_idxs
        n_ghosts = len(state._ghost_idxs)
        n_agents = 1 + n_ghosts
        full_scared = (SCARED_TIME,) * n_ghosts
        has_deadline = deadline is not None
        has_cancel = cancel_event is not None
        ordering = self.move_ordering
        perf = time.perf_counter
        eval_fast = _eval_fast
        step_pac = _step_pac_prim
        inf = math.inf

        root_moves = geom.pac_moves[state._pac_idx]
        best_action = root_moves[0][0]
        best_val = -inf
        alpha = -inf
        beta = inf
        nodes = 0
        cutoffs = 0

        first_next_agent = 1 % n_agents
        first_depth = self.depth - 1 if first_next_agent == 0 else self.depth

        root_children = []
        for action, npac in root_moves:
            p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2 = step_pac(
                npac, state._ghost_idxs, spawn_idxs, state.scared_timers, full_scared,
                state._food_mask, state._food_count, state._cap_mask, state._cap_count, state.score,
            )
            ev = (
                eval_fast(
                    geom.food_rings, geom.dist_table, geom.active_pen_table, geom.scared_bonus_table,
                    p2, g2, t2, fm2, fc2, cc2, s2, c2,
                )
                if ordering
                else 0.0
            )
            root_children.append((ev, action, p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2))
        if ordering and len(root_children) > 1:
            root_children.sort(key=_KEY0, reverse=True)

        use_ybwc = (
            self.workers > 1
            and CPU_COUNT > 1
            and len(root_children) > 2
            and ((n_ghosts >= 2 and self.depth >= 4) or (n_ghosts == 1 and self.depth >= 6))
        )

        if use_ybwc:
            # Young Brothers Wait Concept (YBWC):
            # 1) Search the first (best-ordered) root child first to establish a tight alpha.
            #    Since alpha = -inf on Root Child 0, no alpha cutoff is possible at its ghost
            #    plies; for deep trees (d >= 5 on 2-ghost or d >= 6 on 1-ghost), we also apply
            #    YBWC across Root Child 0's ghost replies after the PV leaf sets beta.
            try:
                if has_cancel and cancel_event.is_set():  # type: ignore[union-attr]
                    raise SearchCancelled(0, 0)
                if has_deadline and perf() >= deadline:  # type: ignore[operator]
                    raise SearchTimeout(0, 0)
                _, act0, p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2 = root_children[0]
                pool = get_process_pool(self.workers)

                deep_pv_split = (
                    (not c2)
                    and fc2 > 0
                    and ((n_ghosts == 2 and self.depth >= 5) or (n_ghosts == 1 and self.depth >= 6))
                )
                if deep_pv_split:
                    # Expand Ghost 1 (and Ghost 2 for 2-ghost) under Root Child 0 (alpha = -inf)
                    nodes += 1  # Ghost 1 MIN node
                    f_bonus0 = _food_bonus_fast(geom.food_rings, p2, fm2) if fm2 else 0.0
                    g1_list = []
                    for ng1 in geom.ghost_next_idxs[g2[0]]:
                        g3, t3, s3, c3 = _step_ghost_prim(0, ng1, p2, g2, spawn_idxs, t2, s2)
                        ev1 = (
                            eval_fast(
                                geom.food_rings, geom.dist_table, geom.active_pen_table,
                                geom.scared_bonus_table, p2, g3, t3, fm2, fc2, cc2, s3, c3, f_bonus0,
                            )
                            if ordering
                            else 0.0
                        )
                        g1_list.append((ev1, g3, t3, s3, c3))
                    if ordering and len(g1_list) > 1:
                        g1_list.sort(key=_KEY0)

                    pv_tasks: List[Tuple[int, Tuple[int, ...], Tuple[int, ...], int, bool, int, int]] = []
                    direct_pv_min = inf
                    if n_ghosts == 2:
                        for _, g3, t3, s3, c3 in g1_list:
                            nodes += 1  # Ghost 2 MIN node
                            if c3 or fc2 == 0:
                                ev_t = eval_fast(
                                    geom.food_rings, geom.dist_table, geom.active_pen_table,
                                    geom.scared_bonus_table, p2, g3, t3, fm2, fc2, cc2, s3, c3, f_bonus0,
                                )
                                if ev_t < direct_pv_min:
                                    direct_pv_min = ev_t
                                continue
                            g2_list = []
                            for ng2 in geom.ghost_next_idxs[g3[1]]:
                                g4, t4, s4, c4 = _step_ghost_prim(1, ng2, p2, g3, spawn_idxs, t3, s3)
                                ev2 = (
                                    eval_fast(
                                        geom.food_rings, geom.dist_table, geom.active_pen_table,
                                        geom.scared_bonus_table, p2, g4, t4, fm2, fc2, cc2, s4, c4, f_bonus0,
                                    )
                                    if ordering
                                    else 0.0
                                )
                                g2_list.append((ev2, g4, t4, s4, c4))
                            if ordering and len(g2_list) > 1:
                                g2_list.sort(key=_KEY0)
                            for _, g4, t4, s4, c4 in g2_list:
                                pv_tasks.append((p2, g4, t4, s4, c4, 0, self.depth - 1))
                    else:
                        for _, g3, t3, s3, c3 in g1_list:
                            pv_tasks.append((p2, g3, t3, s3, c3, 0, self.depth - 1))

                    val0 = direct_pv_min
                    pv_beta = direct_pv_min
                    if pv_tasks:
                        # Search PV branch 0 first to tighten beta
                        tp0 = pv_tasks[0]
                        v_first, nf, cf = _alphabeta_search_core(
                            geom, spawn_idxs, tp0[0], tp0[1], tp0[2], fm2, fc2, cm2, cc2,
                            tp0[3], tp0[4], tp0[5], tp0[6], -inf, pv_beta, ordering, deadline, cancel_event,
                        )
                        nodes += nf
                        cutoffs += cf
                        if v_first < val0:
                            val0 = v_first
                        if val0 < pv_beta:
                            pv_beta = val0

                        # Search remaining ghost-ply branches in parallel across all cores!
                        if len(pv_tasks) > 1:
                            rem = (deadline - perf()) if has_deadline else None
                            if rem is not None and rem <= 0.0:
                                raise SearchTimeout(nodes, cutoffs)
                            pv_futs = []
                            for tp in pv_tasks[1:]:
                                payload = (
                                    geom.width, geom.height, geom.walls, spawn_idxs,
                                    tp[0], tp[1], tp[2], fm2, fc2, cm2, cc2, tp[3], tp[4],
                                    tp[5], tp[6], -inf, pv_beta, ordering, rem,
                                )
                                pv_futs.append(pool.submit(_alphabeta_subtree_worker, payload))
                            _wait_futures_interruptible(pv_futs, deadline, cancel_event)
                            timed_out = False
                            for fut in pv_futs:
                                st_code, v_sub, n_sub, c_sub = fut.result()
                                nodes += n_sub
                                cutoffs += c_sub
                                if st_code == "TIMEOUT":
                                    timed_out = True
                                elif v_sub < val0:
                                    val0 = v_sub
                            if timed_out:
                                raise SearchTimeout(nodes, cutoffs)
                else:
                    val0, n0, c0 = _alphabeta_search_core(
                        geom, spawn_idxs, p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2,
                        first_next_agent, first_depth, alpha, beta, ordering, deadline, cancel_event,
                    )
                    nodes += n0
                    cutoffs += c0

                best_val = val0
                best_action = act0
                alpha = max(alpha, best_val)

                # 2) Search all remaining root siblings in parallel across worker processes.
                rem = (deadline - perf()) if has_deadline else None
                if rem is not None and rem <= 0.0:
                    raise SearchTimeout(nodes, cutoffs)
                sib_futs = []
                for _, act_i, p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2 in root_children[1:]:
                    payload = (
                        geom.width, geom.height, geom.walls, spawn_idxs,
                        p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2,
                        first_next_agent, first_depth, alpha, beta, ordering, rem,
                    )
                    sib_futs.append((act_i, pool.submit(_alphabeta_subtree_worker, payload)))

                futs_only = [f for _, f in sib_futs]
                _wait_futures_interruptible(futs_only, deadline, cancel_event)
                timed_out = False
                for act_i, fut in sib_futs:
                    st_code, val_i, n_i, c_i = fut.result()
                    nodes += n_i
                    cutoffs += c_i
                    if st_code == "TIMEOUT":
                        timed_out = True
                    elif val_i > best_val:
                        best_val = val_i
                        best_action = act_i
                if timed_out:
                    raise SearchTimeout(nodes, cutoffs)
            except SearchTimeout as exc:
                if exc.nodes > nodes:
                    nodes = exc.nodes
                if exc.cutoffs > cutoffs:
                    cutoffs = exc.cutoffs
                self.nodes_expanded = nodes
                self.cutoffs = cutoffs
                raise SearchTimeout(nodes, cutoffs) from None
            except SearchCancelled:
                self.nodes_expanded = nodes
                self.cutoffs = cutoffs
                raise SearchCancelled(nodes, cutoffs) from None
            finally:
                self.nodes_expanded = nodes
                self.cutoffs = cutoffs
            return best_action, best_val, self.nodes_expanded

        try:
            for _, action, p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2 in root_children:
                if has_cancel and cancel_event.is_set():  # type: ignore[union-attr]
                    raise SearchCancelled(nodes, cutoffs)
                if has_deadline and perf() >= deadline:  # type: ignore[operator]
                    raise SearchTimeout(nodes, cutoffs)
                try:
                    val, sn, sc = _alphabeta_search_core(
                        geom, spawn_idxs, p2, g2, t2, fm2, fc2, cm2, cc2, s2, c2,
                        first_next_agent, first_depth, alpha, beta, ordering, deadline, cancel_event,
                    )
                    nodes += sn
                    cutoffs += sc
                except SearchTimeout as exc:
                    nodes += exc.nodes
                    cutoffs += exc.cutoffs
                    raise SearchTimeout(nodes, cutoffs) from None
                except SearchCancelled as exc:
                    nodes += exc.nodes
                    cutoffs += exc.cutoffs
                    raise SearchCancelled(nodes, cutoffs) from None
                if val > best_val:
                    best_val = val
                    best_action = action
                if best_val > alpha:
                    alpha = best_val
        finally:
            self.nodes_expanded = nodes
            self.cutoffs = cutoffs

        return best_action, best_val, self.nodes_expanded

    def _get_action_traced(
        self,
        state: GameState,
        deadline: Optional[float],
        trace_log: List[str],
        trace_max_lines: int,
    ) -> Tuple[str, float, int]:
        self.nodes_expanded = 0
        self.cutoffs = 0
        alpha = -math.inf
        beta = math.inf
        best_action = state.legal_actions(0)[0]
        best_val = -math.inf

        trace_log.append(f"ROOT MAX (Pac-Man at {state.pacman}) | start alpha=-inf, beta=+inf, depth={self.depth}")

        for action, succ in self._ordered_actions(state, 0):
            if deadline and time.perf_counter() >= deadline:
                raise SearchTimeout()
            if len(trace_log) < trace_max_lines:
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
            if len(trace_log) < trace_max_lines:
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

        if agent_index == 0:
            v = -math.inf
            children = self._ordered_actions(state, 0)
            for idx, (act, succ) in enumerate(children):
                v = max(v, self._value(succ, next_agent, next_depth, alpha, beta, deadline, trace_log, trace_max_lines, indent + 1))
                if v >= beta:
                    self.cutoffs += 1
                    if trace_log is not None and len(trace_log) < trace_max_lines:
                        skipped = len(children) - idx - 1
                        trace_log.append(f"{'  ' * indent}[BETA CUTOFF at MAX] after {act}: v={v:.1f} >= beta={beta:.1f} (pruned {skipped} sibling(s))")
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
                        trace_log.append(f"{'  ' * indent}[ALPHA CUTOFF at Ghost {agent_index} MIN] after {act}: v={v:.1f} <= alpha={alpha:.1f} (pruned {skipped} sibling(s))")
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
        try:
            choice = input("Select an option (0-8): ").strip()
        except (KeyboardInterrupt, EOFError):
            shutdown_process_pool(wait=True)
            print("\nGoodbye!")
            break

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
    try:
        main()
    except KeyboardInterrupt:
        shutdown_process_pool(wait=True)
        print("\nStopped cleanly. Goodbye!")
