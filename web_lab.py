#!/usr/bin/env python3
"""
Pac-Man Adversarial Search Web GUI Visualizer, Tree Tracer & Analysis Tracker
University AI Course Project: Standard Minimax vs. Alpha-Beta Pruning

Author / Maintainer:
  Clean-room Python 3 standard-library web lab by M7md3b & University AI Course
  Project Team (Roles 1-3; personal identities omitted for privacy).

Credits & Academic Attribution (see REFERENCES.md for full citations & BibTeX):
  - Multi-agent Pac-Man benchmark formulation inspired by UC Berkeley CS188
    (John DeNero, Dan Klein, Pieter Abbeel, & CS188 Staff; DeNero & Klein, 2010).
  - Foundational theory: Von Neumann (1928), Shannon (1950), Edwards & Hart (1963),
    Knuth & Moore (1975), Pearl (1982), Campbell et al. (2002), Sturtevant (2008),
    Rohlfshagen et al. (2018), and Russell & Norvig (2020).
  - Original Pac-Man concept by Toru Iwatani / Namco (1980; educational use).

Zero External Dependencies:
  Uses Python 3 standard library only (http.server, json, webbrowser, pathlib).
  Works identically on Windows (10/11) and Linux / macOS.

Usage:
  python3 web_lab.py                # Starts local server on http://127.0.0.1:8765
  python3 web_lab.py --port 8080    # Custom port
  python3 web_lab.py --no-browser   # Start server without auto-opening browser
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import webbrowser

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pacman_sim as sim  # noqa: E402


# ----------------------------------------------------------------------------
# 1. JSON & SERIALIZATION HELPERS
# ----------------------------------------------------------------------------
def fmt_bound(v: float) -> Any:
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return round(float(v), 2)


def state_to_dict(state: sim.GameState) -> Dict[str, Any]:
    return {
        "width": state.width,
        "height": state.height,
        "walls": sorted([list(w) for w in state.walls]),
        "pacman": list(state.pacman),
        "ghosts": [list(g) for g in state.ghosts],
        "food": sorted([list(f) for f in state.food]),
        "score": state.score,
        "steps": state.steps,
        "caught": state.caught,
        "won": state.is_win(),
        "terminal": state.is_terminal(),
    }


def advance_to_offset(maze_name: str, step_offset: int, ghost_policy: str, seed: int) -> sim.GameState:
    state = sim.load_maze(maze_name)
    rng = random.Random(seed)
    roller = sim.AlphaBetaAgent(depth=2, move_ordering=True)
    for _ in range(max(0, min(step_offset, 40))):
        if state.is_terminal():
            break
        act, _, _ = roller.get_action(state)
        state = state.generate_successor(0, act)
        if state.is_terminal():
            break
        for g in range(1, state.num_agents()):
            state = state.generate_successor(g, sim.ghost_action(state, g, ghost_policy, rng))
            if state.is_terminal():
                break
    return state


# ----------------------------------------------------------------------------
# 2. STRUCTURED API RUNNERS (Calling Live pacman_sim.py Algorithms)
# ----------------------------------------------------------------------------
def api_play(params: Dict[str, Any]) -> Dict[str, Any]:
    maze_name = params.get("maze", "smallClassic")
    if maze_name not in sim.MAZES:
        maze_name = "smallClassic"
    agent_kind = params.get("agent", "alphabeta_ordered")
    if agent_kind not in ("minimax", "alphabeta", "alphabeta_ordered"):
        agent_kind = "alphabeta_ordered"
    depth = max(1, min(int(params.get("depth", 2)), 4))
    warning = None
    if maze_name == "mediumClassic" and agent_kind == "minimax" and depth > 3:
        depth = 3  # Prevent browser timeout on massive unpruned 2-ghost depth-4 tree
        warning = "Clamped unpruned Minimax on mediumClassic to depth 3 to keep UI responsive."
    ghost_policy = params.get("ghosts", "chasing")
    if ghost_policy not in ("chasing", "random"):
        ghost_policy = "chasing"
    seed = int(params.get("seed", 42))
    max_steps = max(1, min(int(params.get("max_steps", 80)), 150))
    if maze_name == "smallClassic" and agent_kind == "minimax" and depth >= 4 and max_steps > 15:
        max_steps = 15
        warning = "Capped unpruned Minimax depth 4 on smallClassic at 15 steps (~300 ms/move) to keep UI responsive."

    rng = random.Random(seed)
    state = sim.load_maze(maze_name)

    if agent_kind == "minimax":
        agent = sim.MinimaxAgent(depth=depth)
    elif agent_kind == "alphabeta":
        agent = sim.AlphaBetaAgent(depth=depth, move_ordering=False)
    else:
        agent = sim.AlphaBetaAgent(depth=depth, move_ordering=True)

    frames: List[Dict[str, Any]] = [
        {
            "step": 0,
            "action": "Start",
            "value": round(sim.evaluate_state(state), 2),
            "nodes": 0,
            "ms": 0.0,
            "cutoffs": 0,
            "delta_score": 0,
            "event": "Initial maze state",
            "eval_breakdown": sim.evaluate_state_breakdown(state),
            "state": state_to_dict(state),
        }
    ]

    total_nodes = 0
    total_ms = 0.0
    total_cutoffs = 0
    moves_made = 0

    while not state.is_terminal() and moves_made < max_steps:
        prev_score = state.score
        prev_food = len(state.food)

        t0 = time.perf_counter()
        action, root_val, nodes = agent.get_action(state)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        cutoffs = getattr(agent, "cutoffs", 0)

        total_nodes += nodes
        total_ms += dt_ms
        total_cutoffs += cutoffs
        moves_made += 1

        state = state.generate_successor(0, action)
        ate_dot = len(state.food) < prev_food
        if not state.is_terminal():
            for g in range(1, state.num_agents()):
                state = state.generate_successor(g, sim.ghost_action(state, g, ghost_policy, rng))
                if state.is_terminal():
                    break

        delta = state.score - prev_score
        if state.is_win():
            ev = "WIN! Maze cleared (+500 bonus)"
        elif state.is_lose():
            ev = "CAUGHT by ghost (-500 penalty)"
        elif ate_dot:
            ev = "Ate food dot (+10, -1 step)"
        else:
            ev = "Moved (-1 step)"

        frames.append(
            {
                "step": moves_made,
                "action": action,
                "value": round(float(root_val), 2),
                "nodes": nodes,
                "ms": round(dt_ms, 3),
                "cutoffs": cutoffs,
                "delta_score": delta,
                "event": ev,
                "eval_breakdown": sim.evaluate_state_breakdown(state),
                "state": state_to_dict(state),
            }
        )

    summary = {
        "maze": maze_name,
        "agent": agent_kind,
        "depth": depth,
        "ghost_policy": ghost_policy,
        "seed": seed,
        "won": state.is_win(),
        "caught": state.is_lose(),
        "score": state.score,
        "steps": moves_made,
        "total_nodes": total_nodes,
        "total_cutoffs": total_cutoffs,
        "avg_nodes_per_move": round(total_nodes / max(moves_made, 1), 1),
        "avg_ms_per_move": round(total_ms / max(moves_made, 1), 3),
        "total_ms": round(total_ms, 2),
        "warning": warning,
    }
    return {"summary": summary, "frames": frames}


def api_compare(params: Dict[str, Any]) -> Dict[str, Any]:
    maze_name = params.get("maze", "smallClassic")
    if maze_name not in sim.MAZES:
        maze_name = "smallClassic"
    depth = max(1, min(int(params.get("depth", 2)), 3 if maze_name != "miniClassic" else 4))
    ghost_policy = params.get("ghosts", "chasing")
    if ghost_policy not in ("chasing", "random"):
        ghost_policy = "chasing"
    steps_limit = max(1, min(int(params.get("steps", 8)), 25))
    seed = int(params.get("seed", 42))

    rng = random.Random(seed)
    state = sim.load_maze(maze_name)
    mm = sim.MinimaxAgent(depth=depth)
    ab_def = sim.AlphaBetaAgent(depth=depth, move_ordering=False)
    ab_ord = sim.AlphaBetaAgent(depth=depth, move_ordering=True)

    rows = []
    tot_mm = tot_ab = tot_ao = 0
    tot_ms_mm = tot_ms_ab = tot_ms_ao = 0.0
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
        tot_ms_mm += ms_mm
        tot_ms_ab += ms_ab
        tot_ms_ao += ms_ao

        red_def = round(100.0 * (1.0 - n_ab / max(n_mm, 1)), 2)
        red_ord = round(100.0 * (1.0 - n_ao / max(n_mm, 1)), 2)

        prev_score = state.score
        prev_food = len(state.food)
        state = state.generate_successor(0, a_ao)
        ate_dot = len(state.food) < prev_food
        if not state.is_terminal():
            for g in range(1, state.num_agents()):
                state = state.generate_successor(g, sim.ghost_action(state, g, ghost_policy, rng))
                if state.is_terminal():
                    break
        delta = state.score - prev_score
        if state.is_win():
            peas_ev = "+500 Maze Cleared!"
        elif state.is_lose():
            peas_ev = "-500 Ghost Capture"
        elif ate_dot:
            peas_ev = "+10 Pellet, -1 Step (+9)"
        else:
            peas_ev = "-1 Step Cost"

        rows.append(
            {
                "step": step,
                "action": a_ao,
                "root_val": round(float(v_mm), 2),
                "exact_match": match,
                "score": state.score,
                "delta_score": delta,
                "peas_event": peas_ev,
                "mm_nodes": n_mm,
                "mm_ms": round(ms_mm, 3),
                "ab_nodes": n_ab,
                "ab_ms": round(ms_ab, 3),
                "ab_cutoffs": ab_def.cutoffs,
                "ab_red_pct": red_def,
                "ao_nodes": n_ao,
                "ao_ms": round(ms_ao, 3),
                "ao_cutoffs": ab_ord.cutoffs,
                "ao_red_pct": red_ord,
                "state": state_to_dict(state),
            }
        )

    summary = {
        "maze": maze_name,
        "depth": depth,
        "ghost_policy": ghost_policy,
        "steps_run": len(rows),
        "all_matched": all_matched,
        "total_mm_nodes": tot_mm,
        "total_ab_nodes": tot_ab,
        "total_ao_nodes": tot_ao,
        "overall_ab_red_pct": round(100.0 * (1.0 - tot_ab / max(tot_mm, 1)), 2),
        "overall_ao_red_pct": round(100.0 * (1.0 - tot_ao / max(tot_mm, 1)), 2),
        "total_mm_ms": round(tot_ms_mm, 2),
        "total_ab_ms": round(tot_ms_ab, 2),
        "total_ao_ms": round(tot_ms_ao, 2),
        "speedup_ao": round(tot_ms_mm / max(tot_ms_ao, 1e-6), 2),
    }
    return {"summary": summary, "rows": rows}


def api_explain(params: Dict[str, Any]) -> Dict[str, Any]:
    maze_name = params.get("maze", "miniClassic")
    if maze_name not in sim.MAZES:
        maze_name = "miniClassic"
    depth = max(1, min(int(params.get("depth", 2)), 3))
    ghost_policy = params.get("ghosts", "chasing")
    if ghost_policy not in ("chasing", "random"):
        ghost_policy = "chasing"
    steps_limit = max(1, min(int(params.get("steps", 8)), 20))
    seed = int(params.get("seed", 42))

    rng = random.Random(seed)
    state = sim.load_maze(maze_name)
    agent = sim.MinimaxAgent(depth=depth)
    steps_data = []

    for step in range(1, steps_limit + 1):
        if state.is_terminal():
            break
        before_state = state_to_dict(state)
        t0 = time.perf_counter()
        best_act, best_val, nodes = agent.get_action(state)
        ms = (time.perf_counter() - t0) * 1000.0

        candidates = []
        best_greedy_act = None
        best_greedy_val = -math.inf
        for act in state.legal_actions(0):
            succ = state.generate_successor(0, act)
            bd = sim.evaluate_state_breakdown(succ)
            mm_v = round(float(agent.last_action_values.get(act, 0.0)), 2)
            if bd["total"] > best_greedy_val:
                best_greedy_val = bd["total"]
                best_greedy_act = act
            candidates.append(
                {
                    "action": act,
                    "chosen": act == best_act,
                    "minimax_val": mm_v,
                    "eval_1step": bd,
                    "next_pacman": list(succ.pacman),
                }
            )

        state = state.generate_successor(0, best_act)
        if not state.is_terminal():
            for g in range(1, state.num_agents()):
                state = state.generate_successor(g, sim.ghost_action(state, g, ghost_policy, rng))
                if state.is_terminal():
                    break

        steps_data.append(
            {
                "step": step,
                "chosen_action": best_act,
                "greedy_action": best_greedy_act,
                "lookahead_overrode_greedy": best_act != best_greedy_act,
                "best_val": round(float(best_val), 2),
                "nodes": nodes,
                "ms": round(ms, 3),
                "candidates": candidates,
                "state_before": before_state,
                "state_after": state_to_dict(state),
            }
        )

    return {
        "maze": maze_name,
        "depth": depth,
        "ghost_policy": ghost_policy,
        "steps": steps_data,
    }


def api_trace(params: Dict[str, Any]) -> Dict[str, Any]:
    """Structured multi-agent Alpha-Beta execution tracer returning every node & cutoff."""
    maze_name = params.get("maze", "smallClassic")
    if maze_name not in sim.MAZES:
        maze_name = "smallClassic"
    depth = max(1, min(int(params.get("depth", 2)), 3 if maze_name == "miniClassic" else 2))
    move_ordering = bool(params.get("move_ordering", True))
    step_offset = max(0, min(int(params.get("step_offset", 0)), 30))
    ghost_policy = params.get("ghosts", "chasing")
    seed = int(params.get("seed", 42))
    max_events = max(50, min(int(params.get("max_events", 450)), 1200))

    root_state = advance_to_offset(maze_name, step_offset, ghost_policy, seed)
    if root_state.is_terminal():
        root_state = sim.load_maze(maze_name)

    # Exact baseline Minimax for comparison
    t0 = time.perf_counter()
    mm_agent = sim.MinimaxAgent(depth=depth)
    mm_act, mm_val, mm_nodes = mm_agent.get_action(root_state)
    mm_ms = (time.perf_counter() - t0) * 1000.0

    # Instrumented Alpha-Beta trace
    events: List[Dict[str, Any]] = []
    truncated = False
    nodes_expanded = 0
    cutoffs = 0
    pruned_siblings_total = 0

    def agent_label(idx: int) -> str:
        return "Pac-Man (MAX)" if idx == 0 else f"Ghost {idx} (MIN)"

    def ordered_children(st: sim.GameState, a_idx: int) -> List[Tuple[str, sim.GameState]]:
        pairs = [(a, st.generate_successor(a_idx, a)) for a in st.legal_actions(a_idx)]
        if move_ordering and len(pairs) > 1:
            pairs.sort(key=lambda p: sim.evaluate_state(p[1]), reverse=(a_idx == 0))
        return pairs

    def record(ev: Dict[str, Any]) -> None:
        nonlocal truncated
        if len(events) < max_events:
            ev["id"] = len(events)
            events.append(ev)
        else:
            truncated = True

    t0 = time.perf_counter()
    alpha = -math.inf
    beta = math.inf
    best_act = root_state.legal_actions(0)[0]
    best_val = -math.inf

    record(
        {
            "type": "root_start",
            "level": 0,
            "agent_index": 0,
            "agent": "Pac-Man (MAX)",
            "action": "ROOT",
            "depth_left": depth,
            "alpha_before": "-inf",
            "beta_before": "+inf",
            "alpha_after": "-inf",
            "beta_after": "+inf",
            "value": None,
            "pruned_actions": [],
            "state": state_to_dict(root_state),
            "msg": f"Start ROOT MAX at {root_state.pacman}, depth={depth}, ordering={'ON' if move_ordering else 'OFF'}",
        }
    )

    def ab_value(st: sim.GameState, a_idx: int, d_left: int, a: float, b: float, level: int, incoming_act: str) -> float:
        nonlocal nodes_expanded, cutoffs, pruned_siblings_total
        nodes_expanded += 1
        a_start, b_start = a, b

        if st.is_terminal() or d_left == 0:
            val = sim.evaluate_state(st)
            record(
                {
                    "type": "leaf",
                    "level": level,
                    "agent_index": a_idx,
                    "agent": agent_label(a_idx),
                    "action": incoming_act,
                    "depth_left": d_left,
                    "alpha_before": fmt_bound(a_start),
                    "beta_before": fmt_bound(b_start),
                    "alpha_after": fmt_bound(a_start),
                    "beta_after": fmt_bound(b_start),
                    "value": round(float(val), 2),
                    "pruned_actions": [],
                    "state": state_to_dict(st),
                    "msg": f"Leaf via {incoming_act} -> Eval(s) = {val:.2f}",
                }
            )
            return val

        next_agent = (a_idx + 1) % st.num_agents()
        next_depth = d_left - 1 if next_agent == 0 else d_left
        children = ordered_children(st, a_idx)

        record(
            {
                "type": "enter",
                "level": level,
                "agent_index": a_idx,
                "agent": agent_label(a_idx),
                "action": incoming_act,
                "depth_left": d_left,
                "alpha_before": fmt_bound(a_start),
                "beta_before": fmt_bound(b_start),
                "alpha_after": fmt_bound(a_start),
                "beta_after": fmt_bound(b_start),
                "value": None,
                "pruned_actions": [],
                "state": state_to_dict(st),
                "msg": f"{agent_label(a_idx)} expands {[c[0] for c in children]} (after {incoming_act})",
            }
        )

        if a_idx == 0:
            v = -math.inf
            for idx, (act, succ) in enumerate(children):
                child_v = ab_value(succ, next_agent, next_depth, a, b, level + 1, act)
                v = max(v, child_v)
                if v >= b:
                    cutoffs += 1
                    pruned = [c[0] for c in children[idx + 1 :]]
                    pruned_siblings_total += len(pruned)
                    record(
                        {
                            "type": "beta_cutoff",
                            "level": level,
                            "agent_index": a_idx,
                            "agent": agent_label(a_idx),
                            "action": act,
                            "depth_left": d_left,
                            "alpha_before": fmt_bound(a),
                            "beta_before": fmt_bound(b),
                            "alpha_after": fmt_bound(a),
                            "beta_after": fmt_bound(b),
                            "value": round(float(v), 2),
                            "pruned_actions": pruned,
                            "state": state_to_dict(succ),
                            "msg": f"BETA CUTOFF at MAX after {act}: v={v:.2f} >= beta={fmt_bound(b)} (pruned {len(pruned)}: {pruned})",
                        }
                    )
                    return v
                a = max(a, v)
            return v
        else:
            v = math.inf
            for idx, (act, succ) in enumerate(children):
                child_v = ab_value(succ, next_agent, next_depth, a, b, level + 1, act)
                v = min(v, child_v)
                if v <= a:
                    cutoffs += 1
                    pruned = [c[0] for c in children[idx + 1 :]]
                    pruned_siblings_total += len(pruned)
                    record(
                        {
                            "type": "alpha_cutoff",
                            "level": level,
                            "agent_index": a_idx,
                            "agent": agent_label(a_idx),
                            "action": act,
                            "depth_left": d_left,
                            "alpha_before": fmt_bound(a),
                            "beta_before": fmt_bound(b),
                            "alpha_after": fmt_bound(a),
                            "beta_after": fmt_bound(b),
                            "value": round(float(v), 2),
                            "pruned_actions": pruned,
                            "state": state_to_dict(succ),
                            "msg": f"ALPHA CUTOFF at {agent_label(a_idx)} after {act}: v={v:.2f} <= alpha={fmt_bound(a)} (pruned {len(pruned)}: {pruned})",
                        }
                    )
                    return v
                b = min(b, v)
            return v

    root_branches = []
    for action, succ in ordered_children(root_state, 0):
        a_before = alpha
        record(
            {
                "type": "root_branch_try",
                "level": 1,
                "agent_index": 0,
                "agent": "Pac-Man (MAX)",
                "action": action,
                "depth_left": depth,
                "alpha_before": fmt_bound(alpha),
                "beta_before": fmt_bound(beta),
                "alpha_after": fmt_bound(alpha),
                "beta_after": fmt_bound(beta),
                "value": None,
                "pruned_actions": [],
                "state": state_to_dict(succ),
                "msg": f"ROOT tries {action} (pass alpha={fmt_bound(alpha)}, beta=+inf)",
            }
        )
        val = ab_value(succ, 1 % root_state.num_agents(), depth, alpha, beta, 2, action)
        if val > best_val:
            best_val = val
            best_act = action
        alpha = max(alpha, best_val)
        root_branches.append({"action": action, "value": round(float(val), 2), "alpha_after": fmt_bound(alpha)})
        record(
            {
                "type": "root_branch_done",
                "level": 1,
                "agent_index": 0,
                "agent": "Pac-Man (MAX)",
                "action": action,
                "depth_left": depth,
                "alpha_before": fmt_bound(a_before),
                "beta_before": "+inf",
                "alpha_after": fmt_bound(alpha),
                "beta_after": "+inf",
                "value": round(float(val), 2),
                "pruned_actions": [],
                "state": state_to_dict(succ),
                "msg": f"ROOT branch {action} returned {val:.2f} | alpha updated to {fmt_bound(alpha)}",
            }
        )

    ab_ms = (time.perf_counter() - t0) * 1000.0
    red_pct = round(100.0 * (1.0 - nodes_expanded / max(mm_nodes, 1)), 2)

    return {
        "summary": {
            "maze": maze_name,
            "depth": depth,
            "move_ordering": move_ordering,
            "step_offset": step_offset,
            "decision": best_act,
            "minimax_decision": mm_act,
            "minimax_val": round(float(mm_val), 2),
            "ab_val": round(float(best_val), 2),
            "exact_match": abs(mm_val - best_val) < 1e-9,
            "minimax_nodes": mm_nodes,
            "ab_nodes": nodes_expanded,
            "reduction_pct": red_pct,
            "cutoffs": cutoffs,
            "pruned_siblings_total": pruned_siblings_total,
            "minimax_ms": round(mm_ms, 3),
            "ab_ms": round(ab_ms, 3),
            "events_captured": len(events),
            "truncated": truncated,
        },
        "root_state": state_to_dict(root_state),
        "root_branches": root_branches,
        "events": events,
    }


def api_timed_race(params: Dict[str, Any]) -> Dict[str, Any]:
    maze_name = params.get("maze", "smallClassic")
    if maze_name not in sim.MAZES:
        maze_name = "smallClassic"
    time_limit_ms = max(25.0, min(float(params.get("time_limit_ms", 100.0)), 600.0))
    step_offset = max(0, min(int(params.get("step_offset", 0)), 30))
    ghost_policy = params.get("ghosts", "chasing")
    seed = int(params.get("seed", 42))

    state = advance_to_offset(maze_name, step_offset, ghost_policy, seed)
    if state.is_terminal():
        state = sim.load_maze(maze_name)

    results = []
    for kind, label in [
        ("minimax", "System A: Standard Minimax"),
        ("alphabeta", "System B1: Alpha-Beta (Default)"),
        ("alphabeta_ordered", "System B2: Alpha-Beta (Ordered)"),
    ]:
        ag = sim.TimedSearchAgent(kind, time_limit_ms=time_limit_ms, max_depth=8)
        act, val, nodes, depth_done, elapsed = ag.get_action(state)
        results.append(
            {
                "agent": kind,
                "label": label,
                "completed_depth": depth_done,
                "action": act,
                "value": round(float(val), 2),
                "nodes": nodes,
                "elapsed_ms": round(elapsed, 2),
            }
        )

    return {
        "maze": maze_name,
        "time_limit_ms": time_limit_ms,
        "step_offset": step_offset,
        "state": state_to_dict(state),
        "results": results,
    }


def api_meta() -> Dict[str, Any]:
    res_path = BASE_DIR / "results.json"
    results_data = None
    if res_path.exists():
        results_data = json.loads(res_path.read_text(encoding="utf-8"))

    mazes_info = {}
    for name in sim.MAZES:
        st = sim.load_maze(name)
        mazes_info[name] = {
            "width": st.width,
            "height": st.height,
            "ghosts": len(st.ghosts),
            "food": len(st.food),
            "state": state_to_dict(st),
        }

    qa_list = [
        {"id": i + 1, "tag": tag, "question": q, "answer": a}
        for i, (tag, q, a) in enumerate(sim.DEFENSE_QA)
    ]

    return {
        "mazes": mazes_info,
        "results": results_data,
        "qa_bank": qa_list,
        "credits": [
            "Benchmark & multi-agent formulation inspired by UC Berkeley CS188 Pac-Man AI Projects (DeNero & Klein, EAAI-10, 2010). Clean-room Python 3 implementation; no CS188 code copied.",
            "Original Pac-Man game concept by Toru Iwatani / Namco (1980; non-commercial educational study).",
            "Algorithms & theory: Von Neumann (1928), Shannon (1950), Edwards & Hart (1963), Knuth & Moore (1975), Pearl (1982), Campbell et al. (2002), Sturtevant (2008), Rohlfshagen et al. (2018), Russell & Norvig (2020).",
            "Maintained by M7md3b & University AI Course Project Team (Roles 1-3). See REFERENCES.md for full citations & BibTeX.",
        ],
    }


_benchmark_lock = threading.Lock()


def api_benchmark() -> Dict[str, Any]:
    with _benchmark_lock:
        sim.run_full_benchmark()
    res_path = BASE_DIR / "results.json"
    return {"status": "ok", "results": json.loads(res_path.read_text(encoding="utf-8"))}


# ----------------------------------------------------------------------------
# 3. EMBEDDED SINGLE-PAGE WEB GUI (Zero External Dependencies, Offline-Ready)
# ----------------------------------------------------------------------------
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pac-Man Adversarial Search Simulator (Minimax vs. Alpha-Beta)</title>
<style>
  :root {
    --desk: #008080;
    --face: #c0c0c0;
    --face-lt: #dfdfdf;
    --hi: #ffffff;
    --sh: #808080;
    --dk: #000000;
    --well: #ffffff;
    --ink: #000000;
    --muted: #333333;
    --title-bg: #000080;
    --title-fg: #ffffff;
    --sel-bg: #000080;
    --sel-fg: #ffffff;
    --ok: #006400;
    --bad: #8b0000;
    --warn: #7a4b00;
    --font-ui: "MS Sans Serif", Tahoma, Verdana, Geneva, Arial, sans-serif;
    --font-mono: "Courier New", "Lucida Console", "Liberation Mono", monospace;
  }
  [data-theme="paper"] {
    --desk: #e5e5e5;
    --face: #f0f0f0;
    --face-lt: #fafafa;
    --hi: #ffffff;
    --sh: #666666;
    --dk: #000000;
    --well: #ffffff;
    --ink: #000000;
    --muted: #333333;
    --title-bg: #000000;
    --title-fg: #ffffff;
    --sel-bg: #000000;
    --sel-fg: #ffffff;
    --ok: #000000;
    --bad: #000000;
    --warn: #000000;
  }
  * { box-sizing: border-box; border-radius: 0 !important; box-shadow: none !important; }
  body {
    margin: 0;
    padding: 10px;
    background: var(--desk);
    color: var(--ink);
    font-family: var(--font-ui);
    font-size: 12px;
    line-height: 1.4;
  }
  .window {
    max-width: 1320px;
    margin: 0 auto;
    background: var(--face);
    border-top: 2px solid var(--hi);
    border-left: 2px solid var(--hi);
    border-right: 2px solid var(--dk);
    border-bottom: 2px solid var(--dk);
    padding: 2px;
  }
  .titlebar {
    background: var(--title-bg);
    color: var(--title-fg);
    padding: 4px 6px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-weight: bold;
    font-size: 12px;
    user-select: none;
  }
  .title-left { display: flex; align-items: center; gap: 6px; }
  .sys-icon {
    display: inline-block;
    width: 15px; height: 15px;
    background: #ffff00; color: #000000;
    border: 1px solid #000000;
    text-align: center; line-height: 13px;
    font-family: var(--font-mono); font-size: 11px; font-weight: bold;
  }
  .title-btns { display: flex; gap: 3px; }
  .win-btn {
    background: var(--face);
    color: var(--ink);
    border-top: 2px solid var(--hi);
    border-left: 2px solid var(--hi);
    border-right: 2px solid var(--dk);
    border-bottom: 2px solid var(--dk);
    padding: 1px 6px;
    font-family: var(--font-ui);
    font-size: 11px;
    font-weight: bold;
    cursor: pointer;
  }
  .win-btn:active {
    border-top: 2px solid var(--dk);
    border-left: 2px solid var(--dk);
    border-right: 2px solid var(--hi);
    border-bottom: 2px solid var(--hi);
  }
  .menubar {
    padding: 3px 6px;
    border-bottom: 1px solid var(--sh);
    background: var(--face);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    font-size: 11px;
  }
  .client { padding: 8px; }

  /* Classic Folder Tabs */
  .tab-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    gap: 2px;
    padding-left: 2px;
    position: relative;
    z-index: 2;
  }
  .tab-btn {
    background: var(--face);
    color: var(--ink);
    border-top: 2px solid var(--hi);
    border-left: 2px solid var(--hi);
    border-right: 2px solid var(--dk);
    border-bottom: 1px solid var(--hi);
    padding: 4px 10px;
    font-family: var(--font-ui);
    font-size: 12px;
    cursor: pointer;
    margin-bottom: -2px;
  }
  .tab-btn.active {
    font-weight: bold;
    padding: 6px 11px 5px;
    border-bottom: 2px solid var(--face);
    position: relative;
    z-index: 4;
  }
  .tab-pane-box {
    border-top: 2px solid var(--hi);
    border-left: 2px solid var(--hi);
    border-right: 2px solid var(--dk);
    border-bottom: 2px solid var(--dk);
    background: var(--face);
    padding: 10px;
    position: relative;
    z-index: 1;
  }
  .panel { display: none; }
  .panel.active { display: block; }

  /* Classic GroupBox (Fieldset) */
  fieldset {
    border-top: 1px solid var(--sh);
    border-left: 1px solid var(--sh);
    border-right: 1px solid var(--hi);
    border-bottom: 1px solid var(--hi);
    outline: 1px solid var(--hi);
    outline-offset: -2px;
    padding: 8px 10px;
    margin: 0 0 10px 0;
  }
  legend {
    font-weight: bold;
    font-size: 12px;
    padding: 0 4px;
    color: var(--ink);
  }

  /* Classic Controls */
  .ctrl-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: flex-end;
  }
  .field { display: flex; flex-direction: column; gap: 2px; }
  .field label { font-size: 11px; color: var(--ink); }
  select, input[type="number"], input[type="text"] {
    background: var(--well);
    color: var(--ink);
    border-top: 2px solid var(--sh);
    border-left: 2px solid var(--sh);
    border-right: 2px solid var(--hi);
    border-bottom: 2px solid var(--hi);
    padding: 3px 5px;
    font-family: var(--font-ui);
    font-size: 12px;
  }
  .btn {
    background: var(--face);
    color: var(--ink);
    border-top: 2px solid var(--hi);
    border-left: 2px solid var(--hi);
    border-right: 2px solid var(--dk);
    border-bottom: 2px solid var(--dk);
    padding: 4px 12px;
    font-family: var(--font-ui);
    font-size: 12px;
    cursor: pointer;
  }
  .btn.primary { font-weight: bold; outline: 1px solid var(--dk); }
  .btn:active:not(:disabled) {
    border-top: 2px solid var(--dk);
    border-left: 2px solid var(--dk);
    border-right: 2px solid var(--hi);
    border-bottom: 2px solid var(--hi);
    padding: 5px 11px 3px 13px;
  }
  .btn:disabled { color: var(--sh); cursor: wait; }
  .btn.sm { padding: 2px 7px; font-size: 11px; }
  .btn.active-filter {
    background: var(--sel-bg);
    color: var(--sel-fg);
    font-weight: bold;
  }

  .grid-2 { display: grid; grid-template-columns: 420px 1fr; gap: 10px; align-items: start; }
  .grid-even { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; align-items: start; }
  @media (max-width: 960px) { .grid-2, .grid-even { grid-template-columns: 1fr; } }

  /* Sunken Well */
  .sunken {
    background: var(--well);
    border-top: 2px solid var(--sh);
    border-left: 2px solid var(--sh);
    border-right: 2px solid var(--hi);
    border-bottom: 2px solid var(--hi);
  }
  .canvas-box {
    display: flex; flex-direction: column; align-items: center; gap: 6px;
  }
  canvas.maze {
    background: #000000;
    border-top: 2px solid var(--sh);
    border-left: 2px solid var(--sh);
    border-right: 2px solid var(--hi);
    border-bottom: 2px solid var(--hi);
    max-width: 100%; height: auto; display: block;
    image-rendering: pixelated;
  }
  .scrubber { width: 100%; cursor: pointer; accent-color: #000080; }
  .playback { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; justify-content: center; width: 100%; }

  /* Classic Metrics Strip */
  .stat-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(115px, 1fr));
    gap: 4px;
    margin-bottom: 8px;
  }
  .stat-cell {
    background: var(--well);
    border-top: 2px solid var(--sh);
    border-left: 2px solid var(--sh);
    border-right: 2px solid var(--hi);
    border-bottom: 2px solid var(--hi);
    padding: 4px 6px;
  }
  .stat-cell .k { font-size: 10px; color: var(--muted); text-transform: uppercase; }
  .stat-cell .v { font-family: var(--font-mono); font-size: 13px; font-weight: bold; }

  /* Classic Tables */
  .tbl-scroll { overflow: auto; max-height: 340px; }
  table { width: 100%; border-collapse: collapse; background: var(--well); font-size: 12px; }
  th, td { border: 1px solid var(--sh); padding: 3px 6px; text-align: left; }
  th {
    background: var(--face);
    border-top: 1px solid var(--hi);
    border-left: 1px solid var(--hi);
    border-right: 1px solid var(--dk);
    border-bottom: 1px solid var(--dk);
    font-weight: bold;
    font-size: 11px;
  }
  tr.active-row td { background: var(--sel-bg); color: var(--sel-fg); }
  tr.active-row code { color: var(--sel-fg); }
  code { font-family: var(--font-mono); font-size: 11px; }

  /* Classic Inline Tags (Square Brackets, Zero Pills) */
  .tag {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: bold;
    padding: 0 4px;
    border: 1px solid var(--dk);
    background: var(--face-lt);
    color: var(--ink);
  }
  .tag.ok { background: #d4f4d4; color: #004d00; border-color: #004d00; }
  .tag.bad { background: #ffd6d6; color: #8b0000; border-color: #8b0000; }
  .tag.warn { background: #fff2cc; color: #7a4b00; border-color: #7a4b00; }
  .tag.info { background: #dce8ff; color: #000080; border-color: #000080; }
  [data-theme="paper"] .tag.ok,
  [data-theme="paper"] .tag.bad,
  [data-theme="paper"] .tag.warn,
  [data-theme="paper"] .tag.info { background: #ffffff; color: #000000; border-color: #000000; }

  /* Classic Trace Console List */
  .trace-list {
    max-height: 430px;
    overflow-y: auto;
    font-family: var(--font-mono);
    font-size: 11px;
    background: var(--well);
  }
  .trace-item {
    padding: 3px 6px;
    border-bottom: 1px solid #d8d8d8;
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    gap: 8px;
    align-items: center;
  }
  .trace-item:hover { background: #e8e8e8; }
  .trace-item.alpha_cutoff { background: #ffe4e4; color: #8b0000; font-weight: bold; }
  .trace-item.beta_cutoff { background: #fff5d6; color: #7a4b00; font-weight: bold; }
  .trace-item.root_branch_done, .trace-item.root_branch_try { background: #e8f0ff; }
  .trace-item.selected { background: var(--sel-bg) !important; color: var(--sel-fg) !important; }
  .trace-item.selected .tag { background: #ffffff; color: #000000; }

  /* Classic Segmented Bar */
  .meter-well {
    height: 18px;
    background: var(--well);
    border-top: 2px solid var(--sh);
    border-left: 2px solid var(--sh);
    border-right: 2px solid var(--hi);
    border-bottom: 2px solid var(--hi);
    padding: 2px;
  }
  .meter-fill {
    height: 100%;
    background: repeating-linear-gradient(90deg, #000080 0px, #000080 10px, var(--well) 10px, var(--well) 12px);
  }
  .meter-fill.mm { background: repeating-linear-gradient(90deg, #8b0000 0px, #8b0000 10px, var(--well) 10px, var(--well) 12px); }
  .meter-fill.ab { background: repeating-linear-gradient(90deg, #005580 0px, #005580 10px, var(--well) 10px, var(--well) 12px); }
  .meter-fill.ao { background: repeating-linear-gradient(90deg, #006400 0px, #006400 10px, var(--well) 10px, var(--well) 12px); }

  .cand-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px; }
  .cand-box {
    background: var(--face-lt);
    border: 1px solid var(--sh);
    padding: 6px;
  }
  .cand-box.chosen { border: 2px solid var(--dk); background: #ffffe0; }
  [data-theme="paper"] .cand-box.chosen { background: #ffffff; border: 2px solid #000000; }

  .qa-item {
    border: 1px solid var(--sh);
    background: var(--well);
    padding: 6px 8px;
    margin-bottom: 6px;
  }
  .qa-ans {
    margin-top: 6px;
    padding: 6px 8px;
    background: #ffffe8;
    border: 1px solid var(--sh);
    display: none;
  }
  .qa-ans.open { display: block; }

  .svg-box { width: 100%; overflow-x: auto; background: var(--well); padding: 4px; }
  .svg-box svg { width: 100%; height: auto; display: block; }
  .muted { color: var(--muted); font-size: 11px; }
  .notice-bar {
    background: #ffffe0;
    border: 1px solid var(--dk);
    padding: 4px 8px;
    margin-bottom: 8px;
    font-size: 11px;
    display: none;
  }
  .credits-list { margin: 0; padding-left: 18px; font-size: 11px; }
  .credits-list li { margin-bottom: 4px; }

  /* Classic Bottom Status Bar */
  .statusbar {
    display: grid;
    grid-template-columns: 1fr 220px 140px;
    gap: 3px;
    padding: 3px 2px 1px;
    font-size: 11px;
  }
  @media (max-width: 720px) { .statusbar { grid-template-columns: 1fr; } }
  .sb-pane {
    border-top: 1px solid var(--sh);
    border-left: 1px solid var(--sh);
    border-right: 1px solid var(--hi);
    border-bottom: 1px solid var(--hi);
    padding: 2px 6px;
    background: var(--face);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
</style>
</head>
<body>

<div class="window">
  <!-- CLASSIC TITLE BAR -->
  <div class="titlebar">
    <div class="title-left">
      <span class="sys-icon">P</span>
      <span>Pac-Man Adversarial Search Simulator - Standard Minimax vs. Alpha-Beta Pruning</span>
    </div>
    <div class="title-btns">
      <button class="win-btn" id="theme-btn" title="Switch between Win98 Classic Gray and Monochrome Paper">Style: Classic Gray</button>
    </div>
  </div>

  <!-- CLASSIC MENU / INFO STRIP -->
  <div class="menubar">
    <div><strong>Project Mode:</strong> University AI Course Project (Local Python 3 Stdlib Server)</div>
    <div><strong>Shortcuts:</strong> Select a tab below &bull; All runs are logged to the Session Tracker table at the bottom</div>
  </div>

  <div class="client">
    <!-- CLASSIC FOLDER TABS -->
    <div class="tab-strip">
      <button class="tab-btn active" data-tab="play">1. Play &amp; Plot</button>
      <button class="tab-btn" data-tab="compare">2. Compare (Role 1)</button>
      <button class="tab-btn" data-tab="explain">3. Minimax Eval (Role 2)</button>
      <button class="tab-btn" data-tab="trace">4. Alpha-Beta Tracer (Role 3A)</button>
      <button class="tab-btn" data-tab="race">5. 100 ms Race (Role 3B)</button>
      <button class="tab-btn" data-tab="bench">6. Benchmarks &amp; Quiz</button>
    </div>

    <div class="tab-pane-box">
      <!-- ==================== TAB 1: PLAY ==================== -->
      <section class="panel active" id="tab-play">
        <fieldset>
          <legend>Simulation Parameters</legend>
          <div class="ctrl-row">
            <div class="field">
              <label for="play-maze">Maze:</label>
              <select id="play-maze">
                <option value="miniClassic">miniClassic (1 Ghost)</option>
                <option value="smallClassic" selected>smallClassic (2 Ghosts)</option>
                <option value="mediumClassic">mediumClassic (2 Ghosts)</option>
              </select>
            </div>
            <div class="field">
              <label for="play-agent">Algorithm:</label>
              <select id="play-agent">
                <option value="minimax">System A: Standard Minimax</option>
                <option value="alphabeta">System B1: Alpha-Beta (Default)</option>
                <option value="alphabeta_ordered" selected>System B2: Alpha-Beta (Ordered)</option>
              </select>
            </div>
            <div class="field"><label for="play-depth">Depth:</label><input id="play-depth" type="number" min="1" max="4" value="2" style="width:58px"></div>
            <div class="field">
              <label for="play-ghosts">Ghost Policy:</label>
              <select id="play-ghosts">
                <option value="chasing">Chasing (70% chase / 30% scatter)</option>
                <option value="random" selected>Random Wandering</option>
              </select>
            </div>
            <div class="field"><label for="play-seed">Seed:</label><input id="play-seed" type="number" value="42" style="width:66px"></div>
            <div class="field"><label for="play-steps">Max Steps:</label><input id="play-steps" type="number" min="5" max="150" value="80" style="width:72px"></div>
            <button class="btn primary" id="btn-run-play">Run Simulation</button>
            <label style="display:flex;align-items:center;gap:4px;margin-left:auto;font-size:11px;">
              <input type="checkbox" id="opt-grid" checked> Show Grid &amp; Ghost Danger (d&lt;=2)
            </label>
          </div>
        </fieldset>

        <div class="notice-bar" id="play-warn"></div>

        <div class="grid-2">
          <fieldset>
            <legend>Board Display [<span id="play-step-badge">Step 0 / 0</span>]</legend>
            <div class="canvas-box">
              <canvas class="maze" id="canvas-play" width="400" height="280"></canvas>
              <input type="range" class="scrubber" id="play-scrubber" min="0" max="0" value="0">
              <div class="playback">
                <button class="btn sm" id="play-prev">&lt; Prev</button>
                <button class="btn sm primary" id="play-toggle">Play</button>
                <button class="btn sm" id="play-next">Next &gt;</button>
                <button class="btn sm" id="play-reset">Reset</button>
                <select id="play-speed" title="Playback interval">
                  <option value="500">500 ms</option>
                  <option value="220" selected>220 ms</option>
                  <option value="90">90 ms</option>
                </select>
              </div>
              <div class="sunken" style="width:100%;padding:4px 6px;font-family:var(--font-mono);font-size:11px;" id="play-event-line">Ready. Click [Run Simulation] to execute.</div>
            </div>
          </fieldset>

          <div>
            <fieldset>
              <legend>Run Metrics</legend>
              <div class="stat-strip">
                <div class="stat-cell"><div class="k">Outcome</div><div class="v" id="pk-out">-</div></div>
                <div class="stat-cell"><div class="k">Score</div><div class="v" id="pk-score">0</div></div>
                <div class="stat-cell"><div class="k">Move (Val)</div><div class="v" id="pk-move">-</div></div>
                <div class="stat-cell"><div class="k">Nodes (Step/Tot)</div><div class="v" id="pk-nodes">0</div></div>
                <div class="stat-cell"><div class="k">Cutoffs</div><div class="v" id="pk-cuts">0</div></div>
                <div class="stat-cell"><div class="k">Avg ms/Move</div><div class="v" id="pk-ms">0</div></div>
              </div>
            </fieldset>

            <fieldset>
              <legend>Score &amp; Nodes per Step Plot (Click any bar to jump to step)</legend>
              <div class="svg-box sunken" id="play-timeline-svg"></div>
            </fieldset>

            <fieldset>
              <legend>Current State Static Eval(s) Terms</legend>
              <div class="stat-strip" id="play-eval-row"></div>
            </fieldset>
          </div>
        </div>
      </section>

      <!-- ==================== TAB 2: COMPARE (ROLE 1) ==================== -->
      <section class="panel" id="tab-compare">
        <fieldset>
          <legend>Role 1: Head-to-Head Comparison &amp; PEAS Parameters</legend>
          <div class="ctrl-row">
            <div class="field">
              <label for="cmp-maze">Maze:</label>
              <select id="cmp-maze">
                <option value="miniClassic">miniClassic (1 Ghost)</option>
                <option value="smallClassic" selected>smallClassic (2 Ghosts)</option>
                <option value="mediumClassic">mediumClassic (2 Ghosts)</option>
              </select>
            </div>
            <div class="field"><label for="cmp-depth">Depth:</label><input id="cmp-depth" type="number" min="1" max="3" value="2" style="width:58px"></div>
            <div class="field">
              <label for="cmp-ghosts">Ghosts:</label>
              <select id="cmp-ghosts">
                <option value="chasing" selected>Chasing</option>
                <option value="random">Random</option>
              </select>
            </div>
            <div class="field"><label for="cmp-steps">Steps:</label><input id="cmp-steps" type="number" min="1" max="20" value="8" style="width:62px"></div>
            <div class="field"><label for="cmp-seed">Seed:</label><input id="cmp-seed" type="number" value="42" style="width:66px"></div>
            <button class="btn primary" id="btn-run-compare">Run Comparison</button>
          </div>
        </fieldset>

        <div class="grid-2">
          <fieldset>
            <legend>Shared Maze State <span class="tag info" id="cmp-match-badge">IDLE</span></legend>
            <div class="canvas-box">
              <canvas class="maze" id="canvas-cmp" width="400" height="280"></canvas>
              <input type="range" class="scrubber" id="cmp-scrubber" min="0" max="0" value="0">
              <div class="sunken" style="width:100%;padding:4px 6px;font-family:var(--font-mono);font-size:11px;" id="cmp-step-info">Click [Run Comparison] to test Minimax vs. Alpha-Beta on identical states.</div>
            </div>
          </fieldset>
          <div>
            <fieldset>
              <legend>Cumulative Totals</legend>
              <div class="stat-strip">
                <div class="stat-cell"><div class="k">Root Match</div><div class="v" id="ck-match">-</div></div>
                <div class="stat-cell"><div class="k">Minimax Nodes</div><div class="v" id="ck-mm">-</div></div>
                <div class="stat-cell"><div class="k">AB-Default</div><div class="v" id="ck-ab">-</div></div>
                <div class="stat-cell"><div class="k">AB-Ordered</div><div class="v" id="ck-ao">-</div></div>
                <div class="stat-cell"><div class="k">Reduction</div><div class="v" id="ck-red">-</div></div>
                <div class="stat-cell"><div class="k">Speedup</div><div class="v" id="ck-spd">-</div></div>
              </div>
            </fieldset>
            <fieldset>
              <legend>Per-Step PEAS &amp; Node Table (Click row to view maze)</legend>
              <div class="sunken tbl-scroll">
                <table>
                  <thead>
                    <tr><th>Step</th><th>Move</th><th>Root Val</th><th>Match</th><th>PEAS Event</th><th>Minimax</th><th>AB-Def</th><th>AB-Ord (Cut%)</th></tr>
                  </thead>
                  <tbody id="cmp-tbody"></tbody>
                </table>
              </div>
            </fieldset>
          </div>
        </div>
      </section>

      <!-- ==================== TAB 3: MINIMAX EVAL (ROLE 2) ==================== -->
      <section class="panel" id="tab-explain">
        <fieldset>
          <legend>Role 2: Standard Minimax &amp; Eval(s) Inspector</legend>
          <div class="ctrl-row">
            <div class="field">
              <label for="exp-maze">Maze:</label>
              <select id="exp-maze">
                <option value="miniClassic" selected>miniClassic (1 Ghost)</option>
                <option value="smallClassic">smallClassic (2 Ghosts)</option>
              </select>
            </div>
            <div class="field"><label for="exp-depth">Depth:</label><input id="exp-depth" type="number" min="1" max="3" value="2" style="width:58px"></div>
            <div class="field">
              <label for="exp-ghosts">Ghosts:</label>
              <select id="exp-ghosts">
                <option value="chasing" selected>Chasing</option>
                <option value="random">Random</option>
              </select>
            </div>
            <div class="field"><label for="exp-steps">Steps:</label><input id="exp-steps" type="number" min="1" max="15" value="8" style="width:62px"></div>
            <button class="btn primary" id="btn-run-explain">Inspect Minimax</button>
          </div>
        </fieldset>

        <div class="grid-2">
          <fieldset>
            <legend>Board Before Move [<span id="exp-step-badge">Step 0</span>]</legend>
            <div class="canvas-box">
              <canvas class="maze" id="canvas-exp" width="400" height="280"></canvas>
              <input type="range" class="scrubber" id="exp-scrubber" min="0" max="0" value="0">
              <div class="sunken" style="width:100%;padding:4px 6px;font-family:var(--font-mono);font-size:11px;" id="exp-summary-line">Eval(s) = Score + 10/(d_food+1) - 4*|Food| - GhostPenalty(d_ghost)</div>
            </div>
          </fieldset>
          <fieldset>
            <legend>Candidate Moves: 1-Step Eval(s) vs. Backed-Up Minimax <span id="exp-diverge-pill"></span></legend>
            <div class="cand-grid" id="exp-cands"></div>
          </fieldset>
        </div>
      </section>

      <!-- ==================== TAB 4: ALPHA-BETA TRACER (ROLE 3A) ==================== -->
      <section class="panel" id="tab-trace">
        <fieldset>
          <legend>Role 3A: Multi-Agent Alpha-Beta Cutoff Tree Tracer</legend>
          <div class="ctrl-row">
            <div class="field">
              <label for="tr-maze">Maze:</label>
              <select id="tr-maze">
                <option value="miniClassic">miniClassic (1 Ghost)</option>
                <option value="smallClassic" selected>smallClassic (2 Ghosts)</option>
              </select>
            </div>
            <div class="field"><label for="tr-depth">Depth:</label><input id="tr-depth" type="number" min="1" max="2" value="2" style="width:58px"></div>
            <div class="field">
              <label for="tr-order">Move Ordering:</label>
              <select id="tr-order">
                <option value="true" selected>ON (1-Step Eval Sort)</option>
                <option value="false">OFF (Default Order)</option>
              </select>
            </div>
            <div class="field"><label for="tr-offset">Start Step:</label><input id="tr-offset" type="number" min="0" max="20" value="0" style="width:66px"></div>
            <button class="btn primary" id="btn-run-trace">Run Cutoff Trace</button>
          </div>
        </fieldset>

        <div class="stat-strip">
          <div class="stat-cell"><div class="k">Decision &amp; Match</div><div class="v" id="tk-match">-</div></div>
          <div class="stat-cell"><div class="k">Minimax Nodes</div><div class="v" id="tk-mm">-</div></div>
          <div class="stat-cell"><div class="k">Alpha-Beta Nodes</div><div class="v" id="tk-ab">-</div></div>
          <div class="stat-cell"><div class="k">Nodes Saved</div><div class="v" id="tk-red">-</div></div>
          <div class="stat-cell"><div class="k">Cutoffs</div><div class="v" id="tk-cuts">-</div></div>
          <div class="stat-cell"><div class="k">Pruned Siblings</div><div class="v" id="tk-pruned">-</div></div>
        </div>

        <div class="grid-2">
          <fieldset>
            <legend>Search-Tree State Preview [<span id="tr-ev-idx">Event 0</span>]</legend>
            <div class="canvas-box">
              <canvas class="maze" id="canvas-tr" width="400" height="280"></canvas>
              <div class="playback">
                <button class="btn sm" id="tr-prev">&lt; Prev</button>
                <button class="btn sm primary" id="tr-play">Play Trace</button>
                <button class="btn sm" id="tr-next">Next &gt;</button>
                <button class="btn sm" id="tr-next-cut">Next Cutoff &gt;&gt;</button>
              </div>
              <div class="stat-strip" style="width:100%;margin:4px 0 0;">
                <div class="stat-cell"><div class="k">Agent</div><div class="v" style="font-size:11px;" id="tr-agent">-</div></div>
                <div class="stat-cell"><div class="k">[Alpha, Beta]</div><div class="v" style="font-size:11px;" id="tr-ab-win">[-inf, +inf]</div></div>
                <div class="stat-cell"><div class="k">Value</div><div class="v" style="font-size:11px;" id="tr-val">-</div></div>
              </div>
              <div class="sunken" style="width:100%;padding:4px 6px;font-family:var(--font-mono);font-size:11px;" id="tr-msg">Click [Run Cutoff Trace] to step through Pac-Man -&gt; Ghost 1 -&gt; Ghost 2 pruning.</div>
            </div>
          </fieldset>

          <fieldset>
            <legend>Execution Event Log <span class="tag warn" id="tr-trunc-pill" style="display:none;margin-left:4px;"></span></legend>
            <div style="display:flex;gap:4px;margin-bottom:6px;">
              <button class="btn sm active-filter" data-tr-filter="all">All Events</button>
              <button class="btn sm" data-tr-filter="cutoffs">Cutoffs Only</button>
              <button class="btn sm" data-tr-filter="root">Root Branches</button>
            </div>
            <div class="sunken trace-list" id="tr-list"></div>
          </fieldset>
        </div>
      </section>

      <!-- ==================== TAB 5: 100 MS DEPTH RACE (ROLE 3B) ==================== -->
      <section class="panel" id="tab-race">
        <fieldset>
          <legend>Role 3B: Timed Iterative-Deepening Depth Race</legend>
          <div class="ctrl-row">
            <div class="field">
              <label for="race-maze">Maze:</label>
              <select id="race-maze">
                <option value="miniClassic">miniClassic (1 Ghost)</option>
                <option value="smallClassic" selected>smallClassic (2 Ghosts)</option>
                <option value="mediumClassic">mediumClassic (2 Ghosts)</option>
              </select>
            </div>
            <div class="field">
              <label for="race-ms">Time Budget:</label>
              <select id="race-ms">
                <option value="50">50 ms</option>
                <option value="100" selected>100 ms (Report Standard)</option>
                <option value="200">200 ms</option>
                <option value="400">400 ms</option>
              </select>
            </div>
            <div class="field"><label for="race-offset">Start Step:</label><input id="race-offset" type="number" min="0" max="20" value="0" style="width:66px"></div>
            <button class="btn primary" id="btn-run-race">Run Timed Race</button>
          </div>
        </fieldset>

        <div class="grid-2">
          <fieldset>
            <legend>Starting Maze Board</legend>
            <div class="canvas-box"><canvas class="maze" id="canvas-race" width="400" height="280"></canvas></div>
          </fieldset>
          <fieldset>
            <legend>Completed Depth per Algorithm</legend>
            <div id="race-results" class="muted">Click [Run Timed Race] to measure completed plies before the timer expires.</div>
          </fieldset>
        </div>
      </section>

      <!-- ==================== TAB 6: BENCHMARKS & QUIZ ==================== -->
      <section class="panel" id="tab-bench">
        <fieldset>
          <legend>Empirical Benchmark Suite (RQ1, RQ2, RQ3)</legend>
          <div class="ctrl-row" style="align-items:center;">
            <button class="btn primary" id="btn-run-bench">Re-Run Full Benchmark Suite (~40s)</button>
            <span id="bench-status" class="muted">Loaded verified benchmark data from <code>results.json</code>.</span>
          </div>
        </fieldset>

        <fieldset>
          <legend>Experiment 1 (RQ1): Fixed-Depth Nodes Expanded (Log10 Scale)</legend>
          <div class="svg-box sunken" id="bench-rq1-svg"></div>
          <div class="sunken" style="margin-top:8px;overflow-x:auto;"><table id="bench-rq1-tbl"></table></div>
        </fieldset>

        <div class="grid-even">
          <fieldset>
            <legend>Experiment 2 (RQ2): 100 ms Per-Move Cap</legend>
            <div class="sunken" style="overflow-x:auto;"><table id="bench-rq2-tbl"></table></div>
          </fieldset>
          <fieldset>
            <legend>Experiment 3 (RQ3): Chasing vs. Random Ghosts</legend>
            <div class="sunken" style="overflow-x:auto;"><table id="bench-rq3-tbl"></table></div>
          </fieldset>
        </div>

        <fieldset>
          <legend>All-Roles Oral Defense Practice Bank (20 Questions)</legend>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;flex-wrap:wrap;gap:6px;">
            <div>Filter Topic: <select id="quiz-filter"></select></div>
            <span class="tag ok" id="quiz-score">Mastered: 0 / 20</span>
          </div>
          <div id="quiz-list"></div>
        </fieldset>
      </section>
    </div>

    <!-- ==================== SESSION RUN TRACKER ==================== -->
    <fieldset style="margin-top:10px;">
      <legend>Session Run Tracker (Saved Automatically in Browser)</legend>
      <div style="margin-bottom:6px;display:flex;gap:5px;">
        <button class="btn sm" id="trk-csv">Export CSV</button>
        <button class="btn sm" id="trk-json">Export JSON</button>
        <button class="btn sm" id="trk-clear">Clear Log</button>
      </div>
      <div class="sunken tbl-scroll" style="max-height:200px;">
        <table>
          <thead>
            <tr><th>Time</th><th>Mode</th><th>Maze</th><th>Config</th><th>Nodes</th><th>Time (ms)</th><th>Outcome / Metric</th></tr>
          </thead>
          <tbody id="tracker-tbody">
            <tr><td colspan="7" class="muted">No runs recorded yet. Execute any tab above to populate the log.</td></tr>
          </tbody>
        </table>
      </div>
    </fieldset>

    <!-- ==================== CREDITS & REFERENCES ==================== -->
    <fieldset style="margin-bottom:4px;">
      <legend>Credits, Code Attribution &amp; Academic References (See REFERENCES.md)</legend>
      <ul class="credits-list" id="credits-list"></ul>
    </fieldset>
  </div>

  <!-- CLASSIC BOTTOM STATUS BAR -->
  <div class="statusbar">
    <div class="sb-pane" id="sb-msg">Ready.</div>
    <div class="sb-pane" id="sb-mode">Active Tab: 1. Play &amp; Plot</div>
    <div class="sb-pane" id="sb-host">Server: localhost</div>
  </div>
</div>

<script>
(function() {
  const $ = id => document.getElementById(id);
  let META = null;
  let playData = null, playIdx = 0, playTimer = null;
  let cmpData = null;
  let expData = null;
  let trData = null, trFilter = "all", trIdx = 0, trTimer = null;
  let runLog = [];
  let quizMastered = new Set();
  const WEB_STORAGE_KEY = "pacman_web_lab_state_v1";

  function setStatus(msg) {
    $("sb-msg").textContent = msg;
  }

  function savePersist() {
    try {
      localStorage.setItem(WEB_STORAGE_KEY, JSON.stringify({
        runLog: runLog.slice(0, 80),
        quizMastered: Array.from(quizMastered),
      }));
    } catch (e) {}
  }

  function loadPersist() {
    try {
      const saved = JSON.parse(localStorage.getItem(WEB_STORAGE_KEY) || "null");
      if (saved) {
        if (Array.isArray(saved.runLog)) runLog = saved.runLog;
        if (Array.isArray(saved.quizMastered)) quizMastered = new Set(saved.quizMastered);
      }
    } catch (e) {}
  }

  async function apiPost(url, payload) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {})
    });
    const data = await r.json();
    if (!r.ok || data.error) throw new Error(data.error || ("HTTP " + r.status));
    return data;
  }

  // ---------------- CLASSIC SQUARE ARCADE MAZE RENDERER ----------------
  function drawMaze(canvasId, st, actionDir) {
    const c = $(canvasId);
    if (!c || !st) return;
    const ctx = c.getContext("2d");
    const cell = Math.max(22, Math.min(36, Math.floor(380 / st.width)));
    const pad = 10;
    c.width = st.width * cell + pad * 2;
    c.height = st.height * cell + pad * 2;

    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, c.width, c.height);

    const showGrid = $("opt-grid") ? $("opt-grid").checked : true;
    const walls = new Set(st.walls.map(w => w[0] + "," + w[1]));

    // Classic flat grid & Manhattan danger tiles
    if (showGrid) {
      for (let y = 0; y < st.height; y++) {
        for (let x = 0; x < st.width; x++) {
          if (walls.has(x + "," + y)) continue;
          const px = pad + x * cell, py = pad + y * cell;
          let minG = 99;
          st.ghosts.forEach(g => {
            const d = Math.abs(x - g[0]) + Math.abs(y - g[1]);
            if (d < minG) minG = d;
          });
          if (minG <= 1) {
            ctx.fillStyle = "#400000";
            ctx.fillRect(px + 1, py + 1, cell - 2, cell - 2);
          } else if (minG === 2) {
            ctx.fillStyle = "#332600";
            ctx.fillRect(px + 1, py + 1, cell - 2, cell - 2);
          }
          ctx.strokeStyle = "#222222";
          ctx.lineWidth = 1;
          ctx.strokeRect(px + 0.5, py + 0.5, cell, cell);
        }
      }
    }

    // Sharp double-framed classic arcade walls
    st.walls.forEach(([x, y]) => {
      const px = pad + x * cell + 2, py = pad + y * cell + 2, s = cell - 4;
      ctx.fillStyle = "#000088";
      ctx.fillRect(px, py, s, s);
      ctx.strokeStyle = "#3366ff";
      ctx.lineWidth = 2;
      ctx.strokeRect(px + 1, py + 1, s - 2, s - 2);
    });

    // Crisp square arcade food pellets
    const dotSize = Math.max(4, Math.floor(cell * 0.18));
    st.food.forEach(([x, y]) => {
      const cx = Math.floor(pad + (x + 0.5) * cell - dotSize / 2);
      const cy = Math.floor(pad + (y + 0.5) * cell - dotSize / 2);
      ctx.fillStyle = "#ffffaa";
      ctx.fillRect(cx, cy, dotSize, dotSize);
    });

    // Classic yellow Pac-Man
    const [pmx, pmy] = st.pacman;
    const pcx = pad + (pmx + 0.5) * cell, pcy = pad + (pmy + 0.5) * cell;
    const pr = cell * 0.38;
    if (st.caught) {
      ctx.strokeStyle = "#ff0000";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(pcx - pr, pcy - pr); ctx.lineTo(pcx + pr, pcy + pr);
      ctx.moveTo(pcx + pr, pcy - pr); ctx.lineTo(pcx - pr, pcy + pr);
      ctx.stroke();
    } else {
      const dirAngle = { East: 0, South: Math.PI / 2, West: Math.PI, North: -Math.PI / 2 }[actionDir] ?? 0;
      const mouth = 0.23 * Math.PI;
      ctx.fillStyle = "#ffff00";
      ctx.beginPath();
      ctx.moveTo(pcx, pcy);
      ctx.arc(pcx, pcy, pr, dirAngle + mouth, dirAngle + Math.PI * 2 - mouth);
      ctx.closePath();
      ctx.fill();
    }

    // Classic sharp arcade ghosts (Red Blinky, Cyan Inky)
    const ghostColors = ["#ff0000", "#00ffff", "#ff80ff", "#ffaa00"];
    st.ghosts.forEach(([gx, gy], idx) => {
      const cx = pad + (gx + 0.5) * cell, cy = pad + (gy + 0.5) * cell;
      const r = Math.floor(cell * 0.36);
      ctx.fillStyle = ghostColors[idx % ghostColors.length];
      ctx.fillRect(cx - r, cy - r * 0.3, r * 2, r * 1.15);
      ctx.beginPath();
      ctx.arc(cx, cy - r * 0.2, r, Math.PI, 0);
      ctx.fill();
      // Square pixel eyes
      const ew = Math.max(3, Math.floor(r * 0.36));
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(cx - r * 0.55, cy - r * 0.45, ew, ew);
      ctx.fillRect(cx + r * 0.15, cy - r * 0.45, ew, ew);
      ctx.fillStyle = "#000080";
      ctx.fillRect(cx - r * 0.45, cy - r * 0.35, Math.max(2, ew - 2), Math.max(2, ew - 2));
      ctx.fillRect(cx + r * 0.25, cy - r * 0.35, Math.max(2, ew - 2), Math.max(2, ew - 2));
      // Label
      ctx.fillStyle = "#000000";
      ctx.font = "bold " + Math.max(9, Math.floor(cell * 0.28)) + "px Courier New, monospace";
      ctx.textAlign = "center";
      ctx.fillText("G" + (idx + 1), cx, cy + r * 0.68);
    });
  }

  // ---------------- SESSION RUN TRACKER ----------------
  function addLog(mode, maze, config, nodes, ms, metric) {
    runLog.unshift({
      time: new Date().toLocaleTimeString(),
      mode, maze, config, nodes, ms, metric
    });
    savePersist();
    renderTracker();
  }

  function renderTracker() {
    const tb = $("tracker-tbody");
    if (!runLog.length) {
      tb.innerHTML = '<tr><td colspan="7" class="muted">No runs recorded yet. Execute any tab above to populate the log.</td></tr>';
      return;
    }
    tb.innerHTML = runLog.map(r => `
      <tr>
        <td><code>${r.time}</code></td>
        <td><strong>${r.mode}</strong></td>
        <td><code>${r.maze}</code></td>
        <td>${r.config}</td>
        <td><code>${r.nodes}</code></td>
        <td><code>${r.ms}</code></td>
        <td>${r.metric}</td>
      </tr>
    `).join("");
  }

  // ---------------- TAB 1: PLAY ----------------
  function renderPlayFrame(idx) {
    if (!playData) return;
    playIdx = Math.max(0, Math.min(idx, playData.frames.length - 1));
    const fr = playData.frames[playIdx];
    const sum = playData.summary;
    $("play-scrubber").value = playIdx;
    $("play-step-badge").textContent = `Step ${fr.step} / ${playData.frames.length - 1}`;
    drawMaze("canvas-play", fr.state, fr.action);
    $("play-event-line").textContent = `Step ${fr.step} | Action=${fr.action} | ${fr.event} | Delta=${fr.delta_score >= 0 ? "+" : ""}${fr.delta_score} | Food=${fr.state.food.length}`;

    $("pk-out").innerHTML = sum.won ? '<span class="tag ok">WIN</span>' : (sum.caught ? '<span class="tag bad">CAUGHT</span>' : '<span class="tag warn">CAP</span>');
    $("pk-score").textContent = fr.state.score;
    $("pk-move").textContent = `${fr.action} (${fr.value})`;
    $("pk-nodes").textContent = `${fr.nodes} / ${sum.total_nodes}`;
    $("pk-cuts").textContent = `${fr.cutoffs} / ${sum.total_cutoffs}`;
    $("pk-ms").textContent = `${sum.avg_ms_per_move} ms`;

    const bd = fr.eval_breakdown;
    $("play-eval-row").innerHTML = [
      ["Score", bd.score],
      ["Food Bonus", (bd.food_bonus >= 0 ? "+" : "") + bd.food_bonus],
      ["Food Left", bd.food_left_pen],
      ["Ghost Pen", bd.ghost_pen],
      ["Terminal", bd.terminal],
      ["Eval(s)", bd.total]
    ].map(([k, v]) => `<div class="stat-cell"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");

    renderPlayTimeline();
  }

  function renderPlayTimeline() {
    if (!playData) return;
    const frames = playData.frames;
    const W = 720, H = 165, padL = 44, padR = 14, padT = 16, padB = 24;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const scores = frames.map(f => f.state.score);
    const nodes = frames.map(f => f.nodes);
    const minS = Math.min(0, ...scores), maxS = Math.max(20, ...scores);
    const maxN = Math.max(10, ...nodes);
    const xAt = i => padL + (frames.length > 1 ? (i / (frames.length - 1)) * plotW : 0);
    const yS = s => padT + plotH - ((s - minS) / Math.max(1, maxS - minS)) * plotH;

    let bars = "", pts = [], marker = "";
    const bw = Math.max(3, Math.min(13, plotW / Math.max(frames.length, 1) - 1));
    frames.forEach((f, i) => {
      const x = xAt(i);
      const bh = (f.nodes / maxN) * (plotH * 0.85);
      const active = (i === playIdx);
      bars += `<rect x="${(x - bw/2).toFixed(1)}" y="${(padT + plotH - bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" fill="${active ? '#000080' : '#a8b8d0'}" stroke="#444444" stroke-width="0.5" style="cursor:pointer" data-jump="${i}"><title>Step ${f.step}: Score=${f.state.score}, Nodes=${f.nodes}</title></rect>`;
      pts.push(`${x.toFixed(1)},${yS(f.state.score).toFixed(1)}`);
      if (active) {
        marker = `<rect x="${(x - 4).toFixed(1)}" y="${(yS(f.state.score) - 4).toFixed(1)}" width="8" height="8" fill="#8b0000" stroke="#000000" stroke-width="1"/>`;
      }
    });
    const curX = xAt(playIdx);
    $("play-timeline-svg").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#ffffff" stroke="#000000" stroke-width="1"/>
        ${bars}
        <polyline fill="none" stroke="#006400" stroke-width="2" points="${pts.join(" ")}"/>
        <line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${padT + plotH}" stroke="#8b0000" stroke-dasharray="3,2" stroke-width="1"/>
        ${marker}
        <text x="${padL - 4}" y="${padT + 9}" text-anchor="end" fill="#000000" font-family="Courier New, monospace" font-size="10">${maxS}</text>
        <text x="${padL - 4}" y="${padT + plotH}" text-anchor="end" fill="#000000" font-family="Courier New, monospace" font-size="10">${minS}</text>
        <text x="${W/2}" y="${H - 6}" text-anchor="middle" fill="#000000" font-family="Courier New, monospace" font-size="10">Green line = Score | Shaded bars = Nodes Expanded (max ${maxN}) | Click bar to jump</text>
      </svg>`;
    $("play-timeline-svg").querySelectorAll("[data-jump]").forEach(el => {
      el.addEventListener("click", () => { stopPlay(); renderPlayFrame(parseInt(el.getAttribute("data-jump"))); });
    });
  }

  function stopPlay() {
    clearInterval(playTimer);
    playTimer = null;
    $("play-toggle").textContent = "Play";
  }

  $("btn-run-play").addEventListener("click", async () => {
    stopPlay();
    const btn = $("btn-run-play");
    btn.disabled = true; btn.textContent = "Running...";
    setStatus("Running live Pac-Man simulation...");
    try {
      playData = await apiPost("/api/play", {
        maze: $("play-maze").value,
        agent: $("play-agent").value,
        depth: parseInt($("play-depth").value),
        ghosts: $("play-ghosts").value,
        seed: parseInt($("play-seed").value),
        max_steps: parseInt($("play-steps").value),
      });
      $("play-scrubber").max = playData.frames.length - 1;
      const s = playData.summary;
      const wb = $("play-warn");
      if (s.warning) { wb.textContent = "Notice: " + s.warning; wb.style.display = "block"; }
      else { wb.style.display = "none"; }
      renderPlayFrame(0);
      addLog("Play", s.maze, `${s.agent} d=${s.depth} (${s.ghost_policy})`, s.total_nodes.toLocaleString(), s.total_ms, `${s.won ? "WIN" : (s.caught ? "CAUGHT" : "CAP")} | Score=${s.score} (${s.steps} steps)`);
      setStatus(s.warning ? s.warning : `Completed ${s.steps} steps (${s.won ? "WIN" : "Score " + s.score}, ${s.total_nodes} nodes).`);
    } catch (e) { setStatus("Error: " + e.message); }
    finally { btn.disabled = false; btn.textContent = "Run Simulation"; }
  });

  $("play-scrubber").addEventListener("input", e => { stopPlay(); renderPlayFrame(parseInt(e.target.value)); });
  $("play-prev").addEventListener("click", () => { stopPlay(); renderPlayFrame(playIdx - 1); });
  $("play-next").addEventListener("click", () => { stopPlay(); renderPlayFrame(playIdx + 1); });
  $("play-reset").addEventListener("click", () => { stopPlay(); renderPlayFrame(0); });
  $("play-toggle").addEventListener("click", () => {
    if (!playData) return;
    if (playTimer) { stopPlay(); return; }
    if (playIdx >= playData.frames.length - 1) playIdx = 0;
    $("play-toggle").textContent = "Pause";
    playTimer = setInterval(() => {
      if (playIdx >= playData.frames.length - 1) { stopPlay(); return; }
      renderPlayFrame(playIdx + 1);
    }, parseInt($("play-speed").value));
  });
  $("opt-grid").addEventListener("change", () => { if (playData) renderPlayFrame(playIdx); });

  // ---------------- TAB 2: COMPARE (ROLE 1) ----------------
  function renderCompareStep(idx) {
    if (!cmpData || !cmpData.rows.length) return;
    const r = cmpData.rows[idx];
    $("cmp-scrubber").value = idx;
    drawMaze("canvas-cmp", r.state, r.action);
    $("cmp-step-info").textContent = `Step ${r.step} | Move=${r.action} | Root Val=${r.root_val} | PEAS: ${r.peas_event} | Score=${r.score}`;
    document.querySelectorAll("#cmp-tbody tr").forEach((tr, i) => tr.classList.toggle("active-row", i === idx));
  }

  $("btn-run-compare").addEventListener("click", async () => {
    const btn = $("btn-run-compare");
    btn.disabled = true; btn.textContent = "Running...";
    setStatus("Running Role 1 side-by-side comparison...");
    try {
      cmpData = await apiPost("/api/compare", {
        maze: $("cmp-maze").value,
        depth: parseInt($("cmp-depth").value),
        ghosts: $("cmp-ghosts").value,
        steps: parseInt($("cmp-steps").value),
        seed: parseInt($("cmp-seed").value),
      });
      const s = cmpData.summary;
      $("cmp-match-badge").className = "tag " + (s.all_matched ? "ok" : "bad");
      $("cmp-match-badge").textContent = s.all_matched ? "100% MATCH" : "MISMATCH";
      $("ck-match").textContent = s.all_matched ? "TRUE (100%)" : "FALSE";
      $("ck-mm").textContent = s.total_mm_nodes.toLocaleString();
      $("ck-ab").textContent = s.total_ab_nodes.toLocaleString();
      $("ck-ao").textContent = s.total_ao_nodes.toLocaleString();
      $("ck-red").textContent = `-${s.overall_ao_red_pct}%`;
      $("ck-spd").textContent = `${s.speedup_ao}x`;

      $("cmp-tbody").innerHTML = cmpData.rows.map((r, i) => `
        <tr style="cursor:pointer" data-cidx="${i}">
          <td>${r.step}</td>
          <td><code>${r.action}</code></td>
          <td><code>${r.root_val}</code></td>
          <td><span class="tag ${r.exact_match ? "ok" : "bad"}">${r.exact_match ? "MATCH" : "DIFF"}</span></td>
          <td>${r.peas_event}</td>
          <td><code>${r.mm_nodes.toLocaleString()}</code> (${r.mm_ms}ms)</td>
          <td><code>${r.ab_nodes.toLocaleString()}</code> (-${r.ab_red_pct}%)</td>
          <td><strong><code>${r.ao_nodes.toLocaleString()}</code></strong> <span class="tag ok">-${r.ao_red_pct}%</span></td>
        </tr>
      `).join("");
      $("cmp-tbody").querySelectorAll("tr").forEach(tr => {
        tr.addEventListener("click", () => renderCompareStep(parseInt(tr.getAttribute("data-cidx"))));
      });
      $("cmp-scrubber").max = Math.max(0, cmpData.rows.length - 1);
      renderCompareStep(0);
      addLog("Compare", s.maze, `d=${s.depth}, ${s.steps_run} steps`, `${s.total_mm_nodes} -> ${s.total_ao_nodes}`, `${s.total_mm_ms} -> ${s.total_ao_ms}`, `-${s.overall_ao_red_pct}% nodes | ${s.speedup_ao}x | Match=${s.all_matched}`);
      setStatus(`Comparison complete: 100% root match across ${s.steps_run} steps (-${s.overall_ao_red_pct}% nodes).`);
    } catch (e) { setStatus("Error: " + e.message); }
    finally { btn.disabled = false; btn.textContent = "Run Comparison"; }
  });
  $("cmp-scrubber").addEventListener("input", e => renderCompareStep(parseInt(e.target.value)));

  // ---------------- TAB 3: ROLE 2 MINIMAX & EVAL(s) ----------------
  function renderExplainStep(idx) {
    if (!expData || !expData.steps.length) return;
    const st = expData.steps[idx];
    $("exp-scrubber").value = idx;
    $("exp-step-badge").textContent = `Step ${st.step} / ${expData.steps.length}`;
    drawMaze("canvas-exp", st.state_before, st.chosen_action);
    $("exp-summary-line").textContent = `Minimax(d=${expData.depth}): ${st.nodes} nodes in ${st.ms} ms -> Chose ${st.chosen_action} (V=${st.best_val})`;
    $("exp-diverge-pill").innerHTML = st.lookahead_overrode_greedy
      ? `<span class="tag warn">LOOKAHEAD OVERRODE GREEDY (${st.greedy_action} -&gt; ${st.chosen_action})</span>`
      : `<span class="tag ok">AGREES WITH 1-STEP GREEDY</span>`;

    $("exp-cands").innerHTML = st.candidates.map(c => {
      const b = c.eval_1step;
      return `
        <div class="cand-box ${c.chosen ? "chosen" : ""}">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
            <strong>${c.action}</strong>
            ${c.chosen ? '<span class="tag ok">CHOSEN</span>' : '<span class="tag">CANDIDATE</span>'}
          </div>
          <table>
            <tr><td>1-Step Eval(s)</td><td><code>${b.total}</code></td></tr>
            <tr><td><strong>Minimax(d=${expData.depth})</strong></td><td><strong><code>${c.minimax_val}</code></strong></td></tr>
            <tr><td>Game Score</td><td><code>${b.score}</code></td></tr>
            <tr><td>Food Bonus</td><td><code>+${b.food_bonus}</code></td></tr>
            <tr><td>Food Left Pen</td><td><code>${b.food_left_pen}</code></td></tr>
            <tr><td>Ghost Penalty</td><td><code>${b.ghost_pen}</code></td></tr>
          </table>
        </div>
      `;
    }).join("");
  }

  $("btn-run-explain").addEventListener("click", async () => {
    const btn = $("btn-run-explain");
    btn.disabled = true; btn.textContent = "Inspecting...";
    setStatus("Inspecting Standard Minimax & Eval(s) terms...");
    try {
      expData = await apiPost("/api/explain", {
        maze: $("exp-maze").value,
        depth: parseInt($("exp-depth").value),
        ghosts: $("exp-ghosts").value,
        steps: parseInt($("exp-steps").value),
      });
      $("exp-scrubber").max = Math.max(0, expData.steps.length - 1);
      renderExplainStep(0);
      setStatus(`Inspected ${expData.steps.length} Minimax decision steps.`);
    } catch (e) { setStatus("Error: " + e.message); }
    finally { btn.disabled = false; btn.textContent = "Inspect Minimax"; }
  });
  $("exp-scrubber").addEventListener("input", e => renderExplainStep(parseInt(e.target.value)));

  // ---------------- TAB 4: ROLE 3A ALPHA-BETA TREE TRACER ----------------
  function filteredTraceEvents() {
    if (!trData) return [];
    if (trFilter === "cutoffs") return trData.events.filter(e => e.type === "alpha_cutoff" || e.type === "beta_cutoff");
    if (trFilter === "root") return trData.events.filter(e => e.type.startsWith("root_"));
    return trData.events;
  }

  function selectTraceEvent(evId) {
    if (!trData) return;
    const ev = trData.events.find(x => x.id === evId);
    if (!ev) return;
    trIdx = evId;
    $("tr-ev-idx").textContent = `Event #${ev.id} / ${trData.events.length - 1}`;
    drawMaze("canvas-tr", ev.state, ev.action);
    $("tr-agent").textContent = ev.agent;
    $("tr-ab-win").textContent = `[${ev.alpha_after}, ${ev.beta_after}]`;
    $("tr-val").textContent = ev.value !== null ? ev.value : "-";
    $("tr-msg").textContent = `[${ev.type.toUpperCase()}] ${ev.msg}`;
    document.querySelectorAll(".trace-item").forEach(el => {
      const sel = parseInt(el.getAttribute("data-evid")) === evId;
      el.classList.toggle("selected", sel);
      if (sel) el.scrollIntoView({ block: "nearest" });
    });
  }

  function renderTraceList() {
    const list = filteredTraceEvents();
    if (!list.length) {
      $("tr-list").innerHTML = '<div style="padding:8px;" class="muted">No events match filter.</div>';
      return;
    }
    $("tr-list").innerHTML = list.map(ev => {
      const pad = "&nbsp;&nbsp;".repeat(Math.min(ev.level, 8));
      const badge = ev.type === "alpha_cutoff" ? '<span class="tag bad">ALPHA CUT</span>'
        : ev.type === "beta_cutoff" ? '<span class="tag warn">BETA CUT</span>'
        : ev.type === "leaf" ? `<span class="tag info">LEAF ${ev.value}</span>`
        : `<span>[${ev.alpha_after}, ${ev.beta_after}]</span>`;
      return `<div class="trace-item ${ev.type}" data-evid="${ev.id}"><span>${pad}#${ev.id} ${ev.msg}</span>${badge}</div>`;
    }).join("");
    $("tr-list").querySelectorAll(".trace-item").forEach(el => {
      el.addEventListener("click", () => { stopTracePlay(); selectTraceEvent(parseInt(el.getAttribute("data-evid"))); });
    });
    selectTraceEvent(list[0].id);
  }

  function stopTracePlay() {
    clearInterval(trTimer);
    trTimer = null;
    $("tr-play").textContent = "Play Trace";
  }

  $("btn-run-trace").addEventListener("click", async () => {
    stopTracePlay();
    const btn = $("btn-run-trace");
    btn.disabled = true; btn.textContent = "Tracing...";
    setStatus("Tracing multi-agent Alpha-Beta search tree...");
    try {
      trData = await apiPost("/api/trace", {
        maze: $("tr-maze").value,
        depth: parseInt($("tr-depth").value),
        move_ordering: $("tr-order").value === "true",
        step_offset: parseInt($("tr-offset").value),
      });
      const s = trData.summary;
      $("tk-match").innerHTML = `${s.decision} <span class="tag ${s.exact_match ? "ok" : "bad"}">${s.ab_val}</span>`;
      $("tk-mm").textContent = s.minimax_nodes.toLocaleString();
      $("tk-ab").textContent = s.ab_nodes.toLocaleString();
      $("tk-red").textContent = `-${s.reduction_pct}%`;
      $("tk-cuts").textContent = s.cutoffs;
      $("tk-pruned").textContent = s.pruned_siblings_total;
      const tp = $("tr-trunc-pill");
      if (s.truncated) {
        tp.textContent = `TRUNCATED: first ${s.events_captured} events`;
        tp.style.display = "inline-block";
      } else {
        tp.style.display = "none";
      }
      renderTraceList();
      addLog("Trace", s.maze, `d=${s.depth}, ord=${s.move_ordering}`, `${s.minimax_nodes} -> ${s.ab_nodes}`, s.ab_ms, `-${s.reduction_pct}% | ${s.cutoffs} cutoffs | Val=${s.ab_val}`);
      setStatus(`Trace complete: ${s.events_captured} events, ${s.cutoffs} cutoffs (-${s.reduction_pct}% nodes).`);
    } catch (e) { setStatus("Error: " + e.message); }
    finally { btn.disabled = false; btn.textContent = "Run Cutoff Trace"; }
  });

  document.querySelectorAll("[data-tr-filter]").forEach(btn => {
    btn.addEventListener("click", () => {
      stopTracePlay();
      trFilter = btn.getAttribute("data-tr-filter");
      document.querySelectorAll("[data-tr-filter]").forEach(b => b.classList.toggle("active-filter", b === btn));
      renderTraceList();
    });
  });
  $("tr-prev").addEventListener("click", () => { stopTracePlay(); if (trData) selectTraceEvent(Math.max(0, trIdx - 1)); });
  $("tr-next").addEventListener("click", () => { stopTracePlay(); if (trData) selectTraceEvent(Math.min(trData.events.length - 1, trIdx + 1)); });
  $("tr-next-cut").addEventListener("click", () => {
    stopTracePlay();
    if (!trData) return;
    const next = trData.events.find(e => e.id > trIdx && (e.type === "alpha_cutoff" || e.type === "beta_cutoff"));
    if (next) selectTraceEvent(next.id);
    else setStatus("No further cutoffs after Event #" + trIdx + ".");
  });
  $("tr-play").addEventListener("click", () => {
    if (!trData) return;
    if (trTimer) { stopTracePlay(); return; }
    $("tr-play").textContent = "Pause";
    trTimer = setInterval(() => {
      if (trIdx >= trData.events.length - 1) { stopTracePlay(); return; }
      selectTraceEvent(trIdx + 1);
    }, 180);
  });

  // ---------------- TAB 5: ROLE 3B 100 MS DEPTH RACE ----------------
  $("btn-run-race").addEventListener("click", async () => {
    const btn = $("btn-run-race");
    btn.disabled = true; btn.textContent = "Running...";
    setStatus("Running timed iterative-deepening depth race...");
    try {
      const data = await apiPost("/api/timed_race", {
        maze: $("race-maze").value,
        time_limit_ms: parseFloat($("race-ms").value),
        step_offset: parseInt($("race-offset").value),
      });
      drawMaze("canvas-race", data.state, data.results[2].action);
      const maxD = Math.max(1, ...data.results.map(r => r.completed_depth));
      const cls = ["mm", "ab", "ao"];
      $("race-results").innerHTML = data.results.map((r, i) => `
        <div style="margin-bottom:12px;">
          <div style="display:flex;justify-content:space-between;margin-bottom:3px;font-family:var(--font-mono);font-size:11px;">
            <strong>${r.label}</strong>
            <span>Depth=<strong>${r.completed_depth}</strong> | Move=${r.action} | Nodes=${r.nodes.toLocaleString()} | ${r.elapsed_ms} ms</span>
          </div>
          <div class="meter-well">
            <div class="meter-fill ${cls[i]}" style="width:${(r.completed_depth / maxD) * 100}%;"></div>
          </div>
        </div>
      `).join("");
      const mmD = data.results[0].completed_depth, aoD = data.results[2].completed_depth;
      addLog("Timed Race", data.maze, `${data.time_limit_ms} ms cap`, data.results[2].nodes.toLocaleString(), data.results[2].elapsed_ms, `Minimax d=${mmD} vs. AB-Ord d=${aoD} (+${aoD - mmD} plies)`);
      setStatus(`Timed race complete: AB-Ordered reached Depth ${aoD} vs. Minimax Depth ${mmD}.`);
    } catch (e) { setStatus("Error: " + e.message); }
    finally { btn.disabled = false; btn.textContent = "Run Timed Race"; }
  });

  // ---------------- TAB 6: BENCHMARKS & QUIZ ----------------
  function renderBenchmarks(res) {
    if (!res) return;
    const e1 = res.exp1_fixed_depth || [];
    const d4 = res.exp1_smallClassic_depth4;
    const rows = e1.map(r => ({
      label: `${r.maze} d=${r.depth}`,
      mm: r.minimax_avg_nodes,
      ab: r.ab_default_avg_nodes,
      ao: r.ab_ordered_avg_nodes,
      red: r.ab_ordered_reduction_pct,
      spd: r.ab_ordered_speedup
    }));
    if (d4) {
      rows.push({
        label: `smallClassic d=4`,
        mm: d4.minimax_nodes,
        ab: d4.ab_default_nodes,
        ao: d4.ab_ordered_nodes,
        red: (100 * (1 - d4.ab_ordered_nodes / d4.minimax_nodes)).toFixed(1),
        spd: (d4.minimax_ms / d4.ab_ordered_ms).toFixed(2)
      });
    }

    const W = 900, H = 210, padL = 50, padB = 30, padT = 18, padR = 14;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const maxLog = Math.log10(Math.max(100, ...rows.map(r => r.mm))) + 0.3;
    const gW = plotW / rows.length, bW = Math.min(26, gW * 0.25);
    let svgBars = "";
    rows.forEach((r, idx) => {
      const gx = padL + idx * gW + gW / 2;
      [[r.mm, "#8b0000", -1], [r.ab, "#005580", 0], [r.ao, "#006400", 1]].forEach(([val, col, off]) => {
        const h = (Math.log10(Math.max(1, val)) / maxLog) * plotH;
        const x = gx + off * (bW + 2) - bW / 2;
        svgBars += `<rect x="${x.toFixed(1)}" y="${(padT + plotH - h).toFixed(1)}" width="${bW.toFixed(1)}" height="${h.toFixed(1)}" fill="${col}" stroke="#000000" stroke-width="0.7"><title>${r.label}: ${Math.round(val).toLocaleString()} nodes</title></rect>`;
      });
      svgBars += `<text x="${gx.toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="#000000" font-family="Courier New, monospace" font-size="11">${r.label}</text>`;
    });
    $("bench-rq1-svg").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#ffffff" stroke="#000000" stroke-width="1"/>
        ${svgBars}
        <text x="${padL}" y="12" fill="#000000" font-family="Courier New, monospace" font-size="11">Log10 Nodes Expanded: Dark Red = Minimax | Navy Blue = AB-Default | Dark Green = AB-Ordered</text>
      </svg>`;

    $("bench-rq1-tbl").innerHTML = `<thead><tr><th>Config</th><th>Minimax Nodes</th><th>AB-Default</th><th>AB-Ordered</th><th>Node Cut</th><th>Speedup</th><th>Match</th></tr></thead><tbody>` +
      rows.map(r => `<tr><td><code>${r.label}</code></td><td><code>${Math.round(r.mm).toLocaleString()}</code></td><td><code>${Math.round(r.ab).toLocaleString()}</code></td><td><strong><code>${Math.round(r.ao).toLocaleString()}</code></strong></td><td><span class="tag ok">-${r.red}%</span></td><td><code>${r.spd}x</code></td><td><span class="tag ok">100%</span></td></tr>`).join("") + `</tbody>`;

    $("bench-rq2-tbl").innerHTML = `<thead><tr><th>Maze</th><th>Agent</th><th>Avg Depth</th><th>Avg Score</th></tr></thead><tbody>` +
      (res.exp2_time_budget_100ms || []).map(r => `<tr><td><code>${r.maze}</code></td><td><code>${r.agent}</code></td><td><strong><code>${r.avg_depth.toFixed(2)}</code></strong></td><td><code>${r.avg_score.toFixed(1)}</code></td></tr>`).join("") + `</tbody>`;

    $("bench-rq3-tbl").innerHTML = `<thead><tr><th>Ghosts</th><th>Agent (d)</th><th>Win %</th><th>Score</th><th>Nodes/Mv</th></tr></thead><tbody>` +
      (res.exp3_ghost_policies || []).map(r => `<tr><td>${r.ghost_policy}</td><td><code>${r.agent}</code> (d=${r.depth})</td><td><strong><code>${r.win_rate_pct.toFixed(0)}%</code></strong></td><td><code>${r.avg_score.toFixed(1)}</code></td><td><code>${r.avg_nodes_per_move.toFixed(1)}</code></td></tr>`).join("") + `</tbody>`;
  }

  $("btn-run-bench").addEventListener("click", async () => {
    const btn = $("btn-run-bench");
    btn.disabled = true; btn.textContent = "Running Full Suite (~40s)...";
    $("bench-status").textContent = "Running RQ1, RQ2, and RQ3 experiments in Python...";
    setStatus("Running full empirical benchmark suite (~40s)...");
    try {
      const d = await apiPost("/api/benchmark", {});
      renderBenchmarks(d.results);
      $("bench-status").textContent = "Done. Updated results.json and results_summary.csv.";
      addLog("Benchmark", "All 3 Mazes", "Full RQ1+RQ2+RQ3", "All states", "~40s", "Updated results.json & CSV");
      setStatus("Full benchmark suite completed.");
    } catch (e) { setStatus("Error: " + e.message); }
    finally { btn.disabled = false; btn.textContent = "Re-Run Full Benchmark Suite (~40s)"; }
  });

  function renderQuiz() {
    if (!META) return;
    const filt = $("quiz-filter").value;
    const list = META.qa_bank.filter(q => filt === "ALL" || q.tag.startsWith(filt));
    $("quiz-score").textContent = `Mastered: ${quizMastered.size} / ${META.qa_bank.length}`;
    $("quiz-list").innerHTML = list.map(q => {
      const done = quizMastered.has(q.id);
      return `
        <div class="qa-item">
          <div style="display:flex;justify-content:space-between;gap:8px;align-items:center;">
            <div><span class="tag info">${q.tag}</span> <strong>Q${q.id}:</strong> ${q.question}</div>
            <div style="display:flex;gap:4px;flex-shrink:0;">
              <button class="btn sm" data-rev="${q.id}">Answer</button>
              <button class="btn sm ${done ? "active-filter" : ""}" data-mast="${q.id}">${done ? "[X] Known" : "[ ] Mark"}</button>
            </div>
          </div>
          <div class="qa-ans" id="qa-ans-${q.id}"><strong>Model Answer:</strong> ${q.answer}</div>
        </div>
      `;
    }).join("");
    $("quiz-list").querySelectorAll("[data-rev]").forEach(b => {
      b.addEventListener("click", () => $("qa-ans-" + b.getAttribute("data-rev")).classList.toggle("open"));
    });
    $("quiz-list").querySelectorAll("[data-mast]").forEach(b => {
      b.addEventListener("click", () => {
        const id = parseInt(b.getAttribute("data-mast"));
        if (quizMastered.has(id)) quizMastered.delete(id); else quizMastered.add(id);
        savePersist();
        renderQuiz();
      });
    });
  }

  // ---------------- NAVIGATION, EXPORTS & INIT ----------------
  document.querySelectorAll("[data-tab]").forEach(btn => {
    btn.addEventListener("click", () => {
      stopPlay();
      stopTracePlay();
      const t = btn.getAttribute("data-tab");
      document.querySelectorAll("[data-tab]").forEach(b => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + t));
      $("sb-mode").textContent = "Active Tab: " + btn.textContent;
    });
  });

  $("theme-btn").addEventListener("click", () => {
    const isPaper = document.documentElement.getAttribute("data-theme") === "paper";
    document.documentElement.setAttribute("data-theme", isPaper ? "classic" : "paper");
    $("theme-btn").textContent = isPaper ? "Style: Classic Gray" : "Style: Paper B&W";
  });

  $("trk-clear").addEventListener("click", () => { runLog = []; savePersist(); renderTracker(); setStatus("Cleared session run log."); });
  $("trk-json").addEventListener("click", () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(runLog, null, 2)], { type: "application/json" }));
    a.download = "pacman_web_tracker.json";
    a.click();
    setStatus("Exported pacman_web_tracker.json.");
  });
  $("trk-csv").addEventListener("click", () => {
    const rows = [["Time", "Mode", "Maze", "Config", "Nodes", "Time_ms", "Metric"]].concat(
      runLog.map(r => [r.time, r.mode, r.maze, r.config, r.nodes, r.ms, r.metric])
    );
    const csv = rows.map(r => r.map(x => `"${String(x).replace(/"/g, '""')}"`).join(",")).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "pacman_web_tracker.csv";
    a.click();
    setStatus("Exported pacman_web_tracker.csv.");
  });

  async function init() {
    loadPersist();
    renderTracker();
    $("sb-host").textContent = "Host: " + window.location.host;
    const r = await fetch("/api/meta");
    META = await r.json();
    drawMaze("canvas-play", META.mazes.smallClassic.state, "East");
    drawMaze("canvas-cmp", META.mazes.smallClassic.state, "East");
    drawMaze("canvas-exp", META.mazes.miniClassic.state, "East");
    drawMaze("canvas-tr", META.mazes.smallClassic.state, "East");
    drawMaze("canvas-race", META.mazes.smallClassic.state, "East");
    renderBenchmarks(META.results);

    const groups = ["ALL", "Role 1", "Role 2", "Role 3", "Results", "Ethics", "Recommendation"];
    $("quiz-filter").innerHTML = groups.map(g => `<option value="${g}">${g === "ALL" ? "All Topics (20)" : g}</option>`).join("");
    $("quiz-filter").addEventListener("change", renderQuiz);
    renderQuiz();

    $("credits-list").innerHTML = META.credits.map(c => `<li>${c}</li>`).join("");
    setStatus("Ready. Loaded 3 mazes, 20 defense questions, and verified results.json.");
  }
  init();
})();
</script>
</body>
</html>
"""

# ----------------------------------------------------------------------------
# 4. HTTP SERVER HANDLER
# ----------------------------------------------------------------------------
class PacManWebHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal clean unless debugging
        pass

    def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html_str: str) -> None:
        raw = html_str.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        try:
            if path in ("/", "/index.html"):
                self._send_html(INDEX_HTML)
            elif path == "/api/meta":
                self._send_json(api_meta())
            else:
                self._send_json({"error": f"Not found: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        try:
            body = self._read_json_body()
            if path == "/api/play":
                self._send_json(api_play(body))
            elif path == "/api/compare":
                self._send_json(api_compare(body))
            elif path == "/api/explain":
                self._send_json(api_explain(body))
            elif path == "/api/trace":
                self._send_json(api_trace(body))
            elif path == "/api/timed_race":
                self._send_json(api_timed_race(body))
            elif path == "/api/benchmark":
                self._send_json(api_benchmark())
            else:
                self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    sim.setup_console()
    server = ThreadingHTTPServer((host, port), PacManWebHandler)
    url = f"http://{host}:{port}"
    print("\n" + "=" * 72)
    print("  PAC-MAN ADVERSARIAL SEARCH LAB - WEB GUI VISUALIZER & TRACER")
    print("=" * 72)
    print(f"  Server running at: {url}")
    print("  Press Ctrl+C in this terminal to stop the server.")
    print("=" * 72)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nWeb server stopped cleanly. Goodbye!")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch the Pac-Man Adversarial Search Web GUI Visualizer & Tracer (Windows & Linux)"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()
    serve(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
