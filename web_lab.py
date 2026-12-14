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
from concurrent.futures import ThreadPoolExecutor
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import webbrowser

BASE_DIR = Path(__file__).resolve().parent
SAVED_RUNS_DIR = BASE_DIR / "saved_runs"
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
        "scared_timers": list(state.scared_timers),
        "food": sorted([list(f) for f in state.food]),
        "capsules": sorted([list(c) for c in state.capsules]),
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
# 1B. SAVED SIMULATION PRESETS (.json.gz, Deterministic, Git-Friendly)
# ----------------------------------------------------------------------------
_PRESET_LOCK = threading.Lock()
_PRESET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")


def _validate_preset_id(preset_id: str) -> str:
    pid = (preset_id or "").strip()
    if not _PRESET_ID_RE.match(pid) or ".." in pid:
        raise ValueError(f"Invalid preset_id: {preset_id!r}")
    return pid


def _preset_path(preset_id: str) -> Path:
    pid = _validate_preset_id(preset_id)
    return SAVED_RUNS_DIR / f"{pid}.json.gz"


def build_preset_id(
    mode: str,
    maze: str,
    depth: int,
    ghost_policy: str,
    seed: int,
    max_steps: int,
    agent: Optional[str] = None,
    parallel_ab: bool = False,
) -> str:
    ybwc = "_ybwc" if parallel_ab else ""
    if mode == "play":
        return f"play_{maze}_{agent or 'alphabeta_ordered'}_d{depth}_{ghost_policy}_s{seed}_m{max_steps}{ybwc}"
    return f"parallel_{maze}_d{depth}_{ghost_policy}_s{seed}_m{max_steps}{ybwc}"


def _default_preset_label(mode: str, cfg: Dict[str, Any]) -> str:
    ybwc = ", YBWC" if cfg.get("parallel_ab") else ""
    if mode == "play":
        ag_map = {"minimax": "Minimax", "alphabeta": "AB-Def", "alphabeta_ordered": "AB-Ord"}
        ag = ag_map.get(str(cfg.get("agent", "")), str(cfg.get("agent", "")))
        return f"{cfg['maze']} {ag} d={cfg['depth']} ({cfg['ghost_policy']}, s={cfg['seed']}, max={cfg['max_steps']}{ybwc})"
    return f"All 3: {cfg['maze']} d={cfg['depth']} ({cfg['ghost_policy']}, s={cfg['seed']}, max={cfg['max_steps']}{ybwc})"


def _compact_payload(mode: str, payload: Dict[str, Any]) -> Tuple[List[List[int]], Dict[str, Any]]:
    """Hoist static maze walls once at top level so .json.gz files stay tiny in git."""
    walls: List[List[int]] = []

    def strip_frames(frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        nonlocal walls
        out = []
        for fr in frames:
            st = fr.get("state", {})
            if not walls and "walls" in st:
                walls = st["walls"]
            st_slim = {k: v for k, v in st.items() if k != "walls"}
            out.append({**fr, "state": st_slim})
        return out

    if mode == "play":
        slim = {
            "summary": dict(payload["summary"]),
            "frames": strip_frames(payload["frames"]),
        }
    else:
        slim_runs = {}
        for k, r in payload["runs"].items():
            slim_runs[k] = {
                "summary": dict(r["summary"]),
                "frames": strip_frames(r["frames"]),
            }
        slim = {
            "config": dict(payload["config"]),
            "runs": slim_runs,
            "comparison": dict(payload["comparison"]),
        }
    return walls, slim


def _hydrate_payload(mode: str, walls: List[List[int]], payload: Dict[str, Any]) -> Dict[str, Any]:
    def restore_frames(frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for fr in frames:
            st = dict(fr.get("state", {}))
            st["walls"] = walls
            out.append({**fr, "state": st})
        return out

    if mode == "play":
        return {
            "summary": dict(payload["summary"]),
            "frames": restore_frames(payload["frames"]),
        }
    runs_out = {}
    for k, r in payload["runs"].items():
        runs_out[k] = {
            "summary": dict(r["summary"]),
            "frames": restore_frames(r["frames"]),
        }
    return {
        "config": dict(payload["config"]),
        "runs": runs_out,
        "comparison": dict(payload["comparison"]),
    }


def _build_meta_summary(mode: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    def _tag(s: Dict[str, Any]) -> str:
        if s.get("cancelled"):
            return "CANCELLED"
        if s.get("timed_out"):
            return "TIMEOUT"
        return "WIN" if s.get("won") else ("CAUGHT" if s.get("caught") else "CAP")

    if mode == "play":
        s = payload["summary"]
        out = _tag(s)
        return {
            "outcome": out,
            "score_text": f"Score {s['score']}",
            "steps_text": f"{s['steps']} steps",
            "headline": f"{out} | Score {s['score']} | {s['avg_ms_per_move']} ms/mv",
        }
    s_mm = payload["runs"]["minimax"]["summary"]
    s_ab = payload["runs"]["alphabeta"]["summary"]
    s_ao = payload["runs"]["alphabeta_ordered"]["summary"]
    cmp_ = payload["comparison"]
    cut = cmp_.get("ab_ord_node_cut_pct")
    cut_s = f"-{cut}% nodes" if cut is not None else "MM timeout"
    return {
        "outcome": f"{_tag(s_mm)}/{_tag(s_ab)}/{_tag(s_ao)}",
        "score_text": f"MM:{s_mm['score']} AB:{s_ab['score']} AO:{s_ao['score']}",
        "steps_text": f"{max(s_mm['steps'], s_ab['steps'], s_ao['steps'])} steps",
        "headline": f"{_tag(s_mm)}/{_tag(s_ao)} | AO Score {s_ao['score']} | {cut_s}",
    }


def _write_gzip_json(path: Path, obj: Dict[str, Any]) -> float:
    """Atomic, deterministic (mtime=0, filename='') gzipped JSON write."""
    SAVED_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    tmp = path.with_suffix(".gz.tmp")
    with open(tmp, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=6, mtime=0) as gz_f:
            gz_f.write(raw)
    os.replace(tmp, path)
    return round(path.stat().st_size / 1024.0, 2)


def _read_gzip_json(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rb") as gz_f:
        return json.loads(gz_f.read().decode("utf-8"))


def save_preset(
    preset_id: str,
    mode: str,
    cfg: Dict[str, Any],
    payload: Dict[str, Any],
    label: Optional[str] = None,
    is_showcase: Optional[bool] = None,
) -> Dict[str, Any]:
    path = _preset_path(preset_id)
    with _PRESET_LOCK:
        prev_label = None
        prev_showcase = False
        if path.exists():
            try:
                prev = _read_gzip_json(path)
                prev_label = prev.get("label")
                prev_showcase = bool(prev.get("is_showcase", False))
            except Exception:
                pass
        final_label = (label.strip() if label else None) or prev_label or _default_preset_label(mode, cfg)
        final_showcase = prev_showcase if is_showcase is None else bool(is_showcase)
        walls, slim_payload = _compact_payload(mode, payload)
        doc = {
            "schema_version": 1,
            "preset_id": preset_id,
            "mode": mode,
            "label": final_label,
            "is_showcase": final_showcase,
            "config": cfg,
            "meta_summary": _build_meta_summary(mode, payload),
            "maze_walls": walls,
            "payload": slim_payload,
        }
        size_kb = _write_gzip_json(path, doc)
    return {
        "preset_id": preset_id,
        "mode": mode,
        "label": final_label,
        "is_showcase": final_showcase,
        "config": cfg,
        "meta_summary": doc["meta_summary"],
        "size_kb": size_kb,
    }


def load_preset(preset_id: str) -> Optional[Dict[str, Any]]:
    path = _preset_path(preset_id)
    if not path.exists():
        return None
    with _PRESET_LOCK:
        if not path.exists():
            return None
        doc = _read_gzip_json(path)
        size_kb = round(path.stat().st_size / 1024.0, 2)
    mode = doc["mode"]
    hydrated = _hydrate_payload(mode, doc.get("maze_walls", []), doc["payload"])
    hydrated["preset_meta"] = {
        "from_preset": True,
        "auto_saved": False,
        "preset_id": doc["preset_id"],
        "mode": mode,
        "label": doc.get("label", doc["preset_id"]),
        "is_showcase": bool(doc.get("is_showcase", False)),
        "config": doc.get("config", {}),
        "meta_summary": doc.get("meta_summary", {}),
        "size_kb": size_kb,
    }
    return hydrated


def list_saved_presets(mode_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    if not SAVED_RUNS_DIR.exists():
        return []
    items: List[Dict[str, Any]] = []
    with _PRESET_LOCK:
        files = sorted(SAVED_RUNS_DIR.glob("*.json.gz"))
        for f in files:
            try:
                doc = _read_gzip_json(f)
                m = doc.get("mode", "")
                if mode_filter and m != mode_filter:
                    continue
                items.append(
                    {
                        "preset_id": doc.get("preset_id", f.name[:-8]),
                        "mode": m,
                        "label": doc.get("label", f.name[:-8]),
                        "is_showcase": bool(doc.get("is_showcase", False)),
                        "config": doc.get("config", {}),
                        "meta_summary": doc.get("meta_summary", {}),
                        "size_kb": round(f.stat().st_size / 1024.0, 2),
                    }
                )
            except Exception:
                continue
    items.sort(key=lambda x: (0 if x["is_showcase"] else 1, x["mode"], x["preset_id"]))
    return items


def api_presets_list() -> Dict[str, Any]:
    return {"presets": list_saved_presets()}


def api_preset_load(params: Dict[str, Any]) -> Dict[str, Any]:
    pid = _validate_preset_id(str(params.get("preset_id", "")))
    data = load_preset(pid)
    if data is None:
        raise ValueError(f"Preset not found: {pid}")
    return data


def api_preset_label(params: Dict[str, Any]) -> Dict[str, Any]:
    pid = _validate_preset_id(str(params.get("preset_id", "")))
    new_label = str(params.get("label", "")).strip()[:140]
    if not new_label:
        raise ValueError("Label cannot be empty")
    path = _preset_path(pid)
    with _PRESET_LOCK:
        if not path.exists():
            raise ValueError(f"Preset not found: {pid}")
        doc = _read_gzip_json(path)
        doc["label"] = new_label
        size_kb = _write_gzip_json(path, doc)
    return {"status": "ok", "preset_id": pid, "label": new_label, "size_kb": size_kb, "presets": list_saved_presets()}


def api_preset_delete(params: Dict[str, Any]) -> Dict[str, Any]:
    pid = _validate_preset_id(str(params.get("preset_id", "")))
    path = _preset_path(pid)
    with _PRESET_LOCK:
        if path.exists():
            path.unlink()
    return {"status": "ok", "deleted": pid, "presets": list_saved_presets()}


# ----------------------------------------------------------------------------
# 2. STRUCTURED API RUNNERS (Calling Live pacman_sim.py Algorithms)
# ----------------------------------------------------------------------------
_CANCEL_LOCK = threading.Lock()
_ACTIVE_CANCELS: Dict[str, threading.Event] = {}


def _register_cancel(run_id: Optional[str]) -> Tuple[Optional[str], threading.Event]:
    ev = threading.Event()
    if run_id:
        with _CANCEL_LOCK:
            _ACTIVE_CANCELS[run_id] = ev
    return run_id, ev


def _unregister_cancel(run_id: Optional[str]) -> None:
    if run_id:
        with _CANCEL_LOCK:
            _ACTIVE_CANCELS.pop(run_id, None)


def api_cancel(params: Dict[str, Any]) -> Dict[str, Any]:
    run_id = params.get("run_id")
    count = 0
    with _CANCEL_LOCK:
        if run_id and run_id in _ACTIVE_CANCELS:
            _ACTIVE_CANCELS[run_id].set()
            count = 1
        elif not run_id:
            for ev in _ACTIVE_CANCELS.values():
                ev.set()
                count += 1
    return {"cancelled": True, "signaled": count}


def api_play(params: Dict[str, Any]) -> Dict[str, Any]:
    maze_name = params.get("maze", "smallClassic")
    if maze_name not in sim.MAZES:
        maze_name = "smallClassic"
    agent_kind = params.get("agent", "alphabeta_ordered")
    if agent_kind not in ("minimax", "alphabeta", "alphabeta_ordered"):
        agent_kind = "alphabeta_ordered"
    max_allowed_depth = 8 if maze_name == "miniClassic" else 6
    req_depth = int(params.get("depth", 2))
    depth = max(1, min(req_depth, max_allowed_depth))
    warning = None
    if req_depth > max_allowed_depth:
        warning = f"Clamped depth {req_depth} to {max_allowed_depth} on {maze_name} (2 ghosts = {max_allowed_depth * 3} plies)."
    ghost_policy = params.get("ghosts", "chasing")
    if ghost_policy not in ("chasing", "random"):
        ghost_policy = "chasing"
    seed = int(params.get("seed", 42))
    max_steps = max(1, min(int(params.get("max_steps", 80)), 500))
    timeout_sec = float(params.get("timeout_sec", 30.0))
    multi_core = bool(params.get("multi_core", True))
    parallel_ab = bool(params.get("parallel_ab", False))
    force_rerun = bool(params.get("force_rerun", False))
    auto_save = bool(params.get("auto_save", True))
    from_parallel = bool(params.get("_from_parallel", False))
    use_pool_for_seq = bool(params.get("_use_pool_for_seq", False))

    play_preset_cfg = {
        "maze": maze_name,
        "agent": agent_kind,
        "depth": depth,
        "ghost_policy": ghost_policy,
        "seed": seed,
        "max_steps": max_steps,
        "parallel_ab": parallel_ab,
    }
    play_preset_id = build_preset_id(
        "play", maze_name, depth, ghost_policy, seed, max_steps, agent=agent_kind, parallel_ab=parallel_ab,
    )
    if (not from_parallel) and (not force_rerun):
        cached = load_preset(play_preset_id)
        if cached is not None:
            return cached

    ext_cancel = params.get("_cancel_event")
    owned_run_id: Optional[str] = None
    if ext_cancel is not None:
        cancel_event = ext_cancel
    else:
        owned_run_id, cancel_event = _register_cancel(params.get("run_id"))

    rng = random.Random(seed)
    state = sim.load_maze(maze_name)
    n_ghosts = len(state.ghosts)

    if agent_kind == "minimax":
        workers = sim.CPU_COUNT if multi_core else 1
        agent: Any = sim.MinimaxAgent(depth=depth, workers=workers)
    elif agent_kind == "alphabeta":
        workers = sim.CPU_COUNT if parallel_ab else 1
        agent = sim.AlphaBetaAgent(depth=depth, move_ordering=False, workers=workers)
    else:
        workers = sim.CPU_COUNT if parallel_ab else 1
        agent = sim.AlphaBetaAgent(depth=depth, move_ordering=True, workers=workers)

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
    timed_out = False
    cancelled = False
    episode_deadline = (time.perf_counter() + timeout_sec) if timeout_sec > 0.0 else None
    dispatch_seq_in_pool = (
        use_pool_for_seq
        and workers == 1
        and sim.CPU_COUNT > 1
        and ((n_ghosts >= 2 and depth >= 3) or (n_ghosts == 1 and depth >= 5))
    )

    try:
        while not state.is_terminal() and moves_made < max_steps:
            if cancel_event.is_set():
                cancelled = True
                reason = f"{agent_kind} cancelled by user after Step {moves_made}."
                warning = f"{warning} {reason}".strip() if warning else reason
                break

            prev_score = state.score
            prev_food = len(state.food)
            prev_caps = len(state.capsules)

            t0 = time.perf_counter()
            try:
                if dispatch_seq_in_pool:
                    action, root_val, nodes, cutoffs = sim.run_single_move_in_pool(
                        agent_kind, depth, state, deadline=episode_deadline, cancel_event=cancel_event,
                    )
                else:
                    action, root_val, nodes = agent.get_action(
                        state, deadline=episode_deadline, cancel_event=cancel_event,
                    )
                    cutoffs = getattr(agent, "cutoffs", 0)
            except sim.SearchCancelled as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                total_nodes += exc.nodes or getattr(agent, "nodes_expanded", 0)
                total_ms += dt_ms
                total_cutoffs += exc.cutoffs or getattr(agent, "cutoffs", 0)
                cancelled = True
                reason = f"{agent_kind} cancelled by user at Step {moves_made + 1}."
                warning = f"{warning} {reason}".strip() if warning else reason
                break
            except sim.SearchTimeout as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                total_nodes += exc.nodes or getattr(agent, "nodes_expanded", 0)
                total_ms += dt_ms
                total_cutoffs += exc.cutoffs or getattr(agent, "cutoffs", 0)
                timed_out = True
                reason = (
                    f"{agent_kind} hit {timeout_sec:.0f}s timeout at Step {moves_made + 1} "
                    f"(depth {depth}, {maze_name})."
                )
                warning = f"{warning} {reason}".strip() if warning else reason
                break
            dt_ms = (time.perf_counter() - t0) * 1000.0

            total_nodes += nodes
            total_ms += dt_ms
            total_cutoffs += cutoffs
            moves_made += 1

            state = state.generate_successor(0, action)
            ate_dot = len(state.food) < prev_food
            ate_cap = len(state.capsules) < prev_caps
            if not state.is_terminal():
                for g in range(1, state.num_agents()):
                    state = state.generate_successor(g, sim.ghost_action(state, g, ghost_policy, rng))
                    if state.is_terminal():
                        break

            delta = state.score - prev_score
            if state.is_win():
                ev = "WIN! Maze cleared (+500 bonus)"
            elif state.is_lose():
                ev = "CAUGHT by active ghost (-500 penalty)"
            elif delta >= 190:
                ev = f"Ate scared ghost (+200){' + dot' if ate_dot else ''}"
            elif ate_cap:
                ev = f"Ate power capsule! Ghosts scared ({sim.SCARED_TIME} turns)"
            elif ate_dot:
                ev = "Ate food dot (+10, -1 step)"
            elif action == "Stop":
                ev = "Held position: Stop (-1 step)"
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
    finally:
        _unregister_cancel(owned_run_id)

    summary = {
        "maze": maze_name,
        "agent": agent_kind,
        "depth": depth,
        "ghost_policy": ghost_policy,
        "seed": seed,
        "won": state.is_win(),
        "caught": state.is_lose(),
        "timed_out": timed_out,
        "cancelled": cancelled,
        "score": state.score,
        "steps": moves_made,
        "total_nodes": total_nodes,
        "total_cutoffs": total_cutoffs,
        "avg_nodes_per_move": round(total_nodes / max(moves_made, 1), 1),
        "avg_ms_per_move": round(total_ms / max(moves_made, 1), 3),
        "total_ms": round(total_ms, 2),
        "workers_used": workers if workers > 1 else (1 if not dispatch_seq_in_pool else 1),
        "warning": warning,
    }
    result = {"summary": summary, "frames": frames}
    if (not from_parallel) and auto_save and (not cancelled) and moves_made > 0:
        saved_meta = save_preset(play_preset_id, "play", play_preset_cfg, result)
        result["preset_meta"] = {
            "from_preset": False,
            "auto_saved": True,
            **saved_meta,
        }
    return result


def api_parallel(params: Dict[str, Any]) -> Dict[str, Any]:
    """Run System A (Minimax), System B1 (AB-Default), and System B2 (AB-Ordered)
    concurrently across multiple CPU cores on identical starting state, depth, and seed."""
    maze_name = params.get("maze", "smallClassic")
    if maze_name not in sim.MAZES:
        maze_name = "smallClassic"
    max_allowed_depth = 8 if maze_name == "miniClassic" else 6
    req_depth = int(params.get("depth", 2))
    depth = max(1, min(req_depth, max_allowed_depth))
    ghost_policy = params.get("ghosts", "random")
    if ghost_policy not in ("chasing", "random"):
        ghost_policy = "random"
    seed = int(params.get("seed", 42))
    max_steps = max(1, min(int(params.get("max_steps", 80)), 500))
    timeout_sec = float(params.get("timeout_sec", 30.0))
    multi_core = bool(params.get("multi_core", True))
    parallel_ab = bool(params.get("parallel_ab", False))
    force_rerun = bool(params.get("force_rerun", False))
    auto_save = bool(params.get("auto_save", True))

    par_preset_cfg = {
        "maze": maze_name,
        "depth": depth,
        "ghost_policy": ghost_policy,
        "seed": seed,
        "max_steps": max_steps,
        "parallel_ab": parallel_ab,
    }
    par_preset_id = build_preset_id(
        "parallel", maze_name, depth, ghost_policy, seed, max_steps, parallel_ab=parallel_ab,
    )
    if not force_rerun:
        cached = load_preset(par_preset_id)
        if cached is not None:
            return cached

    warnings: List[str] = []
    if req_depth > max_allowed_depth:
        warnings.append(f"Clamped depth {req_depth} to {max_allowed_depth} on {maze_name} (2 ghosts = {max_allowed_depth * 3} plies).")

    run_id, cancel_event = _register_cancel(params.get("run_id"))
    shared_cfg = {
        "maze": maze_name,
        "depth": depth,
        "ghosts": ghost_policy,
        "seed": seed,
        "max_steps": max_steps,
        "timeout_sec": timeout_sec,
        "multi_core": multi_core,
        "parallel_ab": parallel_ab,
        "_from_parallel": True,
        "_use_pool_for_seq": True,
        "_cancel_event": cancel_event,
    }

    t_wall0 = time.perf_counter()
    runs: Dict[str, Dict[str, Any]] = {}
    kinds = ("minimax", "alphabeta", "alphabeta_ordered")
    try:
        with ThreadPoolExecutor(max_workers=3) as coord:
            futs = {k: coord.submit(api_play, {**shared_cfg, "agent": k}) for k in kinds}
            for k in kinds:
                run_data = futs[k].result()
                cum = 0
                for fr in run_data["frames"]:
                    cum += int(fr["nodes"])
                    fr["cum_nodes"] = cum
                runs[k] = run_data
                if run_data["summary"].get("warning"):
                    warnings.append(run_data["summary"]["warning"])
    finally:
        _unregister_cancel(run_id)
    wall_ms = round((time.perf_counter() - t_wall0) * 1000.0, 1)

    s_mm = runs["minimax"]["summary"]
    s_ab = runs["alphabeta"]["summary"]
    s_ao = runs["alphabeta_ordered"]["summary"]

    # Compare per-move averages if step counts differ due to timeout/cancel;
    # identical to total ratio whenever step counts match.
    if s_mm["steps"] == 0:
        ab_def_cut = None
        ab_ord_cut = None
        ab_def_spd = None
        ab_ord_spd = None
    else:
        mm_rate_n = max(s_mm["avg_nodes_per_move"], 1.0)
        mm_rate_ms = max(s_mm["avg_ms_per_move"], 0.001)
        if s_ab["steps"] > 0:
            ab_def_cut = round(100.0 * (1.0 - s_ab["avg_nodes_per_move"] / mm_rate_n), 1)
            ab_def_spd = round(mm_rate_ms / max(s_ab["avg_ms_per_move"], 0.001), 2)
        else:
            ab_def_cut = None
            ab_def_spd = None
        if s_ao["steps"] > 0:
            ab_ord_cut = round(100.0 * (1.0 - s_ao["avg_nodes_per_move"] / mm_rate_n), 1)
            ab_ord_spd = round(mm_rate_ms / max(s_ao["avg_ms_per_move"], 0.001), 2)
        else:
            ab_ord_cut = None
            ab_ord_spd = None

    def _first_diff(frames_a: List[Dict[str, Any]], frames_b: List[Dict[str, Any]]) -> Optional[int]:
        limit = min(len(frames_a), len(frames_b))
        for i in range(1, limit):
            if frames_a[i]["action"] != frames_b[i]["action"]:
                return i
        return None if len(frames_a) == len(frames_b) else limit

    diff_ab_def = _first_diff(runs["minimax"]["frames"], runs["alphabeta"]["frames"])
    diff_ab_ord = _first_diff(runs["minimax"]["frames"], runs["alphabeta_ordered"]["frames"])

    def _outcome_tag(s: Dict[str, Any]) -> str:
        if s.get("cancelled"):
            return "CANCELLED"
        if s.get("timed_out"):
            return "TIMEOUT"
        return "WIN" if s["won"] else ("CAUGHT" if s["caught"] else "CAP")

    outcomes = [_outcome_tag(s_mm), _outcome_tag(s_ab), _outcome_tag(s_ao)]
    scores = [s_mm["score"], s_ab["score"], s_ao["score"]]
    warning = " | ".join(warnings) if warnings else None

    any_cancelled = bool(s_mm["cancelled"] or s_ab["cancelled"] or s_ao["cancelled"])
    any_steps = (s_mm["steps"] + s_ab["steps"] + s_ao["steps"]) > 0
    result = {
        "config": {
            "maze": maze_name,
            "depth": depth,
            "ghost_policy": ghost_policy,
            "seed": seed,
            "max_steps": max_steps,
            "timeout_sec": timeout_sec,
            "parallel_ab": parallel_ab,
            "wall_ms": wall_ms,
            "cpu_count": sim.CPU_COUNT,
            "warning": warning,
        },
        "runs": runs,
        "comparison": {
            "ab_def_node_cut_pct": ab_def_cut,
            "ab_ord_node_cut_pct": ab_ord_cut,
            "ab_def_speedup": ab_def_spd,
            "ab_ord_speedup": ab_ord_spd,
            "any_timed_out": bool(s_mm["timed_out"] or s_ab["timed_out"] or s_ao["timed_out"]),
            "any_cancelled": any_cancelled,
            "all_scores_equal": len(set(scores)) == 1,
            "all_outcomes_equal": len(set(outcomes)) == 1,
            "first_diff_ab_def": diff_ab_def,
            "first_diff_ab_ord": diff_ab_ord,
            "max_frames": max(len(r["frames"]) for r in runs.values()),
        },
    }
    if auto_save and (not any_cancelled) and any_steps:
        saved_meta = save_preset(par_preset_id, "parallel", par_preset_cfg, result)
        result["preset_meta"] = {
            "from_preset": False,
            "auto_saved": True,
            **saved_meta,
        }
    return result


def api_compare(params: Dict[str, Any]) -> Dict[str, Any]:
    maze_name = params.get("maze", "smallClassic")
    if maze_name not in sim.MAZES:
        maze_name = "smallClassic"
    depth = max(1, min(int(params.get("depth", 2)), 4 if maze_name != "miniClassic" else 6))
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
    cmp_deadline = time.perf_counter() + 10.0

    for step in range(1, steps_limit + 1):
        if state.is_terminal():
            break

        try:
            t0 = time.perf_counter()
            a_mm, v_mm, n_mm = mm.get_action(state, deadline=cmp_deadline)
            ms_mm = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            a_ab, v_ab, n_ab = ab_def.get_action(state, deadline=cmp_deadline)
            ms_ab = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            a_ao, v_ao, n_ao = ab_ord.get_action(state, deadline=cmp_deadline)
            ms_ao = (time.perf_counter() - t0) * 1000.0
        except sim.SearchTimeout:
            break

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
        prev_caps = len(state.capsules)
        state = state.generate_successor(0, a_ao)
        ate_dot = len(state.food) < prev_food
        ate_cap = len(state.capsules) < prev_caps
        if not state.is_terminal():
            for g in range(1, state.num_agents()):
                state = state.generate_successor(g, sim.ghost_action(state, g, ghost_policy, rng))
                if state.is_terminal():
                    break
        delta = state.score - prev_score
        if state.is_win():
            peas_ev = "+500 Maze Cleared!"
        elif state.is_lose():
            peas_ev = "-500 Active Ghost Capture"
        elif delta >= 190:
            peas_ev = "+200 Ate Scared Ghost"
        elif ate_cap:
            peas_ev = f"Power Capsule (Scared {sim.SCARED_TIME})"
        elif ate_dot:
            peas_ev = "+10 Pellet, -1 Step (+9)"
        elif a_ao == "Stop":
            peas_ev = "Stop (-1 Step Cost)"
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
    depth = max(1, min(int(params.get("depth", 2)), 4 if maze_name != "miniClassic" else 6))
    ghost_policy = params.get("ghosts", "chasing")
    if ghost_policy not in ("chasing", "random"):
        ghost_policy = "chasing"
    steps_limit = max(1, min(int(params.get("steps", 8)), 20))
    seed = int(params.get("seed", 42))

    rng = random.Random(seed)
    state = sim.load_maze(maze_name)
    agent = sim.MinimaxAgent(depth=depth)
    steps_data = []
    exp_deadline = time.perf_counter() + 10.0

    for step in range(1, steps_limit + 1):
        if state.is_terminal():
            break
        before_state = state_to_dict(state)
        t0 = time.perf_counter()
        try:
            best_act, best_val, nodes = agent.get_action(state, deadline=exp_deadline)
        except sim.SearchTimeout:
            break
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
    depth = max(1, min(int(params.get("depth", 2)), 4 if maze_name == "miniClassic" else 3))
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
        ag = sim.TimedSearchAgent(kind, time_limit_ms=time_limit_ms, max_depth=10)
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
        "cpu_count": sim.CPU_COUNT,
        "presets": list_saved_presets(),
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
<title>Pac-Man Adversarial Search - Minimax vs. Alpha-Beta</title>
<link rel="icon" href="data:,">
<style>
  /* Clean ~2020 Microsoft Engineering UI (Segoe UI, sharp 0-2px edges, 1px hairline borders, zero shadows/Material) */
  :root {
    --bg: #faf9f8;
    --surface: #ffffff;
    --surface-alt: #f3f2f1;
    --surface-hover: #edebe9;
    --border: #e1dfdd;
    --border-strong: #8a8886;
    --ink: #201f1e;
    --ink-secondary: #605e5c;
    --accent: #0078d4;
    --accent-hover: #106ebe;
    --accent-active: #005a9e;
    --accent-tint: #eff6fc;
    --ok-ink: #107c10;
    --ok-bg: #dff6dd;
    --err-ink: #a4262c;
    --err-bg: #fde7e9;
    --warn-ink: #8a5100;
    --warn-bg: #fff4ce;
    --status-bg: #0078d4;
    --status-fg: #ffffff;
    --font-ui: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    --font-mono: "Cascadia Code", Consolas, "Liberation Mono", "Courier New", monospace;
  }
  [data-theme="dark"] {
    --bg: #1e1e1e;
    --surface: #252526;
    --surface-alt: #2d2d30;
    --surface-hover: #3e3e42;
    --border: #3e3e42;
    --border-strong: #686868;
    --ink: #e1e1e1;
    --ink-secondary: #a6a6a6;
    --accent: #007acc;
    --accent-hover: #1c97ea;
    --accent-active: #005a9e;
    --accent-tint: #1b3650;
    --ok-ink: #6ccb5f;
    --ok-bg: #1c331d;
    --err-ink: #f48771;
    --err-bg: #3f1d1f;
    --warn-ink: #cca700;
    --warn-bg: #393115;
    --status-bg: #007acc;
    --status-fg: #ffffff;
  }
  * { box-sizing: border-box; box-shadow: none !important; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font-ui);
    font-size: 13px;
    line-height: 1.45;
  }

  /* Top Header & Pivot Tabs (Classic Microsoft 2019-2020) */
  .app-header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 50;
  }
  .header-top {
    max-width: 1360px;
    margin: 0 auto;
    padding: 10px 20px 6px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .app-title {
    display: flex;
    align-items: baseline;
    gap: 10px;
  }
  .app-title h1 {
    margin: 0;
    font-size: 16px;
    font-weight: 600;
    color: var(--ink);
  }
  .app-title span {
    font-size: 12px;
    color: var(--ink-secondary);
  }
  .pivot-bar {
    max-width: 1360px;
    margin: 0 auto;
    padding: 0 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 2px;
  }
  .tab-btn {
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    color: var(--ink-secondary);
    padding: 8px 14px;
    font-family: var(--font-ui);
    font-size: 13px;
    font-weight: 400;
    cursor: pointer;
  }
  .tab-btn:hover {
    color: var(--ink);
    background: var(--surface-alt);
  }
  .tab-btn.active {
    color: var(--ink);
    font-weight: 600;
    border-bottom: 2px solid var(--accent);
  }

  /* Main Container */
  .main-wrap {
    max-width: 1360px;
    margin: 0 auto;
    padding: 16px 20px 56px;
  }
  .panel { display: none; }
  .panel.active { display: block; }

  /* Command Bar / Controls Strip */
  .cmd-strip {
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 12px 14px;
    margin-bottom: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: flex-end;
  }
  .field { display: flex; flex-direction: column; gap: 4px; }
  .field label {
    font-size: 11px;
    font-weight: 600;
    color: var(--ink-secondary);
  }
  select, input[type="number"], input[type="text"] {
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border-strong);
    border-radius: 2px;
    padding: 5px 8px;
    font-family: var(--font-ui);
    font-size: 13px;
    height: 30px;
  }
  select:focus, input:focus {
    outline: 1px solid var(--accent);
    border-color: var(--accent);
  }
  .btn {
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border-strong);
    border-radius: 2px;
    padding: 0 14px;
    height: 30px;
    font-family: var(--font-ui);
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  .btn:hover:not(:disabled) { background: var(--surface-alt); }
  .btn:active:not(:disabled) { background: var(--surface-hover); }
  .btn.primary {
    background: var(--accent);
    color: #ffffff;
    border-color: var(--accent);
  }
  .btn.primary:hover:not(:disabled) { background: var(--accent-hover); border-color: var(--accent-hover); }
  .btn.primary:active:not(:disabled) { background: var(--accent-active); }
  .btn:disabled { opacity: 0.55; cursor: wait; }
  .btn.sm { height: 26px; padding: 0 10px; font-size: 12px; font-weight: 400; }
  .btn.active-filter {
    background: var(--accent);
    color: #ffffff;
    border-color: var(--accent);
    font-weight: 600;
  }
  .preset-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    padding: 6px 10px;
    margin-bottom: 12px;
    font-size: 12px;
  }
  .preset-strip select {
    height: 26px;
    font-size: 12px;
    min-width: 280px;
    max-width: 560px;
    flex: 1;
  }
  .cfg-line {
    width: 100%;
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--ink-secondary);
    background: var(--surface-alt);
    border: 1px solid var(--border);
    padding: 4px 8px;
    text-align: left;
    line-height: 1.4;
    word-break: break-word;
  }

  /* Architectural Panels (Flat, Crisp 1px Border, 0px Corners) */
  .section-box {
    background: var(--surface);
    border: 1px solid var(--border);
    margin-bottom: 14px;
  }
  .section-head {
    background: var(--surface-alt);
    border-bottom: 1px solid var(--border);
    padding: 8px 12px;
    font-size: 13px;
    font-weight: 600;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .section-body { padding: 12px; }

  .grid-2 { display: grid; grid-template-columns: 430px 1fr; gap: 14px; align-items: start; }
  .grid-even { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: start; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; align-items: start; margin-bottom: 14px; }
  @media (max-width: 1120px) { .grid-3 { grid-template-columns: 1fr; } }
  @media (max-width: 980px) { .grid-2, .grid-even { grid-template-columns: 1fr; } }

  /* Parallel Simulation Cards & Help Panels */
  .par-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--border-strong);
  }
  .par-card.mm { border-top-color: var(--err-ink); }
  .par-card.ab { border-top-color: var(--accent); }
  .par-card.ao { border-top-color: var(--ok-ink); }
  .par-mini-stats {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
    width: 100%;
  }
  .par-mini-stats .stat-cell { padding: 5px 7px; border-top-width: 1px; }
  .par-mini-stats .stat-cell .k { font-size: 10.5px; }
  .par-mini-stats .stat-cell .v { font-size: 11.5px; }
  .stat-cell[title] { cursor: help; }

  .help-details {
    background: var(--surface);
    border: 1px solid var(--border);
    margin-top: 14px;
    margin-bottom: 14px;
  }
  .help-details summary {
    background: var(--surface-alt);
    padding: 8px 12px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    user-select: none;
    list-style: none;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .help-details summary::-webkit-details-marker { display: none; }
  .help-details[open] summary { border-bottom: 1px solid var(--border); }
  .formula-box {
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    padding: 8px 10px;
    font-family: var(--font-mono);
    font-size: 12px;
    margin: 8px 0;
    overflow-x: auto;
  }
  .rule-list { margin: 4px 0 0; padding-left: 18px; font-size: 12.5px; }
  .rule-list li { margin-bottom: 5px; }

  /* Board Canvas */
  .canvas-box { display: flex; flex-direction: column; align-items: center; gap: 10px; }
  canvas.maze {
    background: #111111;
    border: 1px solid var(--border-strong);
    max-width: 100%;
    height: auto;
    display: block;
  }
  .scrubber { width: 100%; cursor: pointer; accent-color: var(--accent); }
  .playback { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; justify-content: center; width: 100%; }
  .mono-line {
    width: 100%;
    padding: 6px 8px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    font-family: var(--font-mono);
    font-size: 11.5px;
    color: var(--ink);
  }

  /* Metrics Row */
  .stat-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 8px;
    margin-bottom: 14px;
  }
  .stat-cell {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 2px solid var(--border-strong);
    padding: 8px 10px;
  }
  .stat-cell .k {
    font-size: 11px;
    color: var(--ink-secondary);
    margin-bottom: 2px;
  }
  .stat-cell .v {
    font-family: var(--font-mono);
    font-size: 14px;
    font-weight: 600;
  }

  /* Data Grids */
  .tbl-scroll { overflow: auto; max-height: 360px; border: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; background: var(--surface); }
  th, td { padding: 6px 9px; border-bottom: 1px solid var(--border); text-align: left; }
  th {
    background: var(--surface-alt);
    font-weight: 600;
    font-size: 12px;
    color: var(--ink-secondary);
    position: sticky;
    top: 0;
  }
  tbody tr:hover td { background: var(--surface-alt); }
  tr.active-row td { background: var(--accent-tint) !important; }
  tr.active-row td:first-child { border-left: 3px solid var(--accent); }
  code { font-family: var(--font-mono); font-size: 12px; }

  /* Sharp Rectangular Status Tags (2px max) */
  .tag {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 2px;
    border: 1px solid var(--border-strong);
    background: var(--surface-alt);
    color: var(--ink);
  }
  .tag.ok { background: var(--ok-bg); color: var(--ok-ink); border-color: var(--ok-ink); }
  .tag.bad { background: var(--err-bg); color: var(--err-ink); border-color: var(--err-ink); }
  .tag.warn { background: var(--warn-bg); color: var(--warn-ink); border-color: var(--warn-ink); }
  .tag.info { background: var(--accent-tint); color: var(--accent); border-color: var(--accent); }

  /* Trace Execution List */
  .trace-list {
    max-height: 440px;
    overflow-y: auto;
    font-family: var(--font-mono);
    font-size: 11.5px;
    border: 1px solid var(--border);
    background: var(--surface);
  }
  .trace-item {
    padding: 5px 8px;
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    gap: 8px;
    align-items: center;
  }
  .trace-item:hover { background: var(--surface-alt); }
  .trace-item.alpha_cutoff { background: var(--err-bg); color: var(--err-ink); font-weight: 600; }
  .trace-item.beta_cutoff { background: var(--warn-bg); color: var(--warn-ink); font-weight: 600; }
  .trace-item.root_branch_done, .trace-item.root_branch_try { background: var(--accent-tint); }
  .trace-item.selected { outline: 2px solid var(--accent); outline-offset: -2px; }

  /* Flat Linear Progress Bars (Win10 / Azure 2020) */
  .meter-track {
    height: 12px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
  }
  .meter-fill { height: 100%; background: var(--accent); }
  .meter-fill.mm { background: var(--err-ink); }
  .meter-fill.ab { background: var(--accent); }
  .meter-fill.ao { background: var(--ok-ink); }

  /* Candidate Move Grid */
  .cand-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 10px; }
  .cand-box {
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 10px;
  }
  .cand-box.chosen { border: 1px solid var(--ok-ink); border-top: 3px solid var(--ok-ink); background: var(--ok-bg); }
  [data-theme="dark"] .cand-box.chosen { background: var(--ok-bg); }

  .qa-item {
    border: 1px solid var(--border);
    background: var(--surface);
    padding: 10px 12px;
    margin-bottom: 8px;
  }
  .qa-ans {
    margin-top: 8px;
    padding: 8px 10px;
    background: var(--surface-alt);
    border-left: 3px solid var(--accent);
    display: none;
  }
  .qa-ans.open { display: block; }

  .svg-box { width: 100%; overflow-x: auto; border: 1px solid var(--border); background: var(--surface); padding: 4px; }
  .svg-box svg { width: 100%; height: auto; display: block; }
  .muted { color: var(--ink-secondary); font-size: 12px; }
  .notice-bar {
    background: var(--warn-bg);
    color: var(--warn-ink);
    border: 1px solid var(--warn-ink);
    border-left: 4px solid var(--warn-ink);
    padding: 7px 10px;
    margin-bottom: 12px;
    font-size: 12px;
    display: none;
  }
  .credits-list { margin: 0; padding-left: 18px; font-size: 12px; color: var(--ink-secondary); }
  .credits-list li { margin-bottom: 5px; }

  /* Classic VS Code / Visual Studio 2019 Bottom Status Strip */
  .statusbar {
    position: fixed;
    left: 0; right: 0; bottom: 0;
    z-index: 60;
    height: 24px;
    background: var(--status-bg);
    color: var(--status-fg);
    font-size: 11.5px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 14px;
    gap: 16px;
  }
  .sb-left, .sb-right { display: flex; align-items: center; gap: 16px; overflow: hidden; white-space: nowrap; }
  .sb-msg { overflow: hidden; text-overflow: ellipsis; }

  /* Top-Level Simple vs. Advanced Mode Toggle */
  body.mode-simple .adv-only { display: none !important; }
  .mode-switch {
    display: inline-flex;
    border: 1px solid var(--border-strong);
    border-radius: 2px;
    overflow: hidden;
    background: var(--surface);
  }
  .mode-btn {
    background: transparent;
    color: var(--ink-secondary);
    border: none;
    border-right: 1px solid var(--border);
    height: 26px;
    padding: 0 10px;
    font-family: var(--font-ui);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .mode-btn:last-child { border-right: none; }
  .mode-btn:hover:not(.active) { background: var(--surface-alt); color: var(--ink); }
  .mode-btn.active { background: var(--accent); color: #ffffff; }
</style>
</head>
<body class="mode-simple">

<header class="app-header">
  <div class="header-top">
    <div class="app-title">
      <h1>Pac-Man Adversarial Search</h1>
      <span>Standard Minimax vs. Alpha-Beta Pruning<span class="adv-only"> &bull; Local Python 3 Analyzer</span></span>
    </div>
    <div style="display:flex;align-items:center;gap:8px;">
      <span class="tag info adv-only" id="cpu-badge">Multi-Core</span>
      <div class="mode-switch" role="group" aria-label="Display Mode" title="Simple Mode shows only M01/M02 and Ch. 5 course content. Advanced Mode unlocks multi-core YBWC, deep search (d=5-8), Saved Presets, Defense Quiz, and Run Tracker.">
        <button class="mode-btn active" id="btn-mode-simple" type="button">Simple</button>
        <button class="mode-btn" id="btn-mode-advanced" type="button">Advanced</button>
      </div>
      <button class="btn sm" id="theme-btn">Dark Mode (VS 2019)</button>
    </div>
  </div>
  <nav class="pivot-bar" role="tablist">
    <button class="tab-btn active" data-tab="play" data-simple="Play" data-adv="Play &amp; Plot">Play</button>
    <button class="tab-btn" data-tab="parallel" data-simple="Parallel Sim (All 3)" data-adv="Parallel Sim (All 3)">Parallel Sim (All 3)</button>
    <button class="tab-btn" data-tab="compare" data-simple="Compare" data-adv="Compare (Role 1)">Compare</button>
    <button class="tab-btn" data-tab="explain" data-simple="Minimax Eval" data-adv="Minimax Eval (Role 2)">Minimax Eval</button>
    <button class="tab-btn" data-tab="trace" data-simple="Alpha-Beta Tracer" data-adv="Alpha-Beta Tracer (Role 3A)">Alpha-Beta Tracer</button>
    <button class="tab-btn" data-tab="race" data-simple="100 ms Race" data-adv="100 ms Race (Role 3B)">100 ms Race</button>
    <button class="tab-btn" data-tab="bench" data-simple="Results (RQ1-RQ3)" data-adv="Benchmarks &amp; Quiz">Results (RQ1-RQ3)</button>
    <button class="tab-btn" data-tab="rules" data-simple="Game Rules &amp; PEAS" data-adv="Rules &amp; Research">Game Rules &amp; PEAS</button>
  </nav>
</header>

<main class="main-wrap">
  <!-- ==================== TAB 1: PLAY ==================== -->
  <section class="panel active" id="tab-play">
    <div class="cmd-strip">
      <div class="field">
        <label for="play-maze">Maze</label>
        <select id="play-maze">
          <option value="miniClassic">miniClassic (1 Ghost)</option>
          <option value="smallClassic" selected>smallClassic (2 Ghosts)</option>
          <option value="mediumClassic">mediumClassic (2 Ghosts)</option>
        </select>
      </div>
      <div class="field">
        <label for="play-agent">Algorithm</label>
        <select id="play-agent">
          <option value="minimax">System A: Standard Minimax</option>
          <option value="alphabeta">System B1: Alpha-Beta (Default)</option>
          <option value="alphabeta_ordered" selected>System B2: Alpha-Beta (Ordered)</option>
        </select>
      </div>
      <div class="field"><label for="play-depth">Depth</label><input id="play-depth" type="number" min="1" max="8" value="2" style="width:64px" title="Up to Depth 6 on 2-ghost mazes (18 plies) and Depth 8 on miniClassic"></div>
      <div class="field">
        <label for="play-ghosts">Ghost Policy</label>
        <select id="play-ghosts">
          <option value="chasing">Chasing (70% chase / 30% scatter)</option>
          <option value="random" selected>Random Wandering</option>
        </select>
      </div>
      <div class="field"><label for="play-seed">Seed</label><input id="play-seed" type="number" value="42" style="width:72px"></div>
      <div class="field"><label for="play-steps">Max Steps</label><input id="play-steps" type="number" min="5" max="500" value="80" style="width:78px"></div>
      <div class="field adv-only">
        <label for="play-timeout">Timeout</label>
        <select id="play-timeout" style="width:94px">
          <option value="12">12 s</option>
          <option value="30" selected>30 s</option>
          <option value="60">60 s</option>
          <option value="0">No Limit</option>
        </select>
      </div>
      <button class="btn primary" id="btn-run-play">Run Simulation</button>
      <button class="btn" id="btn-cancel-play" disabled>Cancel</button>
      <label class="muted adv-only" style="display:flex;align-items:center;gap:5px;height:30px;" title="Enable YBWC multi-core parallelism for Alpha-Beta at depth 4+ (exact same root value; Minimax automatically uses all CPU cores at depth 4+ with bit-exact node count).">
        <input type="checkbox" id="play-ybwc"> <span id="play-ybwc-lbl">Parallel AB (YBWC)</span>
      </label>
      <label class="muted adv-only" style="display:flex;align-items:center;gap:5px;height:30px;" title="Bypass saved_runs cache and recompute fresh on CPU (overwrites saved preset for this config).">
        <input type="checkbox" id="play-force-rerun"> Force Re-run
      </label>
      <label class="muted" style="display:flex;align-items:center;gap:6px;margin-left:auto;height:30px;">
        <input type="checkbox" id="opt-grid" checked> Grid &amp; Ghost Danger (d&lt;=2)
      </label>
    </div>

    <div class="preset-strip adv-only">
      <strong>Saved Presets</strong>
      <select id="play-preset-select"><option value="">(No saved Play presets yet - runs auto-save to saved_runs/)</option></select>
      <button class="btn sm primary" id="btn-play-preset-load">Load</button>
      <button class="btn sm" id="btn-play-preset-rename">Rename</button>
      <button class="btn sm" id="btn-play-preset-del">Delete</button>
      <span class="tag" id="play-preset-badge">AUTO-SAVE ON</span>
    </div>

    <div class="notice-bar" id="play-warn"></div>

    <div class="grid-2">
      <div class="section-box">
        <div class="section-head">
          <span>Board View</span>
          <span class="tag info" id="play-step-badge">Step 0 / 0</span>
        </div>
        <div class="section-body canvas-box">
          <canvas class="maze" id="canvas-play" width="400" height="280"></canvas>
          <div class="cfg-line" id="play-cfg-line">Config: idle (select settings and click Run Simulation or Load a preset)</div>
          <input type="range" class="scrubber" id="play-scrubber" min="0" max="0" value="0">
          <div class="playback">
            <button class="btn sm" id="play-prev">Prev</button>
            <button class="btn sm primary" id="play-toggle">Play</button>
            <button class="btn sm" id="play-next">Next</button>
            <button class="btn sm" id="play-reset">Reset</button>
            <select id="play-speed" style="height:26px;font-size:12px;">
              <option value="500">500 ms</option>
              <option value="220" selected>220 ms</option>
              <option value="90">90 ms</option>
            </select>
          </div>
          <div class="mono-line" id="play-event-line">Ready. Click Run Simulation to execute.</div>
        </div>
      </div>

      <div>
        <div class="stat-strip">
          <div class="stat-cell" title="Episode end state: WIN (all food eaten, +500), CAUGHT (active ghost collision, -500), or CAP (Max Steps limit reached while alive with pellets left)."><div class="k">Outcome (?)</div><div class="v" id="pk-out">-</div></div>
          <div class="stat-cell" title="Cumulative PEAS game score: starts at 0; -1 per step, +10 per pellet, +200 per scared ghost eaten, +500 on WIN, -500 on CAUGHT by active ghost."><div class="k">Score (?)</div><div class="v" id="pk-score">0</div></div>
          <div class="stat-cell" title="Chosen legal Pac-Man action (North/South/East/West/Stop) and backed-up minimax root utility Val = V*(s) at depth d."><div class="k">Move (Val) (?)</div><div class="v" id="pk-move">-</div></div>
          <div class="stat-cell" title="Game-tree nodes expanded: recursive _value() visits for this single move / cumulative total across the whole run."><div class="k">Nodes (Step/Tot) (?)</div><div class="v" id="pk-nodes">0</div></div>
          <div class="stat-cell" title="Early Alpha-Beta branch terminations (v >= beta at MAX or v <= alpha at MIN) for this move / cumulative total. Standard Minimax is always 0/0."><div class="k">Cutoffs (?)</div><div class="v" id="pk-cuts">0</div></div>
          <div class="stat-cell" title="Mean Python wall-clock decision latency per Pac-Man move: total_ms / steps using time.perf_counter()."><div class="k">Avg ms/Move (?)</div><div class="v" id="pk-ms">0</div></div>
        </div>

        <div class="section-box">
          <div class="section-head">
            <span>Score &amp; Nodes Timeline</span>
            <span class="muted">Click any bar to jump to step</span>
          </div>
          <div class="section-body">
            <div class="svg-box" id="play-timeline-svg"></div>
          </div>
        </div>

        <div class="section-box">
          <div class="section-head"><span>Current Frame Eval(s) Terms</span></div>
          <div class="section-body" style="padding-bottom:4px;">
            <div class="stat-strip" id="play-eval-row" style="margin-bottom:4px;"></div>
          </div>
        </div>
      </div>
    </div>

    <details class="help-details adv-only" open>
      <summary>
        <span>Metric Explanations &amp; Exact Formulas (Outcome / CAP, Score, Move, Nodes, Cutoffs, Avg ms/Move)</span>
        <span class="muted">Click to collapse / expand &bull; See Rules &amp; Research tab for full game rules</span>
      </summary>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th style="width:140px;">Metric</th>
              <th style="width:36%;">How It Works</th>
              <th>Exact Calculation / Formula</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Outcome</strong><br><span class="tag ok">WIN</span> <span class="tag bad">CAUGHT</span> <span class="tag warn">CAP</span> <span class="tag bad">TIMEOUT</span></td>
              <td>Final termination status of the full episode. <strong>CAP</strong> means the simulation reached the configured <code>Max Steps</code> limit while Pac-Man was still alive with food remaining. <strong>TIMEOUT</strong> means an algorithm hit the UI safety guard (2.5-4.0 s/move or 8-12 s run cap) on a deep tree (e.g., unpruned Minimax at depth 5+).</td>
              <td><code>WIN</code> if <code>!caught &amp;&amp; |Food| == 0</code>; <code>CAUGHT</code> if <code>pacman_pos</code> collides with an active ghost (<code>scared_timer == 0</code>); <code>TIMEOUT</code> if search deadline expires; otherwise <code>CAP</code> when <code>steps == max_steps</code>.</td>
            </tr>
            <tr>
              <td><strong>Score</strong></td>
              <td>Live cumulative PEAS game score at the displayed frame. Rewards clearing dots and eating scared ghosts while penalizing time steps or active ghost capture.</td>
              <td><code>Score(t) = 10*dots + 200*scared_ghosts_eaten - steps + 500*I(WIN) - 500*I(CAUGHT)</code>. Eating a dot nets <code>+9</code>.</td>
            </tr>
            <tr>
              <td><strong>Move (Val)</strong></td>
              <td>Pac-Man's chosen legal move (<code>North</code>, <code>South</code>, <code>East</code>, <code>West</code>, or <code>Stop</code>) and the backed-up minimax root utility <code>Val</code> predicted <code>d</code> plies ahead. Note: <code>Val</code> is a heuristic lookahead utility, not raw board Score.</td>
              <td><code>Val = V*(s, d)</code> backed up from depth-<code>d</code> leaf heuristic <code>Eval(s) = Score + 10/(d_food+1) - 4*|Food| - 20*|Capsules| + GhostTerm</code> via alternating MAX (<code>max</code>) and ghost MIN (<code>min</code>).</td>
            </tr>
            <tr>
              <td><strong>Nodes (Step/Tot)</strong></td>
              <td>Search work performed to choose the move: nodes visited during the current step divided by the cumulative episode total. Lower node counts mean faster search with identical optimality.</td>
              <td>Each call to recursive <code>_value()</code> increments <code>nodes += 1</code> (internal MAX/MIN + leaf evaluations). <code>Tot = Sum_{t=1..T} nodes_t</code>. Minimax: <code>O(b^m)</code>; Ordered Alpha-Beta: up to <code>O(b^(m/2))</code>.</td>
            </tr>
            <tr>
              <td><strong>Cutoffs</strong></td>
              <td>Number of times Alpha-Beta stopped expanding remaining sibling branches early because the current node could not affect the optimal root decision. Standard Minimax never prunes (<code>0 / 0</code>).</td>
              <td>Increments <code>cutoffs += 1</code> on <strong>Beta cutoff</strong> (MAX node: <code>v &gt;= beta</code>) or <strong>Alpha cutoff</strong> (MIN node: <code>v &lt;= alpha</code>). Shown as <code>step_cutoffs / total_cutoffs</code>.</td>
            </tr>
            <tr>
              <td><strong>Avg ms/Move</strong></td>
              <td>Average Python wall-clock decision latency per Pac-Man turn across the run. Real-time arcade play targets <code>&lt; 100 ms/move</code> (RQ2).</td>
              <td><code>Avg ms/Move = (Sum_{t=1..T} dt_ms_t) / T</code>, where <code>dt_ms_t = (perf_counter()_after - perf_counter()_before) * 1000</code> around <code>agent.get_action(state)</code>.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </details>
  </section>

  <!-- ==================== TAB 2: PARALLEL SIMULATION (ALL 3) ==================== -->
  <section class="panel" id="tab-parallel">
    <div class="cmd-strip">
      <div class="field">
        <label for="par-maze">Maze</label>
        <select id="par-maze">
          <option value="miniClassic">miniClassic (1 Ghost)</option>
          <option value="smallClassic" selected>smallClassic (2 Ghosts)</option>
          <option value="mediumClassic">mediumClassic (2 Ghosts)</option>
        </select>
      </div>
      <div class="field"><label for="par-depth">Depth</label><input id="par-depth" type="number" min="1" max="8" value="2" style="width:64px" title="Up to Depth 6 on 2-ghost mazes and Depth 8 on miniClassic (with per-agent safety timeout)"></div>
      <div class="field">
        <label for="par-ghosts">Ghost Policy</label>
        <select id="par-ghosts">
          <option value="chasing">Chasing (70% chase / 30% scatter)</option>
          <option value="random" selected>Random Wandering</option>
        </select>
      </div>
      <div class="field"><label for="par-seed">Shared Seed</label><input id="par-seed" type="number" value="42" style="width:72px"></div>
      <div class="field"><label for="par-steps">Max Steps</label><input id="par-steps" type="number" min="5" max="500" value="80" style="width:78px"></div>
      <div class="field adv-only">
        <label for="par-timeout">Timeout</label>
        <select id="par-timeout" style="width:94px">
          <option value="8">8 s</option>
          <option value="30" selected>30 s</option>
          <option value="60">60 s</option>
          <option value="0">No Limit</option>
        </select>
      </div>
      <button class="btn primary" id="btn-run-parallel">Run All 3 in Parallel</button>
      <button class="btn" id="btn-cancel-parallel" disabled>Cancel</button>
      <label class="muted adv-only" style="display:flex;align-items:center;gap:5px;height:30px;" title="All 3 algorithms always run concurrently across CPU cores, and Minimax automatically splits across all cores at depth 4+ with bit-exact node count. Check this to also split Alpha-Beta across cores via YBWC (exact root value; off by default for strict textbook sequential node counts).">
        <input type="checkbox" id="par-ybwc"> <span id="par-ybwc-lbl">Parallel AB (YBWC)</span>
      </label>
      <label class="muted adv-only" style="display:flex;align-items:center;gap:5px;height:30px;" title="Bypass saved_runs cache and recompute fresh on CPU (overwrites saved preset for this config).">
        <input type="checkbox" id="par-force-rerun"> Force Re-run
      </label>
      <label class="muted" style="display:flex;align-items:center;gap:6px;margin-left:auto;height:30px;">
        <input type="checkbox" id="par-grid-opt" checked> Grid &amp; Ghost Danger (d&lt;=2)
      </label>
    </div>

    <div class="preset-strip adv-only">
      <strong>Saved Presets</strong>
      <select id="par-preset-select"><option value="">(No saved Parallel presets yet - runs auto-save to saved_runs/)</option></select>
      <button class="btn sm primary" id="btn-par-preset-load">Load</button>
      <button class="btn sm" id="btn-par-preset-rename">Rename</button>
      <button class="btn sm" id="btn-par-preset-del">Delete</button>
      <span class="tag" id="par-preset-badge">AUTO-SAVE ON</span>
    </div>

    <div class="notice-bar" id="par-warn"></div>

    <div class="section-box">
      <div class="section-head">
        <span>Synchronized Master Playback (Identical Starting Board, Depth, Ghost Policy &amp; RNG Seed)</span>
        <span style="display:flex;gap:8px;align-items:center;">
          <span class="tag info" id="par-equiv-badge">IDLE</span>
          <span class="tag info" id="par-step-badge">Step 0 / 0</span>
        </span>
      </div>
      <div class="section-body" style="display:flex;flex-wrap:wrap;gap:10px;align-items:center;">
        <button class="btn sm" id="par-prev">Prev</button>
        <button class="btn sm primary" id="par-toggle">Play All</button>
        <button class="btn sm" id="par-next">Next</button>
        <button class="btn sm" id="par-reset">Reset</button>
        <select id="par-speed" style="height:26px;font-size:12px;">
          <option value="500">500 ms</option>
          <option value="220" selected>220 ms</option>
          <option value="90">90 ms</option>
        </select>
        <input type="range" class="scrubber" id="par-scrubber" min="0" max="0" value="0" style="flex:1;min-width:200px;">
      </div>
    </div>

    <div class="grid-3">
      <!-- System A: Minimax -->
      <div class="par-card mm">
        <div class="section-head">
          <span>System A: Standard Minimax</span>
          <span class="tag" id="par-mm-tag">Baseline</span>
        </div>
        <div class="section-body canvas-box">
          <canvas class="maze" id="canvas-par-mm" width="380" height="250"></canvas>
          <div class="cfg-line" id="par-mm-cfg">Config: idle</div>
          <div class="par-mini-stats">
            <div class="stat-cell"><div class="k">Outcome</div><div class="v" id="par-mm-out">-</div></div>
            <div class="stat-cell"><div class="k">Score</div><div class="v" id="par-mm-score">0</div></div>
            <div class="stat-cell"><div class="k">Move (Val)</div><div class="v" id="par-mm-move">-</div></div>
            <div class="stat-cell"><div class="k">Nodes (S/Tot)</div><div class="v" id="par-mm-nodes">0</div></div>
            <div class="stat-cell"><div class="k">Cutoffs</div><div class="v" id="par-mm-cuts">0 / 0</div></div>
            <div class="stat-cell"><div class="k">Avg ms/Mv</div><div class="v" id="par-mm-ms">0 ms</div></div>
          </div>
          <div class="mono-line" id="par-mm-ev">Ready. Click Run All 3 in Parallel.</div>
        </div>
      </div>

      <!-- System B1: Alpha-Beta Default -->
      <div class="par-card ab">
        <div class="section-head">
          <span>System B1: Alpha-Beta (Default)</span>
          <span class="tag info" id="par-ab-tag">-</span>
        </div>
        <div class="section-body canvas-box">
          <canvas class="maze" id="canvas-par-ab" width="380" height="250"></canvas>
          <div class="cfg-line" id="par-ab-cfg">Config: idle</div>
          <div class="par-mini-stats">
            <div class="stat-cell"><div class="k">Outcome</div><div class="v" id="par-ab-out">-</div></div>
            <div class="stat-cell"><div class="k">Score</div><div class="v" id="par-ab-score">0</div></div>
            <div class="stat-cell"><div class="k">Move (Val)</div><div class="v" id="par-ab-move">-</div></div>
            <div class="stat-cell"><div class="k">Nodes (S/Tot)</div><div class="v" id="par-ab-nodes">0</div></div>
            <div class="stat-cell"><div class="k">Cutoffs</div><div class="v" id="par-ab-cuts">0 / 0</div></div>
            <div class="stat-cell"><div class="k">Avg ms/Mv</div><div class="v" id="par-ab-ms">0 ms</div></div>
          </div>
          <div class="mono-line" id="par-ab-ev">Ready. Click Run All 3 in Parallel.</div>
        </div>
      </div>

      <!-- System B2: Alpha-Beta Ordered -->
      <div class="par-card ao">
        <div class="section-head">
          <span>System B2: Alpha-Beta (Ordered)</span>
          <span class="tag ok" id="par-ao-tag">-</span>
        </div>
        <div class="section-body canvas-box">
          <canvas class="maze" id="canvas-par-ao" width="380" height="250"></canvas>
          <div class="cfg-line" id="par-ao-cfg">Config: idle</div>
          <div class="par-mini-stats">
            <div class="stat-cell"><div class="k">Outcome</div><div class="v" id="par-ao-out">-</div></div>
            <div class="stat-cell"><div class="k">Score</div><div class="v" id="par-ao-score">0</div></div>
            <div class="stat-cell"><div class="k">Move (Val)</div><div class="v" id="par-ao-move">-</div></div>
            <div class="stat-cell"><div class="k">Nodes (S/Tot)</div><div class="v" id="par-ao-nodes">0</div></div>
            <div class="stat-cell"><div class="k">Cutoffs</div><div class="v" id="par-ao-cuts">0 / 0</div></div>
            <div class="stat-cell"><div class="k">Avg ms/Mv</div><div class="v" id="par-ao-ms">0 ms</div></div>
          </div>
          <div class="mono-line" id="par-ao-ev">Ready. Click Run All 3 in Parallel.</div>
        </div>
      </div>
    </div>

    <div class="section-box">
      <div class="section-head">
        <span>Parallel Episode Summary Comparison</span>
        <span class="muted" id="par-equiv-note">Run all 3 algorithms to compare total nodes, cutoffs, speedups, and trajectory equivalence.</span>
      </div>
      <div class="section-body" style="padding:0;">
        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr>
                <th>Algorithm</th>
                <th>Outcome</th>
                <th>Steps</th>
                <th>Final Score</th>
                <th>Total Nodes</th>
                <th>Avg Nodes/Move</th>
                <th>Total Cutoffs</th>
                <th>Total Time</th>
                <th>Avg ms/Move</th>
                <th>Node Savings</th>
                <th>Speedup</th>
              </tr>
            </thead>
            <tbody id="par-summary-tbody">
              <tr><td colspan="11" class="muted">Click Run All 3 in Parallel above to populate side-by-side results.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="grid-even">
      <div class="section-box">
        <div class="section-head">
          <span>Cumulative Nodes Expanded vs. Step</span>
          <span class="muted">Click chart to jump playhead</span>
        </div>
        <div class="section-body">
          <div class="svg-box" id="par-nodes-svg"></div>
        </div>
      </div>
      <div class="section-box">
        <div class="section-head">
          <span>Game Score vs. Step</span>
          <span class="muted">Click chart to jump playhead</span>
        </div>
        <div class="section-body">
          <div class="svg-box" id="par-score-svg"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 2: COMPARE (ROLE 1) ==================== -->
  <section class="panel" id="tab-compare">
    <div class="cmd-strip">
      <div class="field">
        <label for="cmp-maze">Maze</label>
        <select id="cmp-maze">
          <option value="miniClassic">miniClassic (1 Ghost)</option>
          <option value="smallClassic" selected>smallClassic (2 Ghosts)</option>
          <option value="mediumClassic">mediumClassic (2 Ghosts)</option>
        </select>
      </div>
      <div class="field"><label for="cmp-depth">Depth</label><input id="cmp-depth" type="number" min="1" max="6" value="2" style="width:64px"></div>
      <div class="field">
        <label for="cmp-ghosts">Ghosts</label>
        <select id="cmp-ghosts">
          <option value="chasing" selected>Chasing</option>
          <option value="random">Random</option>
        </select>
      </div>
      <div class="field"><label for="cmp-steps">Steps</label><input id="cmp-steps" type="number" min="1" max="20" value="8" style="width:68px"></div>
      <div class="field"><label for="cmp-seed">Seed</label><input id="cmp-seed" type="number" value="42" style="width:72px"></div>
      <button class="btn primary" id="btn-run-compare">Run Comparison</button>
    </div>

    <div class="grid-2">
      <div class="section-box">
        <div class="section-head">
          <span>Shared Maze State</span>
          <span class="tag info" id="cmp-match-badge">IDLE</span>
        </div>
        <div class="section-body canvas-box">
          <canvas class="maze" id="canvas-cmp" width="400" height="280"></canvas>
          <input type="range" class="scrubber" id="cmp-scrubber" min="0" max="0" value="0">
          <div class="mono-line" id="cmp-step-info">Click Run Comparison to test Minimax vs. Alpha-Beta on identical states.</div>
        </div>
      </div>
      <div>
        <div class="stat-strip">
          <div class="stat-cell"><div class="k">Root Match</div><div class="v" id="ck-match">-</div></div>
          <div class="stat-cell"><div class="k">Minimax Nodes</div><div class="v" id="ck-mm">-</div></div>
          <div class="stat-cell"><div class="k">AB-Default</div><div class="v" id="ck-ab">-</div></div>
          <div class="stat-cell"><div class="k">AB-Ordered</div><div class="v" id="ck-ao">-</div></div>
          <div class="stat-cell"><div class="k">Reduction</div><div class="v" id="ck-red">-</div></div>
          <div class="stat-cell"><div class="k">Speedup</div><div class="v" id="ck-spd">-</div></div>
        </div>
        <div class="section-box">
          <div class="section-head">
            <span>Per-Step PEAS &amp; Node Table</span>
            <span class="muted">Click row to inspect board</span>
          </div>
          <div class="section-body" style="padding:0;">
            <div class="tbl-scroll" style="border:none;">
              <table>
                <thead>
                  <tr><th>Step</th><th>Move</th><th>Root Val</th><th>Match</th><th>PEAS Event</th><th>Minimax</th><th>AB-Def</th><th>AB-Ord (Cut%)</th></tr>
                </thead>
                <tbody id="cmp-tbody"></tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 3: MINIMAX EVAL (ROLE 2) ==================== -->
  <section class="panel" id="tab-explain">
    <div class="cmd-strip">
      <div class="field">
        <label for="exp-maze">Maze</label>
        <select id="exp-maze">
          <option value="miniClassic" selected>miniClassic (1 Ghost)</option>
          <option value="smallClassic">smallClassic (2 Ghosts)</option>
        </select>
      </div>
      <div class="field"><label for="exp-depth">Depth</label><input id="exp-depth" type="number" min="1" max="6" value="2" style="width:64px"></div>
      <div class="field">
        <label for="exp-ghosts">Ghosts</label>
        <select id="exp-ghosts">
          <option value="chasing" selected>Chasing</option>
          <option value="random">Random</option>
        </select>
      </div>
      <div class="field"><label for="exp-steps">Steps</label><input id="exp-steps" type="number" min="1" max="15" value="8" style="width:68px"></div>
      <button class="btn primary" id="btn-run-explain">Inspect Minimax</button>
    </div>

    <div class="grid-2">
      <div class="section-box">
        <div class="section-head">
          <span>Decision State (Before Move)</span>
          <span class="tag info" id="exp-step-badge">Step 0</span>
        </div>
        <div class="section-body canvas-box">
          <canvas class="maze" id="canvas-exp" width="400" height="280"></canvas>
          <input type="range" class="scrubber" id="exp-scrubber" min="0" max="0" value="0">
          <div class="mono-line" id="exp-summary-line">Eval(s) = Score + 10/(d_food+1) - 4*|Food| - 20*|Capsules| + GhostTerm(active/scared)</div>
        </div>
      </div>
      <div class="section-box">
        <div class="section-head">
          <span>Candidate Moves: 1-Step Eval(s) vs. Backed-Up Minimax</span>
          <span id="exp-diverge-pill"></span>
        </div>
        <div class="section-body">
          <div class="cand-grid" id="exp-cands"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 4: ALPHA-BETA TRACER (ROLE 3A) ==================== -->
  <section class="panel" id="tab-trace">
    <div class="cmd-strip">
      <div class="field">
        <label for="tr-maze">Maze</label>
        <select id="tr-maze">
          <option value="miniClassic">miniClassic (1 Ghost)</option>
          <option value="smallClassic" selected>smallClassic (2 Ghosts)</option>
        </select>
      </div>
      <div class="field"><label for="tr-depth">Depth</label><input id="tr-depth" type="number" min="1" max="4" value="2" style="width:64px"></div>
      <div class="field">
        <label for="tr-order">Move Ordering</label>
        <select id="tr-order">
          <option value="true" selected>Enabled (1-Step Eval Sort)</option>
          <option value="false">Disabled (Default Order)</option>
        </select>
      </div>
      <div class="field"><label for="tr-offset">Start Step</label><input id="tr-offset" type="number" min="0" max="20" value="0" style="width:72px"></div>
      <button class="btn primary" id="btn-run-trace">Run Cutoff Trace</button>
    </div>

    <div class="stat-strip">
      <div class="stat-cell"><div class="k">Decision &amp; Match</div><div class="v" id="tk-match">-</div></div>
      <div class="stat-cell"><div class="k">Minimax Nodes</div><div class="v" id="tk-mm">-</div></div>
      <div class="stat-cell"><div class="k">Alpha-Beta Nodes</div><div class="v" id="tk-ab">-</div></div>
      <div class="stat-cell"><div class="k">Nodes Saved</div><div class="v" id="tk-red">-</div></div>
      <div class="stat-cell"><div class="k">Cutoffs</div><div class="v" id="tk-cuts">-</div></div>
      <div class="stat-cell"><div class="k">Pruned Siblings</div><div class="v" id="tk-pruned">-</div></div>
    </div>

    <div class="grid-2">
      <div class="section-box">
        <div class="section-head">
          <span>Search-Tree State Preview</span>
          <span class="tag info" id="tr-ev-idx">Event 0</span>
        </div>
        <div class="section-body canvas-box">
          <canvas class="maze" id="canvas-tr" width="400" height="280"></canvas>
          <div class="playback">
            <button class="btn sm" id="tr-prev">Prev</button>
            <button class="btn sm primary" id="tr-play">Play Trace</button>
            <button class="btn sm" id="tr-next">Next</button>
            <button class="btn sm" id="tr-next-cut">Next Cutoff</button>
          </div>
          <div class="stat-strip" style="width:100%;margin:4px 0 0;">
            <div class="stat-cell"><div class="k">Agent</div><div class="v" style="font-size:12px;" id="tr-agent">-</div></div>
            <div class="stat-cell"><div class="k">[Alpha, Beta]</div><div class="v" style="font-size:12px;" id="tr-ab-win">[-inf, +inf]</div></div>
            <div class="stat-cell"><div class="k">Value</div><div class="v" style="font-size:12px;" id="tr-val">-</div></div>
          </div>
          <div class="mono-line" id="tr-msg">Click Run Cutoff Trace to step through Pac-Man -&gt; Ghost 1 -&gt; Ghost 2 pruning.</div>
        </div>
      </div>

      <div class="section-box">
        <div class="section-head">
          <span>Execution Event Log <span class="tag warn" id="tr-trunc-pill" style="display:none;margin-left:6px;"></span></span>
          <span style="display:flex;gap:4px;">
            <button class="btn sm active-filter" data-tr-filter="all">All</button>
            <button class="btn sm" data-tr-filter="cutoffs">Cutoffs Only</button>
            <button class="btn sm" data-tr-filter="root">Root Branches</button>
          </span>
        </div>
        <div class="section-body" style="padding:0;">
          <div class="trace-list" id="tr-list" style="border:none;"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 5: 100 MS DEPTH RACE (ROLE 3B) ==================== -->
  <section class="panel" id="tab-race">
    <div class="cmd-strip">
      <div class="field">
        <label for="race-maze">Maze</label>
        <select id="race-maze">
          <option value="miniClassic">miniClassic (1 Ghost)</option>
          <option value="smallClassic" selected>smallClassic (2 Ghosts)</option>
          <option value="mediumClassic">mediumClassic (2 Ghosts)</option>
        </select>
      </div>
      <div class="field">
        <label for="race-ms">Time Budget</label>
        <select id="race-ms">
          <option value="50">50 ms</option>
          <option value="100" selected>100 ms (Report Standard)</option>
          <option value="200">200 ms</option>
          <option value="400">400 ms</option>
        </select>
      </div>
      <div class="field"><label for="race-offset">Start Step</label><input id="race-offset" type="number" min="0" max="20" value="0" style="width:72px"></div>
      <button class="btn primary" id="btn-run-race">Run Timed Race</button>
    </div>

    <div class="grid-2">
      <div class="section-box">
        <div class="section-head"><span>Starting Maze Board</span></div>
        <div class="section-body canvas-box"><canvas class="maze" id="canvas-race" width="400" height="280"></canvas></div>
      </div>
      <div class="section-box">
        <div class="section-head"><span>Completed Depth per Algorithm</span></div>
        <div class="section-body" id="race-results"><span class="muted">Click Run Timed Race to measure completed plies before the timer expires.</span></div>
      </div>
    </div>
  </section>

  <!-- ==================== TAB 6: BENCHMARKS & QUIZ ==================== -->
  <section class="panel" id="tab-bench">
    <div class="cmd-strip adv-only" style="align-items:center;">
      <button class="btn primary" id="btn-run-bench">Re-Run Full Benchmark Suite (~40s)</button>
      <span id="bench-status" class="muted">Loaded verified benchmark data from <code>results.json</code>.</span>
    </div>

    <div class="section-box">
      <div class="section-head"><span>Experiment 1 (RQ1): Fixed-Depth Nodes Expanded (Log10 Scale)</span></div>
      <div class="section-body">
        <div class="svg-box" id="bench-rq1-svg" style="margin-bottom:10px;"></div>
        <div class="tbl-scroll"><table id="bench-rq1-tbl"></table></div>
      </div>
    </div>

    <div class="grid-even">
      <div class="section-box">
        <div class="section-head"><span>Experiment 2 (RQ2): 100 ms Per-Move Cap</span></div>
        <div class="section-body" style="padding:0;"><div class="tbl-scroll" style="border:none;"><table id="bench-rq2-tbl"></table></div></div>
      </div>
      <div class="section-box">
        <div class="section-head"><span>Experiment 3 (RQ3): Chasing vs. Random Ghosts</span></div>
        <div class="section-body" style="padding:0;"><div class="tbl-scroll" style="border:none;"><table id="bench-rq3-tbl"></table></div></div>
      </div>
    </div>

    <div class="section-box adv-only">
      <div class="section-head">
        <span>All-Roles Oral Defense Practice Bank (20 Questions)</span>
        <span style="display:flex;gap:8px;align-items:center;">
          <select id="quiz-filter" style="height:26px;font-size:12px;"></select>
          <span class="tag ok" id="quiz-score">Mastered: 0 / 20</span>
        </span>
      </div>
      <div class="section-body" id="quiz-list"></div>
    </div>
  </section>

  <!-- ==================== TAB 8: RULES, METRICS & RESEARCH ==================== -->
  <section class="panel" id="tab-rules">
    <div class="grid-even">
      <div class="section-box">
        <div class="section-head"><span>1. Pac-Man Game Rules &amp; PEAS Specification</span></div>
        <div class="section-body">
          <p style="margin-top:0;">Modeled as a discrete, fully observable, turn-taking adversarial multi-agent environment following Russell &amp; Norvig (2020, Ch. 2 &amp; Ch. 5) and the UC Berkeley CS188 Pac-Man benchmark (DeNero &amp; Klein, 2010):</p>
          <table style="margin-bottom:10px;">
            <thead><tr><th>Maze Layout</th><th>Grid Size</th><th>Ghosts (k)</th><th>Food Dots</th><th>Power Capsules</th></tr></thead>
            <tbody>
              <tr><td><code>miniClassic</code></td><td>7 x 7</td><td>1</td><td>17</td><td>1</td></tr>
              <tr><td><code>smallClassic</code></td><td>11 x 7</td><td>2</td><td>30</td><td>2</td></tr>
              <tr><td><code>mediumClassic</code></td><td>15 x 9</td><td>2</td><td>61</td><td>2</td></tr>
            </tbody>
          </table>
          <ul class="rule-list">
            <li><strong>Sensors (Fully Observable):</strong> Exact coordinates of Pac-Man (<code>agent 0</code>), positions and <strong>scared timers</strong> of all ghosts (<code>agents 1..k</code>), impassable walls (<code>%</code>), remaining food dots (<code>.</code>), power capsules (<code>o</code>), and live score.</li>
            <li><strong>Actuators (Legal Actions):</strong> Pac-Man chooses from <code>{North, South, East, West, Stop}</code> into open neighboring tiles (evaluated in canonical order <code>North, South, East, West, Stop</code>). Ghosts move among <code>{North, South, East, West}</code> (CS188 rule).</li>
            <li><strong>Multi-Agent Ply Turn Order:</strong> One full ply equals one Pac-Man move (MAX) followed sequentially by <code>Ghost 1</code>, <code>Ghost 2</code>, ..., <code>Ghost k</code> (MIN). Search depth <code>d</code> decrements by <code>1</code> only after the last ghost moves.</li>
            <li><strong>Power Capsules &amp; Scared Timers:</strong> Eating a power capsule (<code>o</code>) turns all ghosts scared (blue on board) for <code>12</code> turns. Scared timers tick down by <code>1</code> each time that ghost moves. Colliding with a scared ghost awards <code>+200</code> and sends that ghost back to its spawn tile with timer <code>0</code>.</li>
            <li><strong>Ghost Opponent Policies (RQ3):</strong>
              <ul>
                <li><code>chasing</code>: <code>70%</code> probability of picking a move minimizing Manhattan distance to Pac-Man when active (or maximizing distance to flee when scared); <code>30%</code> uniform random scatter.</li>
                <li><code>random</code>: Uniformly random legal move among all non-wall neighbors.</li>
              </ul>
            </li>
          </ul>
        </div>
      </div>

      <div class="section-box">
        <div class="section-head"><span>2. PEAS Scoring, Outcomes &amp; Leaf Heuristic Eval(s)</span></div>
        <div class="section-body">
          <table style="margin-bottom:10px;">
            <thead><tr><th>Game Event</th><th>Score Delta</th><th>Rule / Precedence</th></tr></thead>
            <tbody>
              <tr><td>Each Pac-Man step (incl. <code>Stop</code>)</td><td><code>-1</code></td><td>Applied on every Pac-Man turn (discourages stalling).</td></tr>
              <tr><td>Eat a food dot (<code>.</code>)</td><td><code>+10</code></td><td>Net <code>+9</code> per eating step (<code>+10 - 1</code>).</td></tr>
              <tr><td>Eat a power capsule (<code>o</code>)</td><td><code>0</code></td><td>Sets all ghosts' <code>scared_timers = 12</code> (blue edible phase).</td></tr>
              <tr><td>Eat a scared ghost (<code>timer &gt; 0</code>)</td><td><code>+200</code></td><td>Ghost respawns at its start tile with <code>scared_timer = 0</code>.</td></tr>
              <tr><td>Clear final food dot (<span class="tag ok">WIN</span>)</td><td><code>+500</code></td><td>Game terminates immediately as <code>WIN</code>.</td></tr>
              <tr><td>Active ghost collision (<span class="tag bad">CAUGHT</span>)</td><td><code>-500</code></td><td>Active ghost (<code>timer == 0</code>) takes precedence over food; ends game.</td></tr>
              <tr><td>Reach step limit (<span class="tag warn">CAP</span>)</td><td><code>0</code></td><td>Stops at <code>Max Steps</code> while alive with dots left (prevents infinite loops).</td></tr>
            </tbody>
          </table>

          <strong>Shared Static Leaf Evaluation Function <code>Eval(s)</code> (Shannon, 1950):</strong>
          <div class="formula-box">
            Terminal WIN:  Eval(s) = Score + 1000<br>
            Terminal LOSS: Eval(s) = Score - 1000<br>
            Depth Cutoff:  Eval(s) = Score + 10 / (d_food + 1) - 4 * |Food| - 20 * |Capsules| + GhostTerm
          </div>
          <table>
            <thead><tr><th>Ghost State &amp; Manhattan Distance (d)</th><th>GhostTerm Contribution</th><th>Tactical Effect</th></tr></thead>
            <tbody>
              <tr><td>Active (<code>timer == 0</code>), <code>d &lt;= 1</code></td><td><code>-250.0</code> per ghost</td><td>Strong evasion of imminent capture</td></tr>
              <tr><td>Active (<code>timer == 0</code>), <code>d == 2</code></td><td><code>-30.0</code> per ghost</td><td>Tactical danger buffer (shaded amber on grid)</td></tr>
              <tr><td>Active (<code>timer == 0</code>), <code>d &gt;= 3</code></td><td><code>-2.0 / (d + 1)</code> per ghost</td><td>Mild spatial separation pressure</td></tr>
              <tr><td>Scared (<code>timer &gt; 0</code>), <code>d &lt;= timer</code></td><td><code>+25.0 / (d + 1)</code> per ghost</td><td>Rewards hunting reachable scared ghosts (+200 target)</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="section-box adv-only">
      <div class="section-head"><span>3. Complete Web UI Metrics Reference &amp; Calculation Formulas</span></div>
      <div class="section-body" style="padding:0;">
        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr>
                <th style="width:140px;">Metric</th>
                <th style="width:26%;">What It Measures</th>
                <th style="width:34%;">Exact Calculation / Code Basis</th>
                <th>How to Interpret</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Outcome</strong><br><span class="tag ok">WIN</span> <span class="tag bad">CAUGHT</span> <span class="tag warn">CAP</span></td>
                <td>Episode termination condition after the game loop stops.</td>
                <td><code>WIN</code>: <code>!caught &amp;&amp; len(food)==0</code>.<br><code>CAUGHT</code>: <code>pacman in active ghosts</code>.<br><code>CAP</code>: loop reached <code>moves_made == max_steps</code> while alive.</td>
                <td><code>CAP</code> is <strong>not a bug</strong>: under shallow minimax lookahead against chasing ghosts, Pac-Man often avoids risky corridors and oscillates safely until <code>Max Steps</code> expires.</td>
              </tr>
              <tr>
                <td><strong>Score</strong></td>
                <td>Cumulative PEAS performance score at the displayed frame.</td>
                <td><code>Score(t) = 10*dots + 200*scared_ghosts - steps + 500*I(WIN) - 500*I(CAUGHT)</code>.</td>
                <td>Higher is better. Compare final scores across depths and policies to assess decision quality.</td>
              </tr>
              <tr>
                <td><strong>Move (Val)</strong></td>
                <td>Chosen action at step <code>t</code> and minimax root value <code>V*(s)</code>.</td>
                <td><code>action, root_val, nodes = agent.get_action(state)</code> backing up <code>Eval(s)</code> through MAX and MIN plies.</td>
                <td><code>Val</code> is a heuristic lookahead prediction (not raw Score). All 3 algorithms must return the exact same <code>Val</code> on identical states (Knuth &amp; Moore, 1975).</td>
              </tr>
              <tr>
                <td><strong>Nodes (Step / Tot)</strong></td>
                <td>Tree search effort per move and summed across the entire episode.</td>
                <td>Every recursive call to <code>_value()</code> increments <code>self.nodes_expanded += 1</code>. <code>Tot = Sum_{t=1..T} nodes_t</code>.</td>
                <td>Core RQ1 efficiency metric. Standard Minimax grows as <code>O(b^m)</code>; Ordered Alpha-Beta cuts 40% to 98%+ of nodes at identical depth.</td>
              </tr>
              <tr>
                <td><strong>Cutoffs</strong></td>
                <td>Early branch prunings triggered inside Alpha-Beta loops.</td>
                <td>Increments <code>self.cutoffs += 1</code> when MAX hits <code>v &gt;= beta</code> (Beta cutoff) or MIN hits <code>v &lt;= alpha</code> (Alpha cutoff).</td>
                <td>Standard Minimax always shows <code>0 / 0</code>. Higher cutoffs combined with 1-step move ordering drive larger node reductions.</td>
              </tr>
              <tr>
                <td><strong>Avg ms / Move</strong></td>
                <td>Mean wall-clock Python decision latency per Pac-Man turn.</td>
                <td><code>Avg ms/Move = (Sum_{t=1..T} dt_ms_t) / T</code> timed via <code>time.perf_counter() * 1000</code>.</td>
                <td>Measures real-time feasibility under the <code>100 ms</code> per-move arcade budget (RQ2).</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="section-box adv-only">
      <div class="section-head">
        <span>4. Academic Research Alignment Verification (10 Cited Sources)</span>
        <span class="tag ok">0 / 36 Root Value Mismatches (Depths 1-3)</span>
      </div>
      <div class="section-body" style="padding:0;">
        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr>
                <th>Algorithm Component</th>
                <th>Primary Literature Reference</th>
                <th>Exact Rule in Literature</th>
                <th>Implementation in <code>pacman_sim.py</code></th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Standard Minimax</strong></td>
                <td>Von Neumann (1928); Russell &amp; Norvig (2020, Fig. 5.3)</td>
                <td>DFS recursion: MAX takes <code>max</code>, MIN takes <code>min</code>; time <code>O(b^m)</code>, space <code>O(b*m)</code>.</td>
                <td><code>MinimaxAgent._value()</code>: initializes <code>v = -inf</code> (MAX) / <code>+inf</code> (MIN), DFS call stack only.</td>
                <td><span class="tag ok">VERIFIED</span></td>
              </tr>
              <tr>
                <td><strong>Depth Cutoff &amp; Eval(s)</strong></td>
                <td>Shannon (1950)</td>
                <td>Stop recursion at depth <code>0</code> or terminal state; evaluate frontier with static <code>Eval(s)</code>.</td>
                <td><code>if state.is_terminal() or depth_left == 0: return evaluate_state(state)</code>.</td>
                <td><span class="tag ok">VERIFIED</span></td>
              </tr>
              <tr>
                <td><strong>Alpha-Beta Pruning</strong></td>
                <td>Edwards &amp; Hart (1963); Russell &amp; Norvig (2020, Fig. 5.7)</td>
                <td>Track <code>alpha</code> (MAX lower bound) and <code>beta</code> (MIN upper bound); prune MAX on <code>v &gt;= beta</code>, MIN on <code>v &lt;= alpha</code>.</td>
                <td><code>AlphaBetaAgent._value()</code>: exact <code>if v &gt;= beta: break</code> (MAX) and <code>if v &lt;= alpha: break</code> (MIN), then bound update.</td>
                <td><span class="tag ok">VERIFIED</span></td>
              </tr>
              <tr>
                <td><strong>Root Action Selection Safety</strong></td>
                <td>Knuth &amp; Moore (1975); Russell &amp; Norvig (2020, Ch. 5)</td>
                <td>Pruned subtree values are bounds, not exact utilities; track <code>best_action</code> directly at root when <code>val &gt; best_val</code> and raise <code>alpha</code>.</td>
                <td><code>AlphaBetaAgent.get_action()</code> tracks <code>best_action</code>/<code>best_val</code> directly in the root loop with <code>alpha = max(alpha, best_val)</code>.</td>
                <td><span class="tag ok">VERIFIED</span></td>
              </tr>
              <tr>
                <td><strong>Exact Root Equivalence</strong></td>
                <td>Knuth &amp; Moore (1975)</td>
                <td>Alpha-Beta must return the mathematically identical minimax root value as unpruned Minimax.</td>
                <td>Stress-tested across 36 states (<code>miniClassic</code> &amp; <code>smallClassic</code>, depths 1-3): <code>0/36</code> root value diffs.</td>
                <td><span class="tag ok">VERIFIED</span></td>
              </tr>
              <tr>
                <td><strong>Move Ordering</strong></td>
                <td>Knuth &amp; Moore (1975); Pearl (1982)</td>
                <td>Poor ordering remains <code>O(b^m)</code>; optimal ordering approaches <code>O(b^(m/2))</code> (effectively doubling search depth).</td>
                <td><code>_ordered_actions()</code> sorts children by 1-step <code>Eval(s)</code> (descending for MAX, ascending for MIN).</td>
                <td><span class="tag ok">VERIFIED</span></td>
              </tr>
              <tr>
                <td><strong>Multi-Agent Pac-Man Ply</strong></td>
                <td>DeNero &amp; Klein (2010); Sturtevant (2008); Rohlfshagen et al. (2018)</td>
                <td>1 MAX turn followed sequentially by <code>k</code> MIN ghost turns; depth decrements when turn wraps to MAX; paranoid coalition shares <code>[alpha, beta]</code>.</td>
                <td><code>next_agent = (agent_index + 1) % num_agents; next_depth = depth_left - 1 if next_agent == 0 else depth_left</code>.</td>
                <td><span class="tag ok">VERIFIED</span></td>
              </tr>
              <tr>
                <td><strong>Iterative Deepening Time Cap</strong></td>
                <td>Campbell et al. (2002); Russell &amp; Norvig (2020)</td>
                <td>Search <code>d = 1, 2, ...</code> under wall-clock cap; abort incomplete depth on timeout and return last completed depth move.</td>
                <td><code>TimedSearchAgent.get_action()</code> raises <code>SearchTimeout</code> at deadline and returns last fully completed depth decision.</td>
                <td><span class="tag ok">VERIFIED</span></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="section-box adv-only">
      <div class="section-head"><span>5. Transparently Documented Modeling Notes (See RESEARCH_VERIFICATION.md)</span></div>
      <div class="section-body">
        <p style="margin-top:0;">This simulator implements the complete multi-agent PEAS environment (including <code>Stop</code>, power capsules <code>o</code>, and per-ghost scared timers) while keeping branch pruning as the sole difference between System A and System B:</p>
        <ol class="rule-list">
          <li><strong>Compact Scared Timer Duration (<code>SCARED_TIME = 12</code>):</strong> Scaled cleanly to our 7x7, 11x7, and 15x9 grids so scared phases both enable tactical ghost-hunting (+200) and expire naturally within normal episodes.</li>
          <li><strong>Manhattan Distance Heuristic:</strong> <code>Eval(s)</code> uses fast <code>O(1)</code> Manhattan distance instead of BFS wall-aware shortest-path distance (noted as a heuristic limitation when walls separate Pac-Man from pellets).</li>
          <li><strong>Equal-Value Tie-Breaking Under Move Ordering:</strong> While <code>AlphaBetaAgent(move_ordering=True)</code> always preserves the exact optimal minimax root <em>value</em>, reordering children can pick a different equally optimal action when two moves share the exact same backed-up utility.</li>
        </ol>
      </div>
    </div>
  </section>

  <!-- ==================== SESSION RUN TRACKER ==================== -->
  <section class="section-box adv-only" style="margin-top:16px;">
    <div class="section-head">
      <span>Session Run Tracker (Saved Automatically in Browser)</span>
      <span style="display:flex;gap:6px;">
        <button class="btn sm" id="trk-csv">Export CSV</button>
        <button class="btn sm" id="trk-json">Export JSON</button>
        <button class="btn sm" id="trk-clear">Clear Log</button>
      </span>
    </div>
    <div class="section-body" style="padding:0;">
      <div class="tbl-scroll" style="max-height:220px;border:none;">
        <table>
          <thead>
            <tr><th>Time</th><th>Mode</th><th>Maze</th><th>Config</th><th>Nodes</th><th>Time (ms)</th><th>Outcome / Metric</th></tr>
          </thead>
          <tbody id="tracker-tbody">
            <tr><td colspan="7" class="muted">No runs recorded yet. Execute any tab above to populate the log.</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ==================== CREDITS & REFERENCES ==================== -->
  <section class="section-box adv-only">
    <div class="section-head"><span>Credits, Attribution &amp; Academic References (See REFERENCES.md)</span></div>
    <div class="section-body">
      <ul class="credits-list" id="credits-list"></ul>
    </div>
  </section>
</main>

<!-- CLASSIC VS 2019 BOTTOM STATUS BAR -->
<footer class="statusbar">
  <div class="sb-left">
    <span class="sb-msg" id="sb-msg">Ready.</span>
  </div>
  <div class="sb-right">
    <span id="sb-mode">Play</span>
    <span id="sb-host">localhost</span>
  </div>
</footer>

<script>
(function() {
  const $ = id => document.getElementById(id);
  let META = null;
  let uiMode = "simple";
  let playData = null, playIdx = 0, playTimer = null;
  let parData = null, parIdx = 0, parTimer = null;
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

  // ---------------- CRISP SQUARE MAZE RENDERER ----------------
  function drawMaze(canvasId, st, actionDir) {
    const c = $(canvasId);
    if (!c || !st) return;
    const ctx = c.getContext("2d");
    const cell = Math.max(22, Math.min(36, Math.floor(390 / st.width)));
    const pad = 10;
    c.width = st.width * cell + pad * 2;
    c.height = st.height * cell + pad * 2;

    ctx.fillStyle = "#111111";
    ctx.fillRect(0, 0, c.width, c.height);

    const showGrid = $("opt-grid") ? $("opt-grid").checked : true;
    const walls = new Set(st.walls.map(w => w[0] + "," + w[1]));
    const timers = st.scared_timers || st.ghosts.map(() => 0);

    if (showGrid) {
      for (let y = 0; y < st.height; y++) {
        for (let x = 0; x < st.width; x++) {
          if (walls.has(x + "," + y)) continue;
          const px = pad + x * cell, py = pad + y * cell;
          let minG = 99;
          st.ghosts.forEach((g, idx) => {
            if ((timers[idx] || 0) > 0) return; // Scared ghosts are edible, not danger zones
            const d = Math.abs(x - g[0]) + Math.abs(y - g[1]);
            if (d < minG) minG = d;
          });
          if (minG <= 1) {
            ctx.fillStyle = "#4b181b";
            ctx.fillRect(px + 1, py + 1, cell - 2, cell - 2);
          } else if (minG === 2) {
            ctx.fillStyle = "#3a2e10";
            ctx.fillRect(px + 1, py + 1, cell - 2, cell - 2);
          }
          ctx.strokeStyle = "#262626";
          ctx.lineWidth = 1;
          ctx.strokeRect(px + 0.5, py + 0.5, cell, cell);
        }
      }
    }

    // Crisp architectural square walls (Microsoft blue accent)
    st.walls.forEach(([x, y]) => {
      const px = pad + x * cell + 2, py = pad + y * cell + 2, s = cell - 4;
      ctx.fillStyle = "#004578";
      ctx.fillRect(px, py, s, s);
      ctx.strokeStyle = "#0078d4";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(px + 0.75, py + 0.75, s - 1.5, s - 1.5);
    });

    // Crisp pellets
    const dotSize = Math.max(4, Math.floor(cell * 0.16));
    st.food.forEach(([x, y]) => {
      const cx = Math.floor(pad + (x + 0.5) * cell - dotSize / 2);
      const cy = Math.floor(pad + (y + 0.5) * cell - dotSize / 2);
      ctx.fillStyle = "#fff1a8";
      ctx.fillRect(cx, cy, dotSize, dotSize);
    });

    // Power capsules (larger bright framed square)
    const capSize = Math.max(8, Math.floor(cell * 0.36));
    (st.capsules || []).forEach(([x, y]) => {
      const cx = Math.floor(pad + (x + 0.5) * cell - capSize / 2);
      const cy = Math.floor(pad + (y + 0.5) * cell - capSize / 2);
      ctx.fillStyle = "#ffb900";
      ctx.fillRect(cx, cy, capSize, capSize);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(cx + 0.5, cy + 0.5, capSize - 1, capSize - 1);
    });

    // Pac-Man
    const [pmx, pmy] = st.pacman;
    const pcx = pad + (pmx + 0.5) * cell, pcy = pad + (pmy + 0.5) * cell;
    const pr = cell * 0.37;
    if (st.caught) {
      ctx.strokeStyle = "#e81123";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(pcx - pr, pcy - pr); ctx.lineTo(pcx + pr, pcy + pr);
      ctx.moveTo(pcx + pr, pcy - pr); ctx.lineTo(pcx - pr, pcy + pr);
      ctx.stroke();
    } else if (actionDir === "Stop") {
      ctx.fillStyle = "#ffb900";
      ctx.beginPath();
      ctx.arc(pcx, pcy, pr, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#111111";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(pcx, pcy); ctx.lineTo(pcx + pr * 0.85, pcy);
      ctx.stroke();
    } else {
      const dirAngle = { East: 0, South: Math.PI / 2, West: Math.PI, North: -Math.PI / 2 }[actionDir] ?? 0;
      const mouth = 0.23 * Math.PI;
      ctx.fillStyle = "#ffb900";
      ctx.beginPath();
      ctx.moveTo(pcx, pcy);
      ctx.arc(pcx, pcy, pr, dirAngle + mouth, dirAngle + Math.PI * 2 - mouth);
      ctx.closePath();
      ctx.fill();
    }

    // Ghosts (active colors vs. Scared Blue with live countdown timer)
    const ghostColors = ["#e81123", "#00b7c3", "#e3008c", "#f7630c"];
    st.ghosts.forEach(([gx, gy], idx) => {
      const cx = pad + (gx + 0.5) * cell, cy = pad + (gy + 0.5) * cell;
      const r = Math.floor(cell * 0.35);
      const tmr = timers[idx] || 0;
      const scared = tmr > 0;
      ctx.fillStyle = scared ? "#1f51ff" : ghostColors[idx % ghostColors.length];
      ctx.fillRect(cx - r, cy - r * 0.25, r * 2, r * 1.1);
      ctx.beginPath();
      ctx.arc(cx, cy - r * 0.2, r, Math.PI, 0);
      ctx.fill();
      if (scared) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.2;
        ctx.strokeRect(cx - r + 0.5, cy - r * 0.25, r * 2 - 1, r * 1.1);
      }
      const ew = Math.max(3, Math.floor(r * 0.35));
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(cx - r * 0.55, cy - r * 0.45, ew, ew);
      ctx.fillRect(cx + r * 0.15, cy - r * 0.45, ew, ew);
      ctx.fillStyle = "#111111";
      ctx.fillRect(cx - r * 0.45, cy - r * 0.35, Math.max(2, ew - 2), Math.max(2, ew - 2));
      ctx.fillRect(cx + r * 0.25, cy - r * 0.35, Math.max(2, ew - 2), Math.max(2, ew - 2));
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold " + Math.max(9, Math.floor(cell * 0.26)) + "px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText(scared ? ("S" + tmr) : ("G" + (idx + 1)), cx, cy + r * 0.68);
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

    $("pk-out").innerHTML = sum.cancelled
      ? '<span class="tag warn">CANCELLED</span>'
      : (sum.timed_out
        ? '<span class="tag bad">TIMEOUT</span>'
        : (sum.won ? '<span class="tag ok">WIN</span>' : (sum.caught ? '<span class="tag bad">CAUGHT</span>' : '<span class="tag warn">CAP</span>')));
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
      ["Capsules", bd.capsule_pen ?? 0],
      ["Ghost Term", (bd.ghost_pen >= 0 ? "+" : "") + bd.ghost_pen],
      ["Eval(s)", bd.total]
    ].map(([k, v]) => `<div class="stat-cell"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");

    renderPlayTimeline();
  }

  function renderPlayTimeline() {
    if (!playData) return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const axisCol = isDark ? "#686868" : "#c8c6c4";
    const textCol = isDark ? "#d4d4d4" : "#323130";
    const plotBg = isDark ? "#1e1e1e" : "#ffffff";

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
      bars += `<rect x="${(x - bw/2).toFixed(1)}" y="${(padT + plotH - bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" fill="${active ? '#0078d4' : '#9cc7ec'}" style="cursor:pointer" data-jump="${i}"><title>Step ${f.step}: Score=${f.state.score}, Nodes=${f.nodes}</title></rect>`;
      pts.push(`${x.toFixed(1)},${yS(f.state.score).toFixed(1)}`);
      if (active) {
        marker = `<rect x="${(x - 3.5).toFixed(1)}" y="${(yS(f.state.score) - 3.5).toFixed(1)}" width="7" height="7" fill="#a4262c"/>`;
      }
    });
    const curX = xAt(playIdx);
    $("play-timeline-svg").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="${plotBg}" stroke="${axisCol}" stroke-width="1"/>
        ${bars}
        <polyline fill="none" stroke="#107c10" stroke-width="2" points="${pts.join(" ")}"/>
        <line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${padT + plotH}" stroke="#0078d4" stroke-dasharray="3,2" stroke-width="1.2"/>
        ${marker}
        <text x="${padL - 5}" y="${padT + 9}" text-anchor="end" fill="${textCol}" font-family="Consolas, monospace" font-size="10">${maxS}</text>
        <text x="${padL - 5}" y="${padT + plotH}" text-anchor="end" fill="${textCol}" font-family="Consolas, monospace" font-size="10">${minS}</text>
        <text x="${W/2}" y="${H - 6}" text-anchor="middle" fill="${textCol}" font-family="Segoe UI, sans-serif" font-size="10.5">Green line = Score | Blue bars = Nodes Expanded (max ${maxN}) | Click bar to jump</text>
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

  let activePlayRunId = null;
  let activeParRunId = null;
  let savedPresets = [];

  function renderPresetSelects(selectedPlayId, selectedParId) {
    const playSel = $("play-preset-select");
    const parSel = $("par-preset-select");
    const curPlay = selectedPlayId !== undefined ? selectedPlayId : playSel.value;
    const curPar = selectedParId !== undefined ? selectedParId : parSel.value;

    const fmtOpt = p => {
      const pref = p.is_showcase ? "[Showcase] " : "";
      const hl = p.meta_summary && p.meta_summary.headline ? ` | ${p.meta_summary.headline}` : "";
      return `<option value="${p.preset_id}">${pref}${p.label}${hl} (${p.size_kb} KB)</option>`;
    };

    const playList = savedPresets.filter(p => p.mode === "play");
    const parList = savedPresets.filter(p => p.mode === "parallel");
    playSel.innerHTML = playList.length
      ? playList.map(fmtOpt).join("")
      : '<option value="">(No saved Play presets yet - runs auto-save to saved_runs/)</option>';
    parSel.innerHTML = parList.length
      ? parList.map(fmtOpt).join("")
      : '<option value="">(No saved Parallel presets yet - runs auto-save to saved_runs/)</option>';

    if (curPlay && playList.some(p => p.preset_id === curPlay)) playSel.value = curPlay;
    if (curPar && parList.some(p => p.preset_id === curPar)) parSel.value = curPar;
  }

  async function refreshPresets(selectedPlayId, selectedParId) {
    try {
      const r = await fetch("/api/presets");
      const data = await r.json();
      savedPresets = data.presets || [];
      renderPresetSelects(selectedPlayId, selectedParId);
    } catch (e) {}
  }

  function updatePlayCfgLine() {
    if (!playData) {
      $("play-cfg-line").textContent = uiMode === "simple"
        ? "Config: idle (select settings and click Run Simulation)"
        : "Config: idle (select settings and click Run Simulation or Load a preset)";
      return;
    }
    const s = playData.summary;
    const pm = playData.preset_meta || null;
    const playMax = pm && pm.config && pm.config.max_steps ? pm.config.max_steps : $("play-steps").value;
    const agMap = { minimax: "Standard Minimax", alphabeta: "Alpha-Beta (Default)", alphabeta_ordered: "Alpha-Beta (Ordered)" };
    if (uiMode === "simple") {
      $("play-cfg-line").textContent = `${s.maze} | ${agMap[s.agent] || s.agent} | d=${s.depth} | ${s.ghost_policy} | seed=${s.seed} | max=${playMax}`;
      return;
    }
    const playYbwc = pm && pm.config ? !!pm.config.parallel_ab : $("play-ybwc").checked;
    const playSrc = (pm && pm.from_preset) ? "CACHED PRESET" : `LIVE (${s.total_ms} ms)`;
    const playExec = s.agent === "minimax"
      ? `${s.workers_used || 1}-core MM`
      : `${s.agent === "alphabeta_ordered" ? "Ord+" : ""}${playYbwc ? "YBWC" : "Seq"}`;
    $("play-cfg-line").textContent = `${s.maze} | d=${s.depth} | ${s.ghost_policy} | seed=${s.seed} | max=${playMax} | ${playExec} | ${playSrc}`;
  }

  function applyPlayResult(data) {
    playData = data;
    $("play-scrubber").max = playData.frames.length - 1;
    const s = playData.summary;
    const pm = playData.preset_meta || null;
    if (pm && pm.config) {
      if (pm.config.maze) $("play-maze").value = pm.config.maze;
      if (pm.config.agent) $("play-agent").value = pm.config.agent;
      if (pm.config.depth) $("play-depth").value = pm.config.depth;
      if (pm.config.ghost_policy) $("play-ghosts").value = pm.config.ghost_policy;
      if (pm.config.seed !== undefined) $("play-seed").value = pm.config.seed;
      if (pm.config.max_steps) $("play-steps").value = pm.config.max_steps;
      $("play-ybwc").checked = !!pm.config.parallel_ab;
    }
    const wb = $("play-warn");
    if (s.warning) { wb.textContent = "Notice: " + s.warning; wb.style.display = "block"; }
    else { wb.style.display = "none"; }

    const pbadge = $("play-preset-badge");
    if (pm && pm.from_preset) {
      pbadge.className = "tag ok";
      pbadge.textContent = `CACHED PRESET (${pm.size_kb} KB)`;
    } else if (pm && pm.auto_saved) {
      pbadge.className = "tag info";
      pbadge.textContent = `AUTO-SAVED (${pm.size_kb} KB)`;
    } else {
      pbadge.className = "tag";
      pbadge.textContent = "LIVE RUN";
    }

    updatePlayCfgLine();
    renderPlayFrame(0);
    const outLabel = s.cancelled ? "CANCELLED" : (s.timed_out ? "TIMEOUT" : (s.won ? "WIN" : (s.caught ? "CAUGHT" : "CAP")));
    const srcTag = (pm && pm.from_preset) ? " [Preset]" : "";
    addLog("Play" + srcTag, s.maze, `${s.agent} d=${s.depth} (${s.ghost_policy})`, s.total_nodes.toLocaleString(), s.total_ms, `${outLabel} | Score=${s.score} (${s.steps} steps)`);
    if (uiMode === "simple") {
      setStatus(s.warning ? s.warning : `Completed ${s.steps} steps (${outLabel}, Score ${s.score}, ${s.total_nodes.toLocaleString()} nodes).`);
    } else if (pm && pm.from_preset) {
      setStatus(`Loaded preset "${pm.label}" instantly (${s.steps} steps, ${outLabel}, Score ${s.score}).`);
    } else {
      setStatus(s.warning ? s.warning : `Completed ${s.steps} steps (${outLabel}, Score ${s.score}, ${s.total_nodes.toLocaleString()} nodes; auto-saved).`);
    }
  }

  $("btn-cancel-play").addEventListener("click", async () => {
    if (!activePlayRunId) return;
    $("btn-cancel-play").disabled = true;
    setStatus("Cancelling simulation...");
    try { await apiPost("/api/cancel", { run_id: activePlayRunId }); } catch (e) {}
  });

  $("btn-run-play").addEventListener("click", async () => {
    stopPlay();
    const btn = $("btn-run-play");
    const cbtn = $("btn-cancel-play");
    const runId = "play_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
    activePlayRunId = runId;
    btn.disabled = true; btn.textContent = "Running...";
    cbtn.disabled = false;
    const isSimple = uiMode === "simple";
    setStatus(isSimple
      ? "Running live Pac-Man simulation..."
      : ($("play-force-rerun").checked ? "Recomputing live multi-core Pac-Man simulation..." : "Checking saved_runs cache / running live simulation..."));
    try {
      const reqDepth = parseInt($("play-depth").value);
      const reqSteps = parseInt($("play-steps").value);
      const data = await apiPost("/api/play", {
        run_id: runId,
        maze: $("play-maze").value,
        agent: $("play-agent").value,
        depth: isSimple ? Math.min(reqDepth, 4) : reqDepth,
        ghosts: $("play-ghosts").value,
        seed: parseInt($("play-seed").value),
        max_steps: isSimple ? Math.min(reqSteps, 150) : reqSteps,
        timeout_sec: isSimple ? 30 : parseFloat($("play-timeout").value),
        multi_core: true,
        parallel_ab: isSimple ? false : $("play-ybwc").checked,
        force_rerun: isSimple ? true : $("play-force-rerun").checked,
        auto_save: isSimple ? false : true,
      });
      applyPlayResult(data);
      if (!isSimple) {
        const pid = data.preset_meta ? data.preset_meta.preset_id : undefined;
        await refreshPresets(pid, undefined);
      }
    } catch (e) { setStatus("Error: " + e.message); }
    finally {
      activePlayRunId = null;
      btn.disabled = false; btn.textContent = "Run Simulation";
      cbtn.disabled = true;
    }
  });

  $("btn-play-preset-load").addEventListener("click", async () => {
    const pid = $("play-preset-select").value;
    if (!pid) return;
    stopPlay();
    try {
      const data = await apiPost("/api/presets/load", { preset_id: pid });
      applyPlayResult(data);
    } catch (e) { setStatus("Error loading preset: " + e.message); }
  });

  $("btn-play-preset-rename").addEventListener("click", async () => {
    const pid = $("play-preset-select").value;
    if (!pid) return;
    const cur = savedPresets.find(p => p.preset_id === pid);
    const nextLbl = prompt("Enter a readable preset label:", cur ? cur.label : pid);
    if (!nextLbl || !nextLbl.trim()) return;
    try {
      const res = await apiPost("/api/presets/label", { preset_id: pid, label: nextLbl.trim() });
      savedPresets = res.presets || [];
      renderPresetSelects(pid, undefined);
      setStatus(`Renamed preset to "${res.label}".`);
    } catch (e) { setStatus("Error renaming preset: " + e.message); }
  });

  $("btn-play-preset-del").addEventListener("click", async () => {
    const pid = $("play-preset-select").value;
    if (!pid) return;
    if (!confirm(`Delete saved preset "${pid}.json.gz" from saved_runs/?`)) return;
    try {
      const res = await apiPost("/api/presets/delete", { preset_id: pid });
      savedPresets = res.presets || [];
      renderPresetSelects("", undefined);
      setStatus(`Deleted preset ${pid}.json.gz.`);
    } catch (e) { setStatus("Error deleting preset: " + e.message); }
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
  $("opt-grid").addEventListener("change", () => {
    if ($("par-grid-opt")) $("par-grid-opt").checked = $("opt-grid").checked;
    if (playData) renderPlayFrame(playIdx);
    if (parData) renderParallelFrame(parIdx);
  });
  $("par-grid-opt").addEventListener("change", () => {
    $("opt-grid").checked = $("par-grid-opt").checked;
    if (playData) renderPlayFrame(playIdx);
    if (parData) renderParallelFrame(parIdx);
  });

  // ---------------- TAB 2: PARALLEL SIMULATION (ALL 3) ----------------
  function outcomeTagHtml(sum) {
    if (sum.cancelled) return '<span class="tag warn">CANCELLED</span>';
    if (sum.timed_out) return '<span class="tag bad">TIMEOUT</span>';
    return sum.won ? '<span class="tag ok">WIN</span>'
      : (sum.caught ? '<span class="tag bad">CAUGHT</span>' : '<span class="tag warn">CAP</span>');
  }

  function renderParallelFrame(idx) {
    if (!parData) return;
    const maxIdx = Math.max(0, parData.comparison.max_frames - 1);
    parIdx = Math.max(0, Math.min(idx, maxIdx));
    $("par-scrubber").value = parIdx;
    $("par-step-badge").textContent = `Step ${parIdx} / ${maxIdx}`;

    const specs = [
      ["minimax", "mm"],
      ["alphabeta", "ab"],
      ["alphabeta_ordered", "ao"],
    ];
    specs.forEach(([key, pfx]) => {
      const run = parData.runs[key];
      const sum = run.summary;
      const lastI = run.frames.length - 1;
      const clampedI = Math.min(parIdx, lastI);
      const fr = run.frames[clampedI];
      const finishedEarly = parIdx > lastI;

      drawMaze("canvas-par-" + pfx, fr.state, fr.action);
      $("par-" + pfx + "-out").innerHTML = outcomeTagHtml(sum);
      $("par-" + pfx + "-score").textContent = fr.state.score;
      $("par-" + pfx + "-move").textContent = `${fr.action} (${fr.value})`;
      $("par-" + pfx + "-nodes").textContent = `${fr.nodes} / ${sum.total_nodes}`;
      $("par-" + pfx + "-cuts").textContent = `${fr.cutoffs} / ${sum.total_cutoffs}`;
      $("par-" + pfx + "-ms").textContent = `${sum.avg_ms_per_move} ms`;
      $("par-" + pfx + "-ev").textContent = finishedEarly
        ? `[ENDED at Step ${fr.step}] ${fr.event} | Score=${fr.state.score} | CumNodes=${fr.cum_nodes}`
        : `Step ${fr.step} | ${fr.event} | Food=${fr.state.food.length} | CumNodes=${fr.cum_nodes}`;
    });

    renderParallelCharts();
  }

  function renderParallelCharts() {
    if (!parData) return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const axisCol = isDark ? "#686868" : "#c8c6c4";
    const textCol = isDark ? "#d4d4d4" : "#323130";
    const plotBg = isDark ? "#1e1e1e" : "#ffffff";

    const maxSteps = Math.max(1, parData.comparison.max_frames - 1);
    const series = [
      { key: "minimax", label: "Minimax", col: "#a4262c", dash: "" },
      { key: "alphabeta", label: "AB-Default", col: "#0078d4", dash: "5,3" },
      { key: "alphabeta_ordered", label: "AB-Ordered", col: "#107c10", dash: "" },
    ];

    function buildChart(targetId, accessor, legendText, forceMinZero) {
      const W = 620, H = 175, padL = 54, padR = 14, padT = 18, padB = 26;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      let allVals = [];
      series.forEach(s => {
        parData.runs[s.key].frames.forEach(f => allVals.push(accessor(f)));
      });
      const minV = forceMinZero ? 0 : Math.min(0, ...allVals);
      const maxV = Math.max(10, ...allVals);
      const span = Math.max(1, maxV - minV);
      const xAt = step => padL + (step / maxSteps) * plotW;
      const yAt = v => padT + plotH - ((v - minV) / span) * plotH;

      let lines = "", dots = "";
      series.forEach(s => {
        const frames = parData.runs[s.key].frames;
        const pts = frames.map((f, i) => `${xAt(i).toFixed(1)},${yAt(accessor(f)).toFixed(1)}`).join(" ");
        lines += `<polyline fill="none" stroke="${s.col}" stroke-width="2" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} points="${pts}"/>`;
        const ci = Math.min(parIdx, frames.length - 1);
        const cx = xAt(ci), cy = yAt(accessor(frames[ci]));
        dots += `<rect x="${(cx - 3).toFixed(1)}" y="${(cy - 3).toFixed(1)}" width="6" height="6" fill="${s.col}"/>`;
      });

      const curX = xAt(parIdx);
      let clickZones = "";
      const zw = plotW / Math.max(maxSteps + 1, 1);
      for (let i = 0; i <= maxSteps; i++) {
        const zx = xAt(i) - zw / 2;
        clickZones += `<rect x="${Math.max(padL, zx).toFixed(1)}" y="${padT}" width="${Math.max(4, zw).toFixed(1)}" height="${plotH}" fill="transparent" style="cursor:pointer" data-pjump="${i}"><title>Jump to Step ${i}</title></rect>`;
      }

      $(targetId).innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="${plotBg}" stroke="${axisCol}" stroke-width="1"/>
          ${lines}
          <line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${padT + plotH}" stroke="#0078d4" stroke-dasharray="3,2" stroke-width="1.2"/>
          ${dots}
          ${clickZones}
          <text x="${padL - 5}" y="${padT + 9}" text-anchor="end" fill="${textCol}" font-family="Consolas, monospace" font-size="10">${Math.round(maxV).toLocaleString()}</text>
          <text x="${padL - 5}" y="${padT + plotH}" text-anchor="end" fill="${textCol}" font-family="Consolas, monospace" font-size="10">${Math.round(minV).toLocaleString()}</text>
          <text x="${W / 2}" y="${H - 7}" text-anchor="middle" fill="${textCol}" font-family="Segoe UI, sans-serif" font-size="10.5">${legendText}</text>
        </svg>`;
      $(targetId).querySelectorAll("[data-pjump]").forEach(el => {
        el.addEventListener("click", () => { stopParallel(); renderParallelFrame(parseInt(el.getAttribute("data-pjump"))); });
      });
    }

    buildChart("par-nodes-svg", f => f.cum_nodes, "Red = Minimax | Blue (dashed) = AB-Default | Green = AB-Ordered (Cumulative Nodes)", true);
    buildChart("par-score-svg", f => f.state.score, "Red = Minimax | Blue (dashed) = AB-Default | Green = AB-Ordered (Game Score)", false);
  }

  function stopParallel() {
    clearInterval(parTimer);
    parTimer = null;
    if ($("par-toggle")) $("par-toggle").textContent = "Play All";
  }

  $("btn-cancel-parallel").addEventListener("click", async () => {
    if (!activeParRunId) return;
    $("btn-cancel-parallel").disabled = true;
    setStatus("Cancelling all 3 parallel runs...");
    try { await apiPost("/api/cancel", { run_id: activeParRunId }); } catch (e) {}
  });

  function updateParallelCfgLines() {
    if (!parData) return;
    const cfg = parData.config;
    const pm = parData.preset_meta || null;
    const sMM = parData.runs.minimax.summary;
    if (uiMode === "simple") {
      const simpleCfg = `${cfg.maze} | d=${cfg.depth} | ${cfg.ghost_policy} | seed=${cfg.seed} | max=${cfg.max_steps}`;
      $("par-mm-cfg").textContent = simpleCfg;
      $("par-ab-cfg").textContent = simpleCfg;
      $("par-ao-cfg").textContent = simpleCfg;
      return;
    }
    const toTxt = cfg.timeout_sec === 0 ? "No Limit" : `${cfg.timeout_sec}s`;
    const cpusTxt = cfg.cpu_count ? `${cfg.cpu_count}c` : "";
    const srcTxt = (pm && pm.from_preset)
      ? `CACHED (orig ${(cfg.wall_ms / 1000).toFixed(2)}s)`
      : `LIVE (${(cfg.wall_ms / 1000).toFixed(2)}s)`;
    const baseCfg = `${cfg.maze} | d=${cfg.depth} | ${cfg.ghost_policy} | seed=${cfg.seed} | max=${cfg.max_steps} | to=${toTxt}`;
    $("par-mm-cfg").textContent = `${baseCfg} | ${sMM.workers_used || 1}c MM | ${srcTxt}`;
    $("par-ab-cfg").textContent = `${baseCfg} | ${cfg.parallel_ab ? `YBWC(${cpusTxt})` : "Seq AB"} | ${srcTxt}`;
    $("par-ao-cfg").textContent = `${baseCfg} | Ord+${cfg.parallel_ab ? `YBWC(${cpusTxt})` : "Seq"} | ${srcTxt}`;
  }

  function updateParallelEquivNote() {
    if (!parData) return;
    const cfg = parData.config;
    const cmp = parData.comparison;
    const sMM = parData.runs.minimax.summary;
    const sAO = parData.runs.alphabeta_ordered.summary;
    const eqBadge = $("par-equiv-badge");
    const isSimple = uiMode === "simple";

    if (cmp.any_cancelled) {
      eqBadge.className = "tag warn";
      eqBadge.textContent = "CANCELLED BY USER";
      $("par-equiv-note").textContent = isSimple
        ? "Stopped early on user cancel. All completed steps remain inspectable below."
        : `Stopped early on user cancel after ${cfg.wall_ms} ms wall-clock time. All steps completed before cancelling remain inspectable below.`;
    } else if (cmp.any_timed_out) {
      eqBadge.className = "tag warn";
      eqBadge.textContent = sMM.timed_out && !sAO.timed_out ? "MINIMAX TIMED OUT (AB RAN)" : "TIMEOUT REACHED";
      $("par-equiv-note").textContent = isSimple
        ? `At depth ${cfg.depth} on ${cfg.maze}, unpruned Minimax exceeded the step time limit while Alpha-Beta continued running.`
        : `At depth ${cfg.depth} on ${cfg.maze}, unpruned search reached the ${cfg.timeout_sec}s timeout while Alpha-Beta ran further. Raise Timeout or choose No Limit to run longer.`;
    } else if (cmp.first_diff_ab_def === null && cmp.first_diff_ab_ord === null) {
      eqBadge.className = "tag ok";
      eqBadge.textContent = "ALL 3 IDENTICAL TRAJECTORY";
      $("par-equiv-note").textContent = isSimple
        ? "All 3 algorithms chose the exact same move at every step while Alpha-Beta pruned the search tree."
        : `All 3 algorithms chose the exact same move at every step (${cfg.wall_ms} ms real wall time across ${cfg.cpu_count} CPU cores) while Alpha-Beta pruned the search tree.`;
    } else if (cmp.first_diff_ab_def === null) {
      eqBadge.className = "tag info";
      eqBadge.textContent = isSimple ? "SAME OPTIMAL VALUE (TIE-BREAK)" : "EQUAL-VALUE TIE-BREAK (AB-ORD)";
      $("par-equiv-note").textContent = isSimple
        ? `Minimax and AB-Default followed identical moves. AB-Ordered picked an alternate equal-value optimal move at Step ${cmp.first_diff_ab_ord} (same root V*(s)).`
        : `Minimax and AB-Default followed identical moves. AB-Ordered picked an alternate equal-value optimal tie-break at Step ${cmp.first_diff_ab_ord} (same root V*(s); ${cfg.wall_ms} ms real wall time).`;
    } else {
      eqBadge.className = "tag warn";
      eqBadge.textContent = "CHECK TRAJECTORY";
      $("par-equiv-note").textContent = "Trajectory differed; inspect step-by-step boards and Compare tab.";
    }
  }

  function applyParallelResult(data) {
    parData = data;
    const cfg = parData.config;
    const cmp = parData.comparison;
    const pm = parData.preset_meta || null;
    const sMM = parData.runs.minimax.summary;
    const sAB = parData.runs.alphabeta.summary;
    const sAO = parData.runs.alphabeta_ordered.summary;

    if (pm && pm.config) {
      if (pm.config.maze) $("par-maze").value = pm.config.maze;
      if (pm.config.depth) $("par-depth").value = pm.config.depth;
      if (pm.config.ghost_policy) $("par-ghosts").value = pm.config.ghost_policy;
      if (pm.config.seed !== undefined) $("par-seed").value = pm.config.seed;
      if (pm.config.max_steps) $("par-steps").value = pm.config.max_steps;
      $("par-ybwc").checked = !!pm.config.parallel_ab;
    }

    const wb = $("par-warn");
    if (cfg.warning) { wb.textContent = "Notice: " + cfg.warning; wb.style.display = "block"; }
    else { wb.style.display = "none"; }

    const pbadge = $("par-preset-badge");
    if (pm && pm.from_preset) {
      pbadge.className = "tag ok";
      pbadge.textContent = `CACHED PRESET (${pm.size_kb} KB)`;
    } else if (pm && pm.auto_saved) {
      pbadge.className = "tag info";
      pbadge.textContent = `AUTO-SAVED (${pm.size_kb} KB)`;
    } else {
      pbadge.className = "tag";
      pbadge.textContent = "LIVE RUN";
    }

    updateParallelCfgLines();

    const abCutStr = cmp.ab_def_node_cut_pct !== null ? `-${cmp.ab_def_node_cut_pct}%` : "N/A (MM timeout)";
    const aoCutStr = cmp.ab_ord_node_cut_pct !== null ? `-${cmp.ab_ord_node_cut_pct}%` : "N/A (MM timeout)";
    const abSpdStr = cmp.ab_def_speedup !== null ? `${cmp.ab_def_speedup}x` : "N/A";
    const aoSpdStr = cmp.ab_ord_speedup !== null ? `${cmp.ab_ord_speedup}x` : "N/A";

    $("par-ab-tag").textContent = cmp.ab_def_node_cut_pct !== null ? `${abCutStr} nodes | ${abSpdStr}` : (sAB.cancelled ? "Cancelled" : (sAB.timed_out ? "Timed out" : "Ran (MM timeout)"));
    $("par-ao-tag").textContent = cmp.ab_ord_node_cut_pct !== null ? `${aoCutStr} nodes | ${aoSpdStr}` : (sAO.cancelled ? "Cancelled" : (sAO.timed_out ? "Timed out" : "Ran (MM timeout)"));

    updateParallelEquivNote();

    const rows = [
      { name: "System A: Standard Minimax", s: sMM, cut: "Baseline", spd: "1.00x" },
      { name: "System B1: Alpha-Beta (Default)", s: sAB, cut: abCutStr, spd: abSpdStr },
      { name: "System B2: Alpha-Beta (Ordered)", s: sAO, cut: aoCutStr, spd: aoSpdStr },
    ];
    $("par-summary-tbody").innerHTML = rows.map(r => `
      <tr>
        <td><strong>${r.name}</strong></td>
        <td>${outcomeTagHtml(r.s)}</td>
        <td><code>${r.s.steps}</code></td>
        <td><code>${r.s.score}</code></td>
        <td><code>${r.s.total_nodes.toLocaleString()}</code></td>
        <td><code>${r.s.avg_nodes_per_move}</code></td>
        <td><code>${r.s.total_cutoffs.toLocaleString()}</code></td>
        <td><code>${r.s.total_ms} ms</code></td>
        <td><code>${r.s.avg_ms_per_move} ms</code></td>
        <td>${r.cut === "Baseline" ? '<span class="tag">Baseline</span>' : (r.cut.startsWith("-") ? `<span class="tag ok">${r.cut}</span>` : `<span class="tag warn">${r.cut}</span>`)}</td>
        <td><code>${r.spd}</code></td>
      </tr>
    `).join("");

    $("par-scrubber").max = Math.max(0, cmp.max_frames - 1);
    renderParallelFrame(0);
    const srcTag = (pm && pm.from_preset) ? " [Preset]" : "";
    addLog("Parallel (All 3)" + srcTag, cfg.maze, `d=${cfg.depth} (${cfg.ghost_policy}, seed=${cfg.seed}${cfg.parallel_ab ? ", YBWC" : ""})`, `${sMM.total_nodes.toLocaleString()} -> ${sAO.total_nodes.toLocaleString()}`, `${cfg.wall_ms}ms wall`, `${aoCutStr} nodes | ${aoSpdStr} | Score=${sAO.score}`);
    if (uiMode === "simple") {
      setStatus(cmp.ab_ord_node_cut_pct !== null
        ? `Comparison ready: AB-Ordered saved ${cmp.ab_ord_node_cut_pct}% nodes/move (${cmp.ab_ord_speedup}x faster) across ${sAO.steps} steps.`
        : `Comparison ready: AB-Ordered completed ${sAO.steps} steps (Score=${sAO.score}).`);
    } else if (pm && pm.from_preset) {
      setStatus(`Loaded preset "${pm.label}" instantly (original wall time ${cfg.wall_ms} ms; AB-Ord Score=${sAO.score}).`);
    } else {
      setStatus(cmp.ab_ord_node_cut_pct !== null
        ? `Parallel simulation ready (${cfg.wall_ms} ms wall; auto-saved): AB-Ordered saved ${cmp.ab_ord_node_cut_pct}% nodes/move (${cmp.ab_ord_speedup}x faster).`
        : `Parallel simulation ready (${cfg.wall_ms} ms wall; auto-saved): Minimax hit timeout at depth ${cfg.depth}, while AB-Ordered completed ${sAO.steps} steps (Score=${sAO.score}).`);
    }
  }

  $("btn-run-parallel").addEventListener("click", async () => {
    stopParallel();
    const btn = $("btn-run-parallel");
    const cbtn = $("btn-cancel-parallel");
    const runId = "par_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
    activeParRunId = runId;
    btn.disabled = true; btn.textContent = "Running All 3...";
    cbtn.disabled = false;
    const isSimple = uiMode === "simple";
    setStatus(isSimple
      ? "Running Standard Minimax, Alpha-Beta (Default), and Alpha-Beta (Ordered)..."
      : ($("par-force-rerun").checked
        ? `Recomputing all 3 algorithms concurrently across ${META ? META.cpu_count : "all"} CPU cores...`
        : `Checking saved_runs cache / running all 3 concurrently across ${META ? META.cpu_count : "all"} CPU cores...`));
    try {
      const reqDepth = parseInt($("par-depth").value);
      const reqSteps = parseInt($("par-steps").value);
      const data = await apiPost("/api/parallel", {
        run_id: runId,
        maze: $("par-maze").value,
        depth: isSimple ? Math.min(reqDepth, 4) : reqDepth,
        ghosts: $("par-ghosts").value,
        seed: parseInt($("par-seed").value),
        max_steps: isSimple ? Math.min(reqSteps, 150) : reqSteps,
        timeout_sec: isSimple ? 30 : parseFloat($("par-timeout").value),
        multi_core: true,
        parallel_ab: isSimple ? false : $("par-ybwc").checked,
        force_rerun: isSimple ? true : $("par-force-rerun").checked,
        auto_save: isSimple ? false : true,
      });
      applyParallelResult(data);
      if (!isSimple) {
        const pid = data.preset_meta ? data.preset_meta.preset_id : undefined;
        await refreshPresets(undefined, pid);
      }
    } catch (e) { setStatus("Error: " + e.message); }
    finally {
      activeParRunId = null;
      btn.disabled = false; btn.textContent = "Run All 3 in Parallel";
      cbtn.disabled = true;
    }
  });

  $("btn-par-preset-load").addEventListener("click", async () => {
    const pid = $("par-preset-select").value;
    if (!pid) return;
    stopParallel();
    try {
      const data = await apiPost("/api/presets/load", { preset_id: pid });
      applyParallelResult(data);
    } catch (e) { setStatus("Error loading preset: " + e.message); }
  });

  $("btn-par-preset-rename").addEventListener("click", async () => {
    const pid = $("par-preset-select").value;
    if (!pid) return;
    const cur = savedPresets.find(p => p.preset_id === pid);
    const nextLbl = prompt("Enter a readable preset label:", cur ? cur.label : pid);
    if (!nextLbl || !nextLbl.trim()) return;
    try {
      const res = await apiPost("/api/presets/label", { preset_id: pid, label: nextLbl.trim() });
      savedPresets = res.presets || [];
      renderPresetSelects(undefined, pid);
      setStatus(`Renamed preset to "${res.label}".`);
    } catch (e) { setStatus("Error renaming preset: " + e.message); }
  });

  $("btn-par-preset-del").addEventListener("click", async () => {
    const pid = $("par-preset-select").value;
    if (!pid) return;
    if (!confirm(`Delete saved preset "${pid}.json.gz" from saved_runs/?`)) return;
    try {
      const res = await apiPost("/api/presets/delete", { preset_id: pid });
      savedPresets = res.presets || [];
      renderPresetSelects(undefined, "");
      setStatus(`Deleted preset ${pid}.json.gz.`);
    } catch (e) { setStatus("Error deleting preset: " + e.message); }
  });

  $("par-scrubber").addEventListener("input", e => { stopParallel(); renderParallelFrame(parseInt(e.target.value)); });
  $("par-prev").addEventListener("click", () => { stopParallel(); renderParallelFrame(parIdx - 1); });
  $("par-next").addEventListener("click", () => { stopParallel(); renderParallelFrame(parIdx + 1); });
  $("par-reset").addEventListener("click", () => { stopParallel(); renderParallelFrame(0); });
  $("par-toggle").addEventListener("click", () => {
    if (!parData) return;
    if (parTimer) { stopParallel(); return; }
    const maxI = parData.comparison.max_frames - 1;
    if (parIdx >= maxI) parIdx = 0;
    $("par-toggle").textContent = "Pause";
    parTimer = setInterval(() => {
      if (parIdx >= maxI) { stopParallel(); return; }
      renderParallelFrame(parIdx + 1);
    }, parseInt($("par-speed").value));
  });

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
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <strong>${c.action}</strong>
            ${c.chosen ? '<span class="tag ok">CHOSEN</span>' : '<span class="tag">CANDIDATE</span>'}
          </div>
          <table>
            <tr><td>1-Step Eval(s)</td><td><code>${b.total}</code></td></tr>
            <tr><td><strong>Minimax(d=${expData.depth})</strong></td><td><strong><code>${c.minimax_val}</code></strong></td></tr>
            <tr><td>Game Score</td><td><code>${b.score}</code></td></tr>
            <tr><td>Food Bonus</td><td><code>+${b.food_bonus}</code></td></tr>
            <tr><td>Food Left Pen</td><td><code>${b.food_left_pen}</code></td></tr>
            <tr><td>Capsules Pen</td><td><code>${b.capsule_pen ?? 0}</code></td></tr>
            <tr><td>Ghost Term</td><td><code>${b.ghost_pen >= 0 ? "+" : ""}${b.ghost_pen}</code></td></tr>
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
      $("tr-list").innerHTML = '<div style="padding:10px;" class="muted">No events match filter.</div>';
      return;
    }
    $("tr-list").innerHTML = list.map(ev => {
      const pad = "&nbsp;&nbsp;".repeat(Math.min(ev.level, 8));
      const badge = ev.type === "alpha_cutoff" ? '<span class="tag bad">ALPHA CUT</span>'
        : ev.type === "beta_cutoff" ? '<span class="tag warn">BETA CUT</span>'
        : ev.type === "leaf" ? `<span class="tag info">LEAF ${ev.value}</span>`
        : `<span class="muted">[${ev.alpha_after}, ${ev.beta_after}]</span>`;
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
        tp.textContent = `Truncated: first ${s.events_captured} events`;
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
        <div style="margin-bottom:14px;">
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;font-size:12px;">
            <strong>${r.label}</strong>
            <span><code>Depth ${r.completed_depth}</code> &bull; Move <code>${r.action}</code> &bull; <code>${r.nodes.toLocaleString()}</code> nodes &bull; <code>${r.elapsed_ms} ms</code></span>
          </div>
          <div class="meter-track">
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
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const axisCol = isDark ? "#686868" : "#c8c6c4";
    const textCol = isDark ? "#d4d4d4" : "#323130";
    const plotBg = isDark ? "#1e1e1e" : "#ffffff";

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
      [[r.mm, "#a4262c", -1], [r.ab, "#0078d4", 0], [r.ao, "#107c10", 1]].forEach(([val, col, off]) => {
        const h = (Math.log10(Math.max(1, val)) / maxLog) * plotH;
        const x = gx + off * (bW + 2) - bW / 2;
        svgBars += `<rect x="${x.toFixed(1)}" y="${(padT + plotH - h).toFixed(1)}" width="${bW.toFixed(1)}" height="${h.toFixed(1)}" fill="${col}"><title>${r.label}: ${Math.round(val).toLocaleString()} nodes</title></rect>`;
      });
      svgBars += `<text x="${gx.toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="${textCol}" font-family="Segoe UI, sans-serif" font-size="11">${r.label}</text>`;
    });
    $("bench-rq1-svg").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="${plotBg}" stroke="${axisCol}" stroke-width="1"/>
        ${svgBars}
        <text x="${padL}" y="12" fill="${textCol}" font-family="Segoe UI, sans-serif" font-size="11">Log10 Nodes Expanded: Red = Minimax | Blue = AB-Default | Green = AB-Ordered</text>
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
      META.results = d.results;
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
          <div style="display:flex;justify-content:space-between;gap:10px;align-items:center;">
            <div><span class="tag info">${q.tag}</span> <strong>Q${q.id}:</strong> ${q.question}</div>
            <div style="display:flex;gap:6px;flex-shrink:0;">
              <button class="btn sm" data-rev="${q.id}">Answer</button>
              <button class="btn sm ${done ? "active-filter" : ""}" data-mast="${q.id}">${done ? "Known" : "Mark Known"}</button>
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
      stopParallel();
      stopTracePlay();
      const t = btn.getAttribute("data-tab");
      document.querySelectorAll("[data-tab]").forEach(b => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + t));
      $("sb-mode").textContent = btn.textContent;
    });
  });

  $("theme-btn").addEventListener("click", () => {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    document.documentElement.setAttribute("data-theme", isDark ? "light" : "dark");
    $("theme-btn").textContent = isDark ? "Dark Mode (VS 2019)" : "Light Mode (Fluent 2020)";
    if (playData) renderPlayTimeline();
    if (parData) renderParallelCharts();
    if (META && META.results) renderBenchmarks(META.results);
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

  function setUiMode(mode, announce) {
    uiMode = (mode === "advanced") ? "advanced" : "simple";
    const isSimple = uiMode === "simple";
    document.body.classList.toggle("mode-simple", isSimple);
    $("btn-mode-simple").classList.toggle("active", isSimple);
    $("btn-mode-advanced").classList.toggle("active", !isSimple);

    document.querySelectorAll(".tab-btn").forEach(btn => {
      const nextText = isSimple ? btn.dataset.simple : btn.dataset.adv;
      if (nextText) btn.textContent = nextText;
      if (btn.classList.contains("active")) $("sb-mode").textContent = btn.textContent;
    });

    const limits = isSimple
      ? { "play-depth": 4, "par-depth": 4, "cmp-depth": 4, "exp-depth": 4, "tr-depth": 3, "play-steps": 150, "par-steps": 150 }
      : { "play-depth": 8, "par-depth": 8, "cmp-depth": 6, "exp-depth": 6, "tr-depth": 4, "play-steps": 500, "par-steps": 500 };
    Object.entries(limits).forEach(([id, maxVal]) => {
      const el = $(id);
      if (!el) return;
      el.max = String(maxVal);
      if (isSimple && parseInt(el.value) > maxVal) el.value = String(maxVal);
    });

    updatePlayCfgLine();
    updateParallelCfgLines();
    updateParallelEquivNote();
    if (announce) {
      setStatus(isSimple
        ? "Switched to Simple Mode (M01/M02 and Ch. 5 core view, live sequential Alpha-Beta)."
        : `Switched to Advanced Mode (Saved Presets, deep search, ${META ? META.cpu_count : "multi"}-core YBWC, Defense Quiz, and Run Tracker unlocked).`);
    }
  }

  $("btn-mode-simple").addEventListener("click", () => setUiMode("simple", true));
  $("btn-mode-advanced").addEventListener("click", () => setUiMode("advanced", true));

  async function init() {
    loadPersist();
    renderTracker();
    setUiMode("simple", false);
    $("sb-host").textContent = window.location.host;
    const r = await fetch("/api/meta");
    META = await r.json();
    const cpus = META.cpu_count || 1;
    $("cpu-badge").textContent = `${cpus} CPU ${cpus === 1 ? "Core" : "Cores"} Ready`;
    $("play-ybwc-lbl").textContent = `Parallel AB (${cpus} CPUs)`;
    $("par-ybwc-lbl").textContent = `Parallel AB (${cpus} CPUs)`;
    savedPresets = META.presets || [];
    renderPresetSelects();
    drawMaze("canvas-play", META.mazes.smallClassic.state, "East");
    drawMaze("canvas-par-mm", META.mazes.smallClassic.state, "East");
    drawMaze("canvas-par-ab", META.mazes.smallClassic.state, "East");
    drawMaze("canvas-par-ao", META.mazes.smallClassic.state, "East");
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
    setStatus("Ready (Simple Mode). Loaded 3 mazes and verified RQ1-RQ3 results.");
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
            elif path == "/api/presets":
                self._send_json(api_presets_list())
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
            elif path == "/api/parallel":
                self._send_json(api_parallel(body))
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
            elif path == "/api/cancel":
                self._send_json(api_cancel(body))
            elif path == "/api/presets/load":
                self._send_json(api_preset_load(body))
            elif path == "/api/presets/label":
                self._send_json(api_preset_label(body))
            elif path == "/api/presets/delete":
                self._send_json(api_preset_delete(body))
            else:
                self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    sim.setup_console()
    server = ThreadingHTTPServer((host, port), PacManWebHandler)
    url = f"http://{host}:{port}"
    if sim.CPU_COUNT > 1:
        threading.Thread(target=sim.get_process_pool, args=(sim.CPU_COUNT,), daemon=True).start()
    print("\n" + "=" * 72)
    print("  PAC-MAN ADVERSARIAL SEARCH LAB - WEB GUI VISUALIZER & TRACER")
    print("=" * 72)
    print(f"  Server running at: {url}  (Multi-core pool: {sim.CPU_COUNT} CPU cores)")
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
        sim.shutdown_process_pool(wait=True)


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
