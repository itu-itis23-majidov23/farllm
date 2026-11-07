"""Build allocation instances (durations, travel times, masses) from the simulator and a task graph."""
from __future__ import annotations

from .instance import AllocInstance


def subtask_geometry(env, s, from_cell=None):
    """(start_cell, end_cell, duration) estimate for subtask s using the reachable-position grid."""
    cur, start, dur = None, None, 0
    for a in s.actions:
        name = a.target if a.skill == "PutObject" and a.target else a.obj
        cell = env.name_cell(name, cur or from_cell) if name else None
        if a.skill != "GoToObject":
            dur += 1
        if cell is None:
            continue
        if start is None:
            start = cell
        if cur is not None and cell != cur:
            dur += env.path_len(cur, cell)
        cur = cell
    if start is None:
        start = cur = from_cell or next(iter(env.cells))
    return start, cur, max(dur, 1)


def subtask_mass(env, s):
    m = 0.0
    for name in s.picked_objects:
        cands = env.candidates(name, "pickup")
        if cands:
            m = max(m, min(o.get("mass", 0.0) for o in cands))
    return m


def build_instance(env, graph, robots, pending=None, release=None, rloc=None, est=None, forbid=None):
    subs = [s for s in graph.subtasks if pending is None or s.id in pending]
    ids = [s.id for s in subs]
    geo = {s.id: subtask_geometry(env, s) for s in subs}
    alive = [r for r in robots]
    return AllocInstance(
        ids=ids,
        K={s.id: s.required_skills for s in subs},
        mass={s.id: subtask_mass(env, s) for s in subs},
        dur={v: geo[v][2] for v in ids},
        edges=[(u, v) for (u, v) in graph.edges() if u in ids and v in ids],
        est={v: (est or {}).get(v, 0) for v in ids},
        robots=[r.name for r in alive],
        skills={r.name: set(r.skills) for r in alive},
        cap={r.name: r.capacity for r in alive},
        release={r.name: (release or {}).get(r.name, 0) for r in alive},
        rloc={r.name: (rloc or {}).get(r.name, env.agent_cell[r.idx]) for r in alive},
        sloc={v: geo[v][0] for v in ids},
        eloc={v: geo[v][1] for v in ids},
        travel=env.path_len,
        forbid=set(forbid or ()),
    )
