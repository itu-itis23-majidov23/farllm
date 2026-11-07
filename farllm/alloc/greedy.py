"""Greedy list-scheduling allocator (ablation A2): earliest-finish capable robot or smallest coalition."""
from __future__ import annotations

import time
from itertools import combinations

from ..graph import Schedule
from .instance import AllocInstance


def solve_greedy(inst: AllocInstance, hint=None, **_) -> Schedule:
    t0 = time.time()
    V, R = inst.ids, inst.robots
    avail = dict(inst.release)
    loc = dict(inst.rloc)
    preds = {v: [u for u, w in inst.edges if w == v] for v in V}
    end, team, start = {}, {}, {}
    remaining = list(V)
    while remaining:
        ready = [v for v in remaining if all(u in end for u in preds[v])]
        if not ready:
            return Schedule(team={}, start={}, order={}, solver="greedy", status="INFEASIBLE: cycle")
        best = None
        for v in ready:
            est = max([inst.est.get(v, 0)] + [end[u] for u in preds[v]])
            for k in range(1, len(R) + 1):
                teams = [c for c in combinations(R, k) if inst.can_cover(v, c)]
                for c in teams:
                    st = max([est] + [avail[r] + inst.travel(loc[r], inst.sloc[v]) for r in c])
                    key = (st + inst.dur[v], len(c), V.index(v))
                    if best is None or key < best[0]:
                        best = (key, v, c, st)
                if teams:
                    break   # smallest feasible coalition size only
        if best is None:
            return Schedule(team={}, start={}, order={}, solver="greedy", status="INFEASIBLE: no covering team")
        _, v, c, st = best
        start[v], team[v], end[v] = st, list(c), st + inst.dur[v]
        for r in c:
            avail[r] = end[v]
            loc[r] = inst.eloc[v]
        remaining.remove(v)
    order = {r: sorted([v for v in V if r in team[v]], key=lambda v: (start[v], v)) for r in R}
    return Schedule(team=team, start=start, order=order, makespan=max(end.values(), default=0),
                    solver="greedy", status="FEASIBLE", solve_time=time.time() - t0)
