"""Makespan-aware coalition formation, allocation and scheduling with OR-Tools CP-SAT (Eq. 1).

min  W*T_max + sum_{v,r} y_{v,r}                       (lambda = 1/W penalises large coalitions)
s.t. sum_{r: k in S(r)} y_{v,r} >= 1      for all v, k in K_v      (skill coverage)
     sum_r cap_r y_{v,r} >= m_v           for all v                (mass, SMART-LLM robots)
     s_u + d_u <= s_v                     for all (u,v) in E       (precedence)
     per-robot circuit over its subtasks with sequence-dependent travel times (NoOverlap_tau)
     T_max >= s_v + d_v
Members of a coalition share the start time s_v.
"""
from __future__ import annotations

import time
from itertools import combinations

from ortools.sat.python import cp_model

from ..graph import Schedule
from .instance import AllocInstance

W = 100  # makespan weight; lambda = 1/W per assigned robot


def solve_cpsat(inst: AllocInstance, time_limit=2.0, hint: Schedule | None = None, workers=2) -> Schedule:
    t0 = time.time()
    m = cp_model.CpModel()
    V, R = inst.ids, inst.robots
    if not V:
        return Schedule(team={}, start={}, order={r: [] for r in R}, makespan=0, solver="cpsat", status="EMPTY")
    big_travel = max([inst.travel(inst.rloc[r], inst.sloc[v]) for r in R for v in V] +
                     [inst.travel(inst.eloc[u], inst.sloc[v]) for u in V for v in V] + [0])
    H = int(sum(inst.dur.values()) + big_travel * (len(V) + 1) + max(inst.release.values(), default=0)
            + max(inst.est.values(), default=0) + 10)

    y = {}
    for v in V:
        for r in R:
            if (v, r) in inst.forbid:
                continue
            if not set(inst.skills[r]) & set(inst.K[v]):
                continue
            y[v, r] = m.NewBoolVar(f"y_{v}_{r}")
    s = {v: m.NewIntVar(int(inst.est.get(v, 0)), H, f"s_{v}") for v in V}
    T = m.NewIntVar(0, H, "T")

    for v in V:
        for k in inst.K[v]:
            cands = [y[v, r] for r in R if (v, r) in y and k in inst.skills[r]]
            if not cands:
                return Schedule(team={}, start={}, order={}, solver="cpsat", status=f"INFEASIBLE: no robot for skill {k} in {v}")
            m.AddBoolOr(cands)
        if inst.mass.get(v, 0) > 0:
            m.Add(sum(int(round(inst.cap[r] * 1000)) * y[v, r] for r in R if (v, r) in y)
                  >= int(round(inst.mass[v] * 1000)))
        m.Add(T >= s[v] + int(inst.dur[v]))
    for u, v in inst.edges:
        m.Add(s[v] >= s[u] + int(inst.dur[u]))

    # per-robot circuit with sequence-dependent travel (node 0 = robot's release location)
    for r in R:
        mine = [v for v in V if (v, r) in y]
        node = {v: i + 1 for i, v in enumerate(mine)}
        arcs = []
        unused = m.NewBoolVar(f"unused_{r}")
        arcs.append((0, 0, unused))
        for v in mine:
            arcs.append((node[v], node[v], y[v, r].Not()))
            m.AddImplication(unused, y[v, r].Not())
            a = m.NewBoolVar(f"a0_{r}_{v}")
            arcs.append((0, node[v], a))
            m.Add(s[v] >= int(inst.release[r]) + int(inst.travel(inst.rloc[r], inst.sloc[v]))).OnlyEnforceIf(a)
            b = m.NewBoolVar(f"b0_{r}_{v}")
            arcs.append((node[v], 0, b))
            for u in mine:
                if u == v:
                    continue
                c = m.NewBoolVar(f"c_{r}_{u}_{v}")
                arcs.append((node[u], node[v], c))
                m.Add(s[v] >= s[u] + int(inst.dur[u]) + int(inst.travel(inst.eloc[u], inst.sloc[v]))).OnlyEnforceIf(c)
        if mine:
            m.AddBoolOr([y[v, r] for v in mine] + [unused])
        m.AddCircuit(arcs)

    m.Minimize(W * T + sum(y.values()))

    if hint is not None:
        for (v, r), var in y.items():
            if v in hint.team:
                m.AddHint(var, int(r in hint.team[v]))
        for v in V:
            if v in hint.start:
                m.AddHint(s[v], int(max(hint.start[v], inst.est.get(v, 0))))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = 0
    st = solver.Solve(m)
    status = solver.StatusName(st)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Schedule(team={}, start={}, order={}, solver="cpsat", status=status, solve_time=time.time() - t0)
    team = {v: [r for r in R if (v, r) in y and solver.Value(y[v, r])] for v in V}
    start = {v: solver.Value(s[v]) for v in V}
    order = {r: sorted([v for v in V if r in team[v]], key=lambda v: (start[v], v)) for r in R}
    return Schedule(team=team, start=start, order=order, makespan=solver.Value(T), solver="cpsat",
                    status=status, solve_time=time.time() - t0)


def candidate_teams(inst: AllocInstance, v, max_size=None):
    R = inst.robots
    max_size = max_size or len(R)
    for k in range(1, max_size + 1):
        found = [list(c) for c in combinations(R, k) if inst.can_cover(v, c)]
        if found:
            return found
    return []
