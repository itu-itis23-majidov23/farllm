import itertools
import random

from farllm.alloc.cpsat import solve_cpsat
from farllm.alloc.greedy import solve_greedy
from farllm.alloc.instance import AllocInstance


def make_inst(seed, n=4, robots=2, edges=None, het=False):
    rng = random.Random(seed)
    ids = [f"v{i}" for i in range(n)]
    pos = {f"S:{v}": rng.randint(0, 10) for v in ids}
    pos.update({f"E:{v}": rng.randint(0, 10) for v in ids})
    R = [f"r{i}" for i in range(robots)]
    pos.update({f"R:{r}": rng.randint(0, 10) for r in R})
    skills = {r: {"GoToObject", "PickupObject", "PutObject", "SwitchOn"} for r in R}
    K = {v: ["GoToObject", rng.choice(["PickupObject", "SwitchOn"])] for v in ids}
    if het:
        skills[R[0]] = {"GoToObject", "SwitchOn"}
    return AllocInstance(ids=ids, K=K, mass={v: 0 for v in ids}, dur={v: rng.randint(1, 6) for v in ids},
                         edges=edges or [], est={v: 0 for v in ids}, robots=R, skills=skills,
                         cap={r: 100 for r in R}, release={r: 0 for r in R}, rloc={r: f"R:{r}" for r in R},
                         sloc={v: f"S:{v}" for v in ids}, eloc={v: f"E:{v}" for v in ids},
                         travel=lambda a, b: abs(pos[a] - pos[b]))


def brute_force(inst):
    """Optimal makespan with single-robot assignments (coalitions never help when one robot covers K)."""
    best = 10 ** 9
    V, R = inst.ids, inst.robots
    for assign in itertools.product(R, repeat=len(V)):
        if not all(inst.can_cover(v, [r]) for v, r in zip(V, assign)):
            continue
        per = {r: [v for v, a in zip(V, assign) if a == r] for r in R}
        for perms in itertools.product(*[list(itertools.permutations(per[r])) for r in R]):
            seq = dict(zip(R, perms))
            start = {}
            changed = True
            ok = True
            # fixed-point earliest start computation (DAG => converges)
            for _ in range(len(V) + 2):
                changed = False
                for r in R:
                    t, loc = 0, inst.rloc[r]
                    for v in seq[r]:
                        st = max(t + inst.travel(loc, inst.sloc[v]),
                                 max([start.get(u, 0) + inst.dur[u] for u, w in inst.edges if w == v] + [0]))
                        if start.get(v) != st:
                            start[v] = st
                            changed = True
                        t, loc = st + inst.dur[v], inst.eloc[v]
                if not changed:
                    break
            if changed:
                ok = False
            if ok:
                best = min(best, max(start[v] + inst.dur[v] for v in V))
    return best


def test_cpsat_matches_bruteforce():
    for seed in range(8):
        edges = [("v0", "v2")] if seed % 2 else []
        inst = make_inst(seed, edges=edges, het=(seed % 3 == 0))
        sol = solve_cpsat(inst, time_limit=5)
        assert sol.status == "OPTIMAL", sol.status
        assert sol.makespan == brute_force(inst), (seed, sol.makespan, brute_force(inst))


def test_greedy_feasible_and_not_better():
    for seed in range(8):
        inst = make_inst(seed, edges=[("v1", "v3")])
        g = solve_greedy(inst)
        c = solve_cpsat(inst, time_limit=5)
        assert g.status == "FEASIBLE"
        assert g.makespan >= c.makespan


def test_mass_coalition():
    inst = make_inst(1, n=2, robots=3)
    inst.cap = {"r0": 1.0, "r1": 1.0, "r2": 0.5}
    inst.mass = {"v0": 1.8, "v1": 0.2}
    sol = solve_cpsat(inst, time_limit=5)
    assert sum(inst.cap[r] for r in sol.team["v0"]) >= 1.8
    assert len(sol.team["v1"]) == 1
