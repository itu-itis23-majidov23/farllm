"""Seeded failure-injection protocol (contribution C2).

P1  transient action failures: each interaction primitive fails with probability p.
P2  robot dropout: one robot with assigned work stops at a time drawn uniformly in [0.1, 0.5] of the
    method's own nominal makespan; it drops whatever it holds.
P3  relocation: before execution (after planning) one task-relevant pickupable object is moved
    into a closed openable receptacle (drawer/cabinet), so the original plan needs an extra step.
All random draws come from streams seeded by (task, seed, perturbation), so every method uses the
same streams for the same episode. P3 relocations are identical across methods; the P1 action that fails and
the P2 robot and time also depend on the method's own plan.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

CACHE = Path(__file__).resolve().parents[2] / "results" / "perturb"

CONFIGS = {
    "nominal": {},
    "p1_0.05": {"p_fail": 0.05},
    "p1_0.1": {"p_fail": 0.10},
    "p1_0.2": {"p_fail": 0.20},
    "p2": {"dropout": True},
    "p3": {"relocate": True},
    "comb": {"p_fail": 0.10, "dropout": True, "relocate": True},
}


def _rng(*key):
    h = hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


class Perturbation:
    def __init__(self, cfg_name, task, seed):
        self.name = cfg_name
        self.cfg = CONFIGS[cfg_name]
        self.p_fail = self.cfg.get("p_fail", 0.0)
        self.r1 = _rng(task.tid, seed, "p1")
        self.r2 = _rng(task.tid, seed, "p2")
        self.r3 = _rng(task.tid, seed, "p3")
        self.dropout_time = None
        self.dropout_robot = None
        self.relocation = None
        self.task = task
        self.seed = seed

    def draw_action_failure(self):
        return self.p_fail > 0 and self.r1.random() < self.p_fail

    def set_dropout(self, nominal_makespan, robots_with_work):
        if not self.cfg.get("dropout") or not robots_with_work:
            return
        frac = self.r2.uniform(0.1, 0.5)
        self.dropout_robot = self.r2.choice(sorted(robots_with_work))
        self.dropout_time = max(1, int(round(frac * max(nominal_makespan, 1))))

    def apply_relocation(self, env):
        """Move one task-relevant object into a closed drawer/cabinet. Returns info dict or None."""
        if not self.cfg.get("relocate"):
            return None
        cache = CACHE / f"{self.task.tid}_s{self.seed}.json"
        if cache.exists():
            c = json.loads(cache.read_text())
            if c is None:
                return None
            info = self._place_inside(env, c["object_id"], c["receptacle_id"], points=[c["point"]])
            if info:
                self.relocation = info
                return info
        info = self._search(env)
        CACHE.mkdir(parents=True, exist_ok=True)
        if not cache.exists():
            cache.write_text(json.dumps(info))
        return info

    def _search(self, env):
        names = []
        for g in self.task.gt:
            names += list(g.get("contains") or [])
            if g.get("state") in ("SLICED", "COOKED", "PICKED", "BROKEN", "HOT"):
                names.append(g["name"])
        objs = []
        for n in names:
            for o in env.candidates(n, "pickup"):
                if o.get("pickupable") and o["objectId"] not in [x["objectId"] for x in objs]:
                    objs.append(o)
        targets = {g["name"].lower() for g in self.task.gt if g.get("contains")}
        task_words = self.task.instruction.lower().replace(" ", "")
        pref = {"Drawer": 0, "Cabinet": 0, "Box": 1, "Safe": 1, "Microwave": 2, "Fridge": 2}
        recs = [o for o in env.objects() if o["objectType"] in pref and o.get("openable") and o.get("receptacle")
                and o["objectType"].lower() not in targets and o["objectType"].lower() not in task_words]
        self.r3.shuffle(objs)
        self.r3.shuffle(recs)
        recs.sort(key=lambda o: pref[o["objectType"]])
        for o in objs[:3]:
            for rec in recs[:4]:
                info = self._place_inside(env, o["objectId"], rec["objectId"])
                if info:
                    self.relocation = info
                    return info
        return None

    def _place_inside(self, env, oid, rid, points=None):
        o0 = env.obj(oid)
        if o0 is None or env.obj(rid) is None:
            return None
        before = list(o0.get("parentReceptacles") or [])
        env.step(action="OpenObject", objectId=rid, forceAction=True, agentId=0)
        if points is None:
            ev = env.c.step(action="GetSpawnCoordinatesAboveReceptacle", objectId=rid, anywhere=True, agentId=0)
            pts = ev.metadata.get("actionReturn") or []
            self.r3.shuffle(pts)
        else:
            pts = points
        for p in pts[:12]:
            ok, _ = env.step(action="PlaceObjectAtPoint", objectId=oid, position=p, agentId=0)
            if ok:
                for _ in range(3):
                    env.c.step(action="Pass", agentId=0)
                o = env.obj(oid)
                if rid in (o.get("parentReceptacles") or []):
                    env.step(action="CloseObject", objectId=rid, forceAction=True, agentId=0)
                    o = env.obj(oid)
                    if rid in (o.get("parentReceptacles") or []) and env.closed_container(oid):
                        return {"object": o["objectType"], "object_id": oid, "receptacle": env.obj(rid)["objectType"],
                                "receptacle_id": rid, "point": p,
                                "from": [env.obj(b)["objectType"] for b in before if env.obj(b)]}
        env.step(action="CloseObject", objectId=rid, forceAction=True, agentId=0)
        return None
