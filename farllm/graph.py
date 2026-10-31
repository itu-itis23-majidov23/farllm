"""Typed task graph G=(V,E) shared by the LLM decomposer, validator, allocators and executor."""
from __future__ import annotations

from dataclasses import dataclass, field

INTERACTION_SKILLS = ["OpenObject", "CloseObject", "BreakObject", "SliceObject", "SwitchOn", "SwitchOff",
                      "PickupObject", "PutObject", "DropHandObject", "ThrowObject", "PushObject", "PullObject"]
ALL_SKILLS = ["GoToObject"] + INTERACTION_SKILLS
PREDICATES = ["inside", "isOpen", "isClosed", "isOn", "isOff", "isSliced", "isBroken", "isCooked", "isHeld"]


@dataclass
class Action:
    skill: str
    obj: str
    target: str | None = None   # receptacle for PutObject

    def to_json(self):
        d = {"skill": self.skill, "object": self.obj}
        if self.target:
            d["target"] = self.target
        return d

    def __str__(self):
        return f"{self.skill}({self.obj}{', ' + self.target if self.target else ''})"


@dataclass
class Effect:
    predicate: str
    obj: str
    target: str | None = None

    def to_json(self):
        d = {"predicate": self.predicate, "object": self.obj}
        if self.target:
            d["target"] = self.target
        return d

    def __str__(self):
        return f"{self.predicate}({self.obj}{', ' + self.target if self.target else ''})"


@dataclass
class Subtask:
    id: str
    description: str
    actions: list
    after: list = field(default_factory=list)
    effects: list = field(default_factory=list)
    # filled for traced SMART-LLM plans: fixed team (robot names) chosen by the LLM
    fixed_team: list | None = None
    # per-action performer for traced plans (robot name or None)
    performers: list | None = None

    @property
    def required_skills(self):
        ks = []
        for a in self.actions:
            if a.skill not in ks:
                ks.append(a.skill)
        return ks

    @property
    def objects(self):
        objs = []
        for a in self.actions:
            for o in (a.obj, a.target):
                if o and o not in objs:
                    objs.append(o)
        return objs

    @property
    def picked_objects(self):
        return [a.obj for a in self.actions if a.skill == "PickupObject"]

    def to_json(self):
        return {"id": self.id, "description": self.description,
                "actions": [a.to_json() for a in self.actions], "after": list(self.after),
                "effects": [e.to_json() for e in self.effects]}


@dataclass
class TaskGraph:
    subtasks: list
    goals: list = field(default_factory=list)

    def by_id(self):
        return {s.id: s for s in self.subtasks}

    def edges(self):
        ids = {s.id for s in self.subtasks}
        return [(u, s.id) for s in self.subtasks for u in s.after if u in ids]

    def topo_order(self):
        ids = [s.id for s in self.subtasks]
        indeg = {i: 0 for i in ids}
        succ = {i: [] for i in ids}
        for u, v in self.edges():
            indeg[v] += 1
            succ[u].append(v)
        order, ready = [], [i for i in ids if indeg[i] == 0]
        while ready:
            u = ready.pop(0)
            order.append(u)
            for v in succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
        return order if len(order) == len(ids) else None   # None => cycle

    def to_json(self):
        d = {"subtasks": [s.to_json() for s in self.subtasks]}
        if self.goals:
            d = {"goals": list(self.goals), **d}
        return d

    @staticmethod
    def from_json(d):
        subs = []
        for i, s in enumerate(d.get("subtasks", [])):
            acts = [Action(a.get("skill", ""), a.get("object", ""), a.get("target") or None) for a in s.get("actions", [])]
            effs = [Effect(e.get("predicate", ""), e.get("object", ""), e.get("target") or None) for e in s.get("effects", [])]
            subs.append(Subtask(id=str(s.get("id", f"s{i+1}")), description=s.get("description", ""),
                                actions=acts, after=[str(x) for x in s.get("after", [])], effects=effs))
        return TaskGraph(subs, goals=[str(g) for g in d.get("goals", []) if g])

    def pretty(self):
        lines = []
        for s in self.subtasks:
            lines.append(f"{s.id} after={s.after}: " + "; ".join(str(a) for a in s.actions)
                         + (f"  => {', '.join(str(e) for e in s.effects)}" if s.effects else ""))
        return "\n".join(lines)


@dataclass
class Schedule:
    """Allocation result: team per subtask, planned start, and per-robot subtask order."""
    team: dict            # subtask id -> list of robot names
    start: dict           # subtask id -> planned start (steps)
    order: dict           # robot name -> list of subtask ids
    makespan: float = 0.0
    solver: str = ""
    status: str = ""
    solve_time: float = 0.0
