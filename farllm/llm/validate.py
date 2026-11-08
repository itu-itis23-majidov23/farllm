"""Symbolic task-graph validator. It uses the scene (object types, affordances, open/closed state)
and the robot library only; it never reads the benchmark's ground-truth goal states."""
from __future__ import annotations

from ..baselines.trace import derived_effects
from ..graph import ALL_SKILLS, TaskGraph

AFFORD = {"PickupObject": ("pickup", "pickupable"), "OpenObject": ("any", "openable"), "CloseObject": ("any", "openable"),
          "SwitchOn": ("toggle", "toggleable"), "SwitchOff": ("toggle", "toggleable"), "SliceObject": ("any", "sliceable"),
          "BreakObject": ("any", "breakable")}


def validate(graph: TaskGraph, env, robots, normalize=True):
    """Return a list of human-readable errors (empty => valid). With normalize=True the graph's
    effects are replaced by the effects implied by its actions (inconsistent predictions dropped)."""
    errs = []
    subs = graph.subtasks
    if not subs:
        return ["The plan has no subtasks."]
    ids = [s.id for s in subs]
    if len(set(ids)) != len(ids):
        errs.append("Subtask ids must be unique.")
    idset = set(ids)
    for s in subs:
        s.after = [u for u in dict.fromkeys(s.after) if u != s.id]
        for u in s.after:
            if u not in idset:
                errs.append(f"{s.id}: 'after' references unknown subtask {u}.")
    if graph.topo_order() is None:
        errs.append("The 'after' relation has a cycle; subtasks must form a DAG.")
    all_skills = set().union(*[set(r.skills) for r in robots])
    total_cap = sum(r.capacity for r in robots)
    for s in subs:
        if not s.actions:
            errs.append(f"{s.id}: subtask has no actions.")
            continue
        hand = None
        opened = set()
        for a in s.actions:
            if a.skill not in ALL_SKILLS:
                errs.append(f"{s.id}: unknown skill {a.skill}.")
                continue
            if a.skill not in all_skills:
                errs.append(f"{s.id}: no robot in the team has skill {a.skill}.")
            if not a.obj or not env.candidates(a.obj):
                errs.append(f"{s.id}: object '{a.obj}' does not exist in the scene.")
                continue
            if a.skill in AFFORD:
                purpose, flag = AFFORD[a.skill]
                if not any(o.get(flag) for o in env.candidates(a.obj, purpose)):
                    errs.append(f"{s.id}: {a.skill} is not possible on {a.obj} (not {flag}).")
            if a.skill == "OpenObject":
                opened.add(a.obj.lower())
            if a.skill == "PickupObject":
                if hand is not None and hand.lower() != a.obj.lower():
                    errs.append(f"{s.id}: PickupObject({a.obj}) while still holding {hand}; put it down first.")
                inside_closed = [env.closed_container(o["objectId"]) for o in env.candidates(a.obj, "pickup")]
                if inside_closed and all(inside_closed):
                    rec = env.obj(inside_closed[0])["objectType"]
                    if rec.lower() not in opened and not _opened_before(graph, s, rec):
                        errs.append(f"{s.id}: {a.obj} is inside the closed {rec}; add OpenObject({rec}) before picking it up.")
                hand = a.obj
            if a.skill == "PutObject":
                if not a.target or not env.candidates(a.target, "receptacle"):
                    errs.append(f"{s.id}: PutObject({a.obj}) needs a valid receptacle 'target'.")
                elif hand is None or hand.lower() != a.obj.lower():
                    errs.append(f"{s.id}: PutObject({a.obj}, {a.target}) without PickupObject({a.obj}) earlier in the same subtask.")
                else:
                    recs = env.candidates(a.target, "receptacle")
                    if recs and all(o.get("openable") and not o.get("isOpen") for o in recs) \
                            and a.target.lower() not in opened and not _opened_before(graph, s, a.target):
                        errs.append(f"{s.id}: {a.target} is closed; add OpenObject({a.target}) before PutObject.")
                hand = None
            if a.skill in ("DropHandObject", "ThrowObject"):
                hand = None
        if not set(s.required_skills) <= all_skills:
            errs.append(f"{s.id}: no coalition of the available robots has skills {sorted(set(s.required_skills) - all_skills)}.")
        for name in s.picked_objects:
            c = env.candidates(name, "pickup")
            if c and min(o.get("mass", 0) for o in c) > total_cap + 1e-9:
                errs.append(f"{s.id}: {name} is too heavy for the whole team.")
        if normalize:
            s.effects = derived_effects(s.actions)
    errs += goal_coverage(graph, env)
    return errs


def goal_coverage(graph, env):
    """Each goal the LLM listed must involve at least one object that some subtask touches."""
    from ..env.thor_env import ALIASES, norm
    types_ = env.object_types()
    touched = set()
    for s in graph.subtasks:
        for name in s.objects:
            touched |= {o["objectType"].replace("Sliced", "") for o in env.candidates(name)}
    errs = []
    for g in graph.goals:
        gn = norm(g)
        words = {norm(w) for w in g.split()}
        mentioned = {t for t in types_ if len(norm(t)) > 2 and norm(t) in gn}
        mentioned |= {ALIASES[w] for w in words if w in ALIASES and ALIASES[w] in types_}
        mentioned = {t.replace("Sliced", "") for t in mentioned}
        if mentioned and not (mentioned & touched):
            errs.append(f"Goal '{g}' is not achieved by any subtask (none uses {', '.join(sorted(mentioned))}).")
    return errs


def _opened_before(graph, s, rec):
    """True if some (transitive) predecessor of s opens `rec`."""
    by = graph.by_id()
    seen, stack = set(), list(s.after)
    while stack:
        u = stack.pop()
        if u in seen or u not in by:
            continue
        seen.add(u)
        if any(a.skill == "OpenObject" and a.obj.lower() == rec.lower() for a in by[u].actions):
            return True
        stack += by[u].after
    return False
