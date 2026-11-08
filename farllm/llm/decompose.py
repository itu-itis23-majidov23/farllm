"""LLM task-graph decomposition (schema-constrained), validator-guided repair, and event-(iii)
subgraph revision. Few-shot demonstrations are SMART-LLM's own five decomposition examples,
converted automatically from their Pythonic form to our JSON task-graph form."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..baselines.trace import trace_code
from ..benchmark import SMART
from ..graph import TaskGraph
from .client import LLM, parse_json
from .schema import task_graph_schema
from .validate import validate

SYSTEM = """You are a task planner for a team of household robots in the AI2-THOR simulator.
Decompose the instruction into a task graph of subtasks and output it as JSON.
Rules:
- Each subtask is one coherent goal (e.g. "put the apple in the fridge") with the ordered primitive actions a robot executes.
- Actions use the skills GoToObject, OpenObject, CloseObject, BreakObject, SliceObject, SwitchOn, SwitchOff, PickupObject, PutObject, DropHandObject, ThrowObject, PushObject, PullObject.
- "object" must be an object type that exists in the scene. PutObject puts the held "object" into/onto "target"; for all other skills set "target" to "".
- Go to an object before interacting with it. Pick an object up before putting it somewhere, and hold only one object at a time.
- Open closed receptacles (Fridge, Microwave, Drawer, Cabinet, Box, ...) before putting objects in or taking objects out, and close them afterwards.
- "after" lists the ids of subtasks that must finish before this one can start. Leave it empty for independent subtasks so they can run in parallel.
- "effects" lists the predicates that hold when the subtask is done (inside, isOpen, isClosed, isOn, isOff, isSliced, isBroken, isCooked, isHeld).
- First list the "goals": every part of the instruction as a short phrase. Every goal must be achieved by some subtask.
- Do not assign robots; a solver allocates subtasks to robots."""


def graph_to_prompt_json(g: TaskGraph):
    d = g.to_json()
    for s in d["subtasks"]:
        for a in s["actions"]:
            a.setdefault("target", "")
        for e in s["effects"]:
            e.setdefault("target", "")
    return d


@lru_cache(maxsize=1)
def few_shot():
    txt = (SMART / "data" / "pythonic_plans" / "train_task_decompose.py").read_text()
    shots = []
    for part in txt.split("# Task Description:")[1:]:
        title = part.splitlines()[0].strip()
        g, err = trace_code("#" + part)
        for s in g.subtasks:
            s.description = s.description.replace("_", " ")
        g.goals = [s.description for s in g.subtasks]
        shots.append((title, json.dumps(graph_to_prompt_json(g))))
    return shots


def user_prompt(instruction, object_types, skills):
    return (f"Objects in the scene: {', '.join(sorted(set(object_types)))}\n"
            f"Skills available in the robot team: {', '.join(skills)}\n"
            f"Instruction: {instruction}\nOutput the task graph JSON.")


def build_messages(instruction, object_types, skills):
    msgs = [{"role": "system", "content": SYSTEM}]
    for title, js in few_shot():
        msgs.append({"role": "user", "content": f"Instruction: {title}\nOutput the task graph JSON."})
        msgs.append({"role": "assistant", "content": js})
    msgs.append({"role": "user", "content": user_prompt(instruction, object_types, skills)})
    return msgs


def decompose(llm: LLM, instruction, env, robots, constrained=True, repair_rounds=3):
    """Returns (graph, info). info: rounds, errors per round, valid flag, raw outputs."""
    types_ = env.object_types()
    skills = sorted(set().union(*[set(r.skills) for r in robots]))
    schema = task_graph_schema(types_) if constrained else None
    msgs = build_messages(instruction, types_, skills)
    info = {"rounds": 0, "errors": [], "valid": False, "parse_failures": 0, "raw": []}
    best = None
    for rnd in range(repair_rounds + 1):
        text = llm.chat(msgs, schema=schema, max_tokens=2000, tag=f"decompose{rnd}")
        info["raw"].append(text)
        d = parse_json(text)
        if d is None or not isinstance(d, dict) or "subtasks" not in d:
            info["parse_failures"] += 1
            errs = ["The output is not a JSON object with a 'subtasks' list."]
            g = TaskGraph([])
        else:
            g = TaskGraph.from_json(d)
            errs = validate(g, env, robots)
        info["errors"].append(errs)
        if best is None or len(errs) < best[1]:
            best = (g, len(errs))
        if not errs:
            info["valid"] = True
            info["rounds"] = rnd
            return g, info
        if repair_rounds == 0:
            break
        msgs = msgs + [{"role": "assistant", "content": text},
                       {"role": "user", "content": "The plan is invalid:\n- " + "\n- ".join(errs[:8]) +
                        "\nReturn the corrected complete task graph JSON."}]
        info["rounds"] = rnd + 1
    return best[0], info


REVISE = """Execution feedback: subtask {sid} ("{desc}") failed at action {action}: {err}.
State changes observed since planning: {diff}
Completed subtasks: {done}.
Remaining plan: {remaining}
Rewrite subtask {sid} as ONE replacement subtask with id s{next_id} that still achieves its goal from the current state.
Put every extra action it needs (for example going to and opening a closed container before picking an object up) inside this one subtask, before the original actions.
Keep its "after" as in {sid}. Output the JSON with exactly one goal and one subtask."""


def revise(llm: LLM, instruction, graph, failed, action, err, diff, done, env, robots, repair_rounds=3):
    """Event (iii): ask the LLM to rewrite only the failed subtask; validate the spliced graph."""
    types_ = env.object_types()
    skills = sorted(set().union(*[set(r.skills) for r in robots]))
    remaining = [s for s in graph.subtasks if s.id not in done]
    next_id = 1 + max([int(s.id[1:]) for s in graph.subtasks if s.id[1:].isdigit()] + [0])
    msgs = build_messages(instruction, types_, skills)
    msgs.append({"role": "assistant", "content": json.dumps(graph_to_prompt_json(graph))})
    msgs.append({"role": "user", "content": REVISE.format(
        sid=failed.id, desc=failed.description, action=action, err=err, diff=diff or "none",
        done=", ".join(sorted(done)) or "none", remaining=json.dumps(graph_to_prompt_json(TaskGraph(remaining))),
        next_id=next_id)})
    schema = task_graph_schema(types_, max_subtasks=1)
    info = {"rounds": 0, "errors": [], "valid": False}
    best = None
    for rnd in range(repair_rounds + 1):
        text = llm.chat(msgs, schema=schema, max_tokens=1500, tag=f"revise{rnd}")
        d = parse_json(text) or {"subtasks": []}
        new = TaskGraph.from_json(d).subtasks
        g = splice(graph, failed.id, new, done)
        errs = validate(TaskGraph([s for s in g.subtasks if s.id not in done]), env, robots) if new else ["No subtasks returned."]
        errs += missing_effects(failed, new)
        info["errors"].append(errs)
        if best is None or len(errs) < best[1]:
            best = (g, len(errs))
        if not errs:
            info["valid"] = True
            info["rounds"] = rnd
            return g, info
        msgs = msgs + [{"role": "assistant", "content": text},
                       {"role": "user", "content": "The replacement is invalid:\n- " + "\n- ".join(errs[:8]) +
                        "\nReturn the corrected replacement subtask JSON."}]
        info["rounds"] = rnd + 1
    return best[0], info


GOAL_PREDICATES = {"inside", "isSliced", "isOn", "isOff", "isBroken", "isCooked"}


def _key(e):
    from ..env.thor_env import norm
    return (e.predicate, norm(e.obj), norm(e.target or ""))


def missing_effects(failed, new_subs):
    """The replacement must still achieve the goal effects of the failed subtask."""
    from ..baselines.trace import derived_effects
    want = [e for e in derived_effects(failed.actions) if e.predicate in GOAL_PREDICATES]
    have = {_key(e) for s in new_subs for e in derived_effects(s.actions)}
    return [f"The replacement must still achieve {e} (the goal of {failed.id})." for e in want if _key(e) not in have]


def splice(graph, failed_id, new_subs, done):
    """Replace subtask failed_id by new_subs; successors of failed_id now wait for all new subtasks."""
    old = graph.by_id()[failed_id]
    existing = {s.id for s in graph.subtasks} - {failed_id}
    used = set(existing)
    ren = {}
    for s in new_subs:
        nid = s.id
        k = 1 + max([int(x[1:]) for x in used if x[1:].isdigit()] + [0])
        if nid in used or not nid[1:].isdigit():
            nid = f"s{k}"
        ren[s.id] = nid
        used.add(nid)
    new_ids = set(ren.values())
    out = []
    for s in graph.subtasks:
        if s.id == failed_id:
            for n in new_subs:
                n.id = ren[n.id]
                n.after = [ren.get(u, u) for u in n.after if ren.get(u, u) in (existing | new_ids) and ren.get(u, u) != n.id]
                if not any(u in new_ids for u in n.after):
                    n.after = list(dict.fromkeys(n.after + [u for u in old.after if u in existing]))
                out.append(n)
            continue
        if failed_id in s.after:
            s.after = [u for u in s.after if u != failed_id] + sorted(new_ids)
        out.append(s)
    return TaskGraph(out, goals=graph.goals)
