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
