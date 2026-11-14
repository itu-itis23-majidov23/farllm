"""SMART-LLM baseline: faithful port of scripts/run_llm.py (same three prompts, message structure
and token limits as the GPT-4 path) to a local Ollama model, followed by tracing of the generated
code into a TaskGraph with the LLM's own coalitions and robot assignments."""
from __future__ import annotations

import runpy

from ..benchmark import SMART
from ..graph import Schedule
from ..llm.client import LLM
from .trace import trace_code

ACTIONS = runpy.run_path(str(SMART / "resources" / "actions.py"))["ai2thor_actions"]
PROMPTS = SMART / "data" / "pythonic_plans"
SYS_ALLOC = ("You are a Robot Task Allocation Expert. Determine whether the subtasks must be performed sequentially or in "
             "parallel, or a combination of both based on your reasoning. In the case of Task Allocation based on Robot "
             "Skills alone - First check if robot teams are required. Then Ensure that robot skills or robot team skills "
             "match the required skills for the subtask when allocating. Make sure that condition is met. In the case of "
             "Task Allocation based on Mass alone - First check if robot teams are required. Then Ensure that robot mass "
             "capacity or robot team combined mass capacity is greater than or equal to the mass for the object when "
             "allocating. Make sure that condition is met. In both the Task Task Allocation based on Mass alone and Task "
             "Allocation based on Skill alone, if there are multiple options for allocation, pick the best available "
             "option by reasoning to the best of your ability.")


def robot_dicts(robots):
    from ..benchmark import load_robot_library
    lib = load_robot_library()
    out = []
    for r in robots:
        d = dict(lib[r.library_id - 1])
        d["name"] = r.name
        out.append(d)
    return out


def scene_objects(env):
    return [{"name": o["objectType"], "mass": o["mass"]} for o in env.objects()]


def smartllm_plan(llm: LLM, instruction, env, robots, objects=None):
    """Run the three SMART-LLM stages. Returns dict with texts."""
    objects_ai = f"\n\nobjects = {objects or scene_objects(env)}"
    header = f"from skills import {ACTIONS}\nimport time\nimport threading"
    rd = robot_dicts(robots)

    # 1) decomposition
    prompt = header + objects_ai + "\n\n" + (PROMPTS / "train_task_decompose.py").read_text()
    decomposed = llm.chat([{"role": "user", "content": f"{prompt}\n\n# Task Description: {instruction}"}],
                          max_tokens=1300, tag="smart_decompose")
    # 2) allocation solution
    prompt = header + "\n\n" + (PROMPTS / "train_task_allocation_solution.py").read_text() + "\n\n"
    cur = prompt + decomposed
    cur += "\n# TASK ALLOCATION"
    cur += (f"\n# Scenario: There are {len(rd)} robots available, The task should be performed using the minimum "
            "number of robots necessary. Robots should be assigned to subtasks that match its skills and mass capacity. "
            "Using your reasoning come up with a solution to satisfy all contraints.")
    cur += f"\n\nrobots = {rd}"
    cur += f"\n{objects_ai}"
    cur += ("\n\n# IMPORTANT: The AI should ensure that the robots assigned to the tasks have all the necessary skills to "
            "perform the tasks. IMPORTANT: Determine whether the subtasks must be performed sequentially or in parallel, "
            "or a combination of both and allocate robots based on availablitiy. ")
    cur += "\n# SOLUTION  \n"
    allocation = llm.chat([{"role": "system", "content": SYS_ALLOC},
                           {"role": "system", "content": "You are a Robot Task Allocation Expert"},
                           {"role": "user", "content": cur}], max_tokens=400, tag="smart_allocate")
    # 3) code
    prompt = header + objects_ai + "\n\n" + (PROMPTS / "train_task_allocation_code.py").read_text() + "\n\n"
    cur = prompt + decomposed + "\n# TASK ALLOCATION" + f"\n\nrobots = {rd}" + allocation + "\n# CODE Solution  \n"
    code = llm.chat([{"role": "system", "content": "You are a Robot Task Allocation Expert"},
                     {"role": "user", "content": cur}], max_tokens=1400, tag="smart_code")
    return {"decomposed": decomposed, "allocation": allocation, "code": code}


def plan_to_graph(texts, robots):
    rd = robot_dicts(robots)
    g, err = trace_code(texts["code"], rd)
    return g, err


def traced_schedule(graph, robots, lenient=False):
    """Use the LLM's own assignment: team = robots named in each traced subtask. With lenient=True a
    subtask the LLM left without a robot is given to the first robot (as if robot_list[0] were passed)."""
    names = {r.name for r in robots}
    team, order, start = {}, {r.name: [] for r in robots}, {}
    for k, s in enumerate(graph.subtasks):
        t = [x for x in (s.fixed_team or []) if x in names]
        if lenient and not t:
            t = [robots[0].name]
        if s.performers:
            s.performers = [p if p in names else None for p in s.performers]
        team[s.id] = t
        start[s.id] = k
        for r in t:
            order[r].append(s.id)
    return Schedule(team=team, start=start, order=order, solver="llm", status="TRACED")
