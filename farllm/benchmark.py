"""SMART-LLM benchmark loader (36 tasks, 7 floor plans) with documented ground-truth fixes.

The released `data/final_test/*.json` files are not valid JSON on every line (Python `None`,
missing brackets, missing fields) and a few ground-truth entries contain typos. We parse them
tolerantly and apply the explicit fixes in `GT_FIXES`; every fix is listed in the report.
"""
from __future__ import annotations

import json
import re
import runpy
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMART = ROOT / "third_party" / "SMART-LLM"
FLOOR_PLANS = [6, 15, 21, 201, 209, 303, 414]

# (floor_plan, line index) -> replacement fields. Each entry is reported in the paper.
GT_FIXES = {
    (209, 0): dict(object_states=[{"name": "FloorLamp", "contains": [], "state": "OFF"}], trans=0, max_trans=0),
    (209, 2): dict(object_states=[{"name": "Box", "contains": ["Watch"], "state": None},
                                  {"name": "CoffeeTable", "contains": ["WateringCan"], "state": None}]),
    (21, 5): dict(trans=1, max_trans=1),
    (414, 1): dict(object_states=[{"name": "GarbageCan", "contains": ["Cloth"], "state": None}]),
    (414, 2): dict(object_states=[{"name": "Sink", "contains": ["SoapBar", "DishSponge"], "state": None}]),
    (414, 3): dict(object_states=[{"name": "Cabinet", "contains": ["Plunger"], "state": None},
                                  {"name": "LightSwitch", "contains": [], "state": "OFF"}]),
}

CATEGORY = {  # SMART-LLM task categories (Elemental / Simple / Compound / Complex), by robot set & task
}


@dataclass
class Robot:
    idx: int            # 0-based agent id within the episode
    name: str           # robot1..robotN (episode-local, as in SMART-LLM)
    library_id: int     # 1-based id in SMART-LLM resources/robots.py
    skills: list
    capacity: float     # mass capacity (kg)

    def as_prompt_dict(self):
        return {"name": self.name, "skills": list(self.skills), "mass": self.capacity}


@dataclass
class Task:
    tid: str
    floor_plan: int
    line: int
    instruction: str
    robot_ids: list
    gt: list
    trans: int
    max_trans: int
    robots: list = field(default_factory=list)

    @property
    def n_robots(self):
        return len(self.robot_ids)


def load_robot_library():
    ns = runpy.run_path(str(SMART / "resources" / "robots.py"))
    return ns["robots"]


def make_robots(robot_ids):
    lib = load_robot_library()
    out = []
    for i, rid in enumerate(robot_ids):
        r = lib[rid - 1]
        cap = r.get("mass_capacity", r.get("mass", 100))
        out.append(Robot(idx=i, name=f"robot{i+1}", library_id=rid, skills=list(r["skills"]), capacity=float(cap)))
    return out


def _parse_line(line: str) -> dict:
    s = line.strip()
    s = re.sub(r":\s*None", ": null", s)
    # two lines in FloorPlan303 miss the closing bracket of object_states
    s = re.sub(r'("state":\s*"[A-Z]+"\})\s*,\s*"trans"', r'\1], "trans"', s)
    s = s.replace('"object_states" : [{"name": "Bed", "contains": ["Laptop"], "state": null}, "trans"',
                  '"object_states" : [{"name": "Bed", "contains": ["Laptop"], "state": null}], "trans"')
    d = json.loads(s)
    return {
        "task": d["task"].strip(),
        "robot list": d["robot list"],
        "object_states": d.get("object_states", []),
        "trans": d.get("trans", 0),
        "max_trans": d.get("max_trans", 0),
    }


def _clean_gt(gt):
    out = []
    for g in gt:
        st = g.get("state")
        if st in (None, "None", "none"):
            st = None
        out.append({"name": g["name"].strip().rstrip(","), "contains": [c.strip() for c in g.get("contains", [])],
                    "state": st})
    return out


def load_tasks() -> list[Task]:
    tasks = []
    for fp in FLOOR_PLANS:
        text = (SMART / "data" / "final_test" / f"FloorPlan{fp}.json").read_text()
        lines = [l for l in text.splitlines() if l.strip()]
        for i, line in enumerate(lines):
            d = _parse_line(line)
            fix = GT_FIXES.get((fp, i), {})
            gt = fix.get("object_states", d["object_states"])
            t = Task(tid=f"FP{fp}_{i}", floor_plan=fp, line=i, instruction=d["task"],
                     robot_ids=list(d["robot list"]), gt=_clean_gt(gt),
                     trans=int(fix.get("trans", d["trans"])), max_trans=int(fix.get("max_trans", d["max_trans"])))
            t.robots = make_robots(t.robot_ids)
            tasks.append(t)
    return tasks


if __name__ == "__main__":
    ts = load_tasks()
    print(len(ts), "tasks")
    for t in ts:
        print(t.tid, t.n_robots, t.trans, t.max_trans, t.instruction, t.gt)
