"""Trace SMART-LLM "Pythonic" plans into a TaskGraph without executing them in the simulator.

The code is exec'd with stub skill functions and a fake `threading` module. Each thread target
(or each top-level call of a plan function) becomes a subtask; `start()`/`join()` structure becomes
stages, and every subtask depends on all subtasks of the previous stage (barrier semantics).
Robot arguments (dicts or lists of dicts) are recorded as the subtask's team and per-action performer.
"""
from __future__ import annotations

import ast
import re
import types

from ..graph import Action, Effect, Subtask, TaskGraph

SKILLS = ["GoToObject", "OpenObject", "CloseObject", "BreakObject", "SliceObject", "SwitchOn", "SwitchOff",
          "CleanObject", "PickupObject", "PutObject", "DropHandObject", "ThrowObject", "PushObject", "PullObject"]


class _Tracer:
    def __init__(self):
        self.subtasks = []      # list of dict(name, actions, performers, team, stage)
        self.stage = 0
        self.current = None     # subtask dict being traced
        self.stage_has_threads = False
        self.implicit = None

    def new_subtask(self, name):
        st = {"name": name, "actions": [], "performers": [], "team": [], "stage": self.stage}
        self.subtasks.append(st)
        return st

    def record(self, skill, args):
        robots, rest = None, list(args)
        if rest and (isinstance(rest[0], dict) or (isinstance(rest[0], (list, tuple)) and rest[0] and
                                                   isinstance(rest[0][0], dict))):
            robots = rest.pop(0)
        names = []
        if isinstance(robots, dict):
            names = [robots.get("name")]
        elif isinstance(robots, (list, tuple)):
            names = [r.get("name") for r in robots if isinstance(r, dict)]
        rest = [str(x) for x in rest if isinstance(x, str)]
        if skill == "PutObject":
            obj, tgt = (rest + ["", ""])[:2]
        else:
            obj, tgt = (rest[0] if rest else ""), None
        obj = obj.split("|")[0]
        if tgt:
            tgt = tgt.split("|")[0]
        st = self.current
        if st is None:
            # skill called outside a thread: implicit sequential subtask (own stage)
            if self.implicit is None:
                if self.stage_has_threads or self.subtasks:
                    self.stage += 1
                self.implicit = self.new_subtask(f"seq{len(self.subtasks)+1}")
                self.stage_has_threads = False
            st = self.implicit
        for n in names:
            if n and n not in st["team"]:
                st["team"].append(n)
        if skill == "PickupObject" and len(names) > 1:
            names = names[:1]
        if skill == "GoToObject" and len(names) > 1:
            names = names[:1]
        st["actions"].append(Action(skill, obj, tgt or None))
        st["performers"].append(names[0] if names else None)


def _strip_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        # the allocated code is the last block that passes robots; otherwise use the last block
        with_robots = [b for b in blocks if "robots[" in b or "robot_list" in b]
        code = (with_robots or blocks)[-1]
    else:
        code = text
    lines = []
    for ln in code.splitlines():
        if re.match(r"^\s*(from skills import|import )", ln):
            continue
        lines.append(ln)
    return "\n".join(lines)


def trace_code(code_text: str, robots=None):
    """Return (TaskGraph, error or None)."""
    tr = _Tracer()

    def make_skill(name):
        def fn(*args, **kwargs):
            tr.record(name, args)
        return fn

    class FakeThread:
        def __init__(self, target=None, args=(), kwargs=None, **_):
            self.target, self.args, self.kwargs = target, args, kwargs or {}
            self.started = False

        def start(self):
            if tr.implicit is not None:
                tr.stage += 1
                tr.implicit = None
            name = getattr(self.target, "__name__", "thread")
            prev = tr.current
            tr.current = tr.new_subtask(name)
            tr.stage_has_threads = True
            try:
                self.target(*self.args, **self.kwargs)
            finally:
                tr.current = prev

        def join(self, *a, **k):
            if tr.stage_has_threads:
                tr.stage += 1
                tr.stage_has_threads = False

        def is_alive(self):
            return False

    fake_threading = types.SimpleNamespace(Thread=FakeThread)
    fake_time = types.SimpleNamespace(sleep=lambda *a, **k: None, time=lambda: 0.0)
    ns = {s: make_skill(s) for s in SKILLS}
    ns.update(threading=fake_threading, time=fake_time, robots=robots or [], print=lambda *a, **k: None)
    code = _strip_code(code_text)
    err = None
    # lenient parsing: comment out lines that are not Python (LLM prose), as a reader would skip them
    lines = code.splitlines()
    compiled = None
    for _ in range(80):
        try:
            compiled = compile("\n".join(lines), "<plan>", "exec")
            break
        except (SyntaxError, IndentationError) as e:
            k = (e.lineno or 1) - 1
            if k >= len(lines):
                lines = lines[:-1]
            else:
                lines[k] = "# " + lines[k]
    if compiled is None:
        return TaskGraph([]), "SyntaxError: could not parse plan"
    # top-level calls of plan functions become their own sequential subtask
    tree = ast.parse("\n".join(lines))
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for k, node in enumerate(tree.body):
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                and node.value.func.id in defined):
            call = node.value
            call.args = [ast.Name(id=call.func.id, ctx=ast.Load())] + call.args
            call.func = ast.Name(id="__seq__", ctx=ast.Load())
    ast.fix_missing_locations(tree)
    compiled = compile(tree, "<plan>", "exec")

    def seq(fn, *args, **kwargs):
        if tr.stage_has_threads or tr.implicit is not None or tr.subtasks:
            tr.stage += 1
        tr.implicit = None
        tr.stage_has_threads = False
        prev = tr.current
        tr.current = tr.new_subtask(getattr(fn, "__name__", "call"))
        try:
            fn(*args, **kwargs)
        finally:
            tr.current = prev
            tr.stage += 1
    ns["__seq__"] = seq
    try:
        exec(compiled, ns)
    except Exception as e:   # partial traces are kept: SMART-LLM would also run up to the error
        err = f"{type(e).__name__}: {e}"
    # Convert to graph with barrier precedence
    subs = [s for s in tr.subtasks if s["actions"]]
    stages = sorted({s["stage"] for s in subs})
    remap = {st: i for i, st in enumerate(stages)}
    out = []
    for i, s in enumerate(subs):
        s["id"] = f"s{i+1}"
        s["stage"] = remap[s["stage"]]
    for s in subs:
        prev = [p["id"] for p in subs if p["stage"] == s["stage"] - 1]
        out.append(Subtask(id=s["id"], description=s["name"], actions=s["actions"], after=prev,
                           effects=derived_effects(s["actions"]), fixed_team=s["team"] or None,
                           performers=s["performers"]))
    return TaskGraph(out), err


def derived_effects(actions):
    """Effects implied by an action sequence (final state within the subtask)."""
    eff = {}
    for a in actions:
        o = a.obj
        if a.skill == "PutObject" and a.target:
            eff[("loc", o)] = Effect("inside", o, a.target)
        elif a.skill == "PickupObject":
            eff[("loc", o)] = Effect("isHeld", o)
        elif a.skill == "OpenObject":
            eff[("open", o)] = Effect("isOpen", o)
        elif a.skill == "CloseObject":
            eff[("open", o)] = Effect("isClosed", o)
        elif a.skill == "SwitchOn":
            eff[("tog", o)] = Effect("isOn", o)
        elif a.skill == "SwitchOff":
            eff[("tog", o)] = Effect("isOff", o)
        elif a.skill == "SliceObject":
            eff[("slice", o)] = Effect("isSliced", o)
        elif a.skill == "BreakObject":
            eff[("break", o)] = Effect("isBroken", o)
    return list(eff.values())
