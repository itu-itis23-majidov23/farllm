"""Experiment runner.

python -m farllm.eval.run --exp main --methods smartllm,b1,a1,a2,far --configs nominal,p1_0.1,p2,p3,comb \
    --seeds 0 1 2 [--floorplans 6 15] [--tasks FP15_1,...]
Plans are cached per (model, family, task, seed) under results/plans/, so every execution config
re-uses the same LLM plan. Results are appended as JSON lines to results/<exp>[_tag].jsonl.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
import traceback
from pathlib import Path

from ..alloc.build import build_instance
from ..alloc.cpsat import solve_cpsat
from ..alloc.greedy import solve_greedy
from ..baselines.smartllm import plan_to_graph, smartllm_plan, traced_schedule
from ..benchmark import ROOT, load_tasks
from ..env.thor_env import ThorEnv
from ..exec.executor import Executor
from ..exec.monitor import FarMonitor, ReplanMonitor
from ..exec.perturb import CONFIGS, Perturbation
from ..graph import TaskGraph
from ..llm.client import LLM, Cost
from ..llm.decompose import decompose
from .metrics import smart_metrics

METHODS = {
    "smartllm": dict(family="smartllm", alloc="llm", monitor=None),
    "smartllm_l": dict(family="smartllm", alloc="llm", monitor=None, lenient=True),
    "b1": dict(family="smartllm", alloc="llm", monitor="replan"),
    "a1": dict(family="graph", alloc="cpsat", monitor=None),
    "a2": dict(family="graph", alloc="greedy", monitor="far"),
    "far": dict(family="graph", alloc="cpsat", monitor="far"),
    "a1_free": dict(family="graph_free", alloc="cpsat", monitor=None),
    "a1_norepair": dict(family="graph_norepair", alloc="cpsat", monitor=None),
    "a1_greedy": dict(family="graph", alloc="greedy", monitor=None),
}
SOLVERS = {"cpsat": solve_cpsat, "greedy": solve_greedy}
RESULTS = ROOT / "results"


def model_tag(model):
    return model.replace(":", "_").replace("/", "_")


class Runner:
    def __init__(self, exp, model, out_tag="", verbose=False):
        self.exp, self.model, self.verbose = exp, model, verbose
        self.out = RESULTS / f"{exp}{('_' + out_tag) if out_tag else ''}.jsonl"
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.done = {}
        for f in RESULTS.glob(f"{exp}*.jsonl"):
            for line in f.read_text().splitlines():
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if "error" in d:
                    continue
                self.done[(d["method"], d["config"], d["task"], d["seed"])] = d
        self.env = ThorEnv()

    # ------------------------------------------------------------------ plans
    def plan_path(self, family, task, seed):
        return RESULTS / "plans" / model_tag(self.model) / family / f"{task.tid}_s{seed}.json"

    def get_plan(self, family, task, seed):
        p = self.plan_path(family, task, seed)
        if p.exists():
            return json.loads(p.read_text())
        self.env.reset(task.floor_plan, task.n_robots, seed)
        llm = LLM(self.model, seed=seed)
        t0 = time.time()
        if family == "smartllm":
            texts = smartllm_plan(llm, task.instruction, self.env, task.robots)
            plan = {"texts": texts}
        else:
            constrained = family != "graph_free"
            rounds = 0 if family in ("graph_free", "graph_norepair") else 3
            g, info = decompose(llm, task.instruction, self.env, task.robots, constrained=constrained,
                                repair_rounds=rounds)
            plan = {"graph": g.to_json(), "valid": info["valid"], "rounds": info["rounds"],
                    "errors": info["errors"], "parse_failures": info["parse_failures"], "raw": info["raw"]}
        plan["cost"] = llm.cost.as_dict()
        plan["cost_log"] = llm.cost.log
        plan["wall"] = time.time() - t0
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(plan, indent=1))
        return plan

    # ------------------------------------------------------------------ episode
    def episode(self, method, config, task, seed):
        spec = METHODS[method]
        plan = self.get_plan(spec["family"], task, seed)
        env = self.env
        env.reset(task.floor_plan, task.n_robots, seed)
        snapshot = env.snapshot()
        pert = Perturbation(config, task, seed)
        reloc = pert.apply_relocation(env) if CONFIGS[config].get("relocate") else None
        if CONFIGS[config].get("relocate") and reloc is None:
            return {"skipped": "no relocation possible"}
        t0 = time.time()
        llm = LLM(self.model, seed=1000 + seed)
        trace_err = None
        if spec["family"] == "smartllm":
            graph, trace_err = plan_to_graph(plan["texts"], task.robots)
            sched = traced_schedule(graph, task.robots, lenient=spec.get("lenient", False))
        else:
            graph = TaskGraph.from_json(copy.deepcopy(plan["graph"]))
            if spec["family"] != "graph":
                from ..llm.validate import validate
                validate(graph, env, task.robots)          # normalise effects only
            inst = build_instance(env, graph, task.robots)
            sched = SOLVERS[spec["alloc"]](inst)
        solve_time = sched.solve_time
        if CONFIGS[config].get("dropout"):
            nom = self.done.get((method, "nominal", task.tid, seed))
            if nom is None:
                nom = self.run_one(method, "nominal", task, seed)
                env.reset(task.floor_plan, task.n_robots, seed)
                snapshot = env.snapshot()
                if reloc is not None:
                    pert = Perturbation(config, task, seed)
                    reloc = pert.apply_relocation(env)
            workers = sorted({r for t in sched.team.values() for r in t})
            pert.set_dropout(nom.get("makespan", 0) or 1, workers)
        monitor = None
        if spec["monitor"] == "far":
            monitor = FarMonitor(SOLVERS[spec["alloc"]], llm, task.instruction, task.robots, env, snapshot)
        elif spec["monitor"] == "replan":
            def replan_fn(alive, reason, diff, tag=""):
                note = f"{task.instruction}. Note: {reason}." + (f" Observed: {diff}." if diff else "")
                texts = smartllm_plan(llm, note, env, alive)
                g, _ = plan_to_graph(texts, alive)
                prefix = tag + "_"
                for s in g.subtasks:
                    s.id = prefix + s.id
                    s.after = [prefix + u for u in s.after]
                return g, traced_schedule(g, alive)
            monitor = ReplanMonitor(replan_fn, task.robots, env, snapshot)
        ex = Executor(env, task.robots, graph, sched, perturb=pert, monitor=monitor).run()
        m = smart_metrics(task.gt, env.objects(), ex.success_exec, ex.total_exec, ex.transitions(),
                          task.trans, task.max_trans)
        plan_cost = plan["cost"]
        online = llm.cost.as_dict()
        rec = {
            "exp": self.exp, "method": method, "config": config, "task": task.tid, "seed": seed,
            "model": self.model, "n_robots": task.n_robots, "instruction": task.instruction,
            **{k: m[k] for k in ("SR", "TCR", "GCR", "RU", "Exe", "RU_orig", "SR_orig")}, "conditions": m["conditions"],
            "makespan": ex.makespan, "transitions": ex.transitions(), "planned_makespan": sched.makespan,
            "n_subtasks": len(graph.subtasks), "solve_time": round(solve_time, 3),
            "plan_valid": plan.get("valid"), "plan_rounds": plan.get("rounds"), "trace_error": trace_err,
            "llm_calls": plan_cost["calls"] + online["calls"], "llm_calls_online": online["calls"],
            "prompt_tokens": plan_cost["prompt_tokens"] + online["prompt_tokens"],
            "completion_tokens": plan_cost["completion_tokens"] + online["completion_tokens"],
            "llm_seconds": round(plan_cost["seconds"] + online["seconds"], 2), "llm_seconds_online": online["seconds"],
            "monitor_events": getattr(monitor, "events", None), "relocation": reloc,
            "dropout": {"robot": pert.dropout_robot, "time": pert.dropout_time} if pert.dropout_time else None,
            "exec_wall": round(time.time() - t0, 2), "log": ex.log.events[-60:],
        }
        return rec

    def run_one(self, method, config, task, seed):
        key = (method, config, task.tid, seed)
        if key in self.done:
            return self.done[key]
        try:
            rec = self.episode(method, config, task, seed)
        except Exception as e:
            rec = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}
            if self.verbose:
                print(rec["traceback"])
            self.env.kill()     # the simulator may be hung or its pipe closed: restart it for the next episode
        rec.update({"exp": self.exp, "method": method, "config": config, "task": task.tid, "seed": seed,
                    "model": self.model})
        self.done[key] = rec
        with open(self.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.verbose or "error" in rec:
            short = {k: rec.get(k) for k in ("SR", "TCR", "GCR", "Exe", "makespan", "llm_calls", "error", "skipped")}
            print(f"[{method:9s} {config:8s} {task.tid:8s} s{seed}] {short}", flush=True)
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="main")
    ap.add_argument("--methods", default="smartllm,a1,far")
    ap.add_argument("--configs", default="nominal")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--floorplans", type=int, nargs="*")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--tag", default="")
    ap.add_argument("--min-robots", type=int, default=1)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    tasks = load_tasks()
    if a.floorplans:
        tasks = [t for t in tasks if t.floor_plan in a.floorplans]
    if a.tasks:
        tasks = [t for t in tasks if t.tid in a.tasks.split(",")]
    methods = a.methods.split(",")
    configs = a.configs.split(",")
    r = Runner(a.exp, a.model, a.tag, a.verbose)
    t0 = time.time()
    for task in tasks:
        for seed in a.seeds:
            if a.plan_only:
                for fam in sorted({METHODS[m]["family"] for m in methods}):
                    r.get_plan(fam, task, seed)
                print(f"planned {task.tid} s{seed} {time.time()-t0:.0f}s", flush=True)
                continue
            for config in configs:
                if config != "nominal" and task.n_robots < max(2, a.min_robots):
                    continue
                for method in methods:
                    if task.n_robots < a.min_robots:
                        continue
                    r.run_one(method, config, task, seed)
        print(f"done {task.tid} {time.time()-t0:.0f}s", flush=True)
    r.env.stop()


if __name__ == "__main__":
    main()
