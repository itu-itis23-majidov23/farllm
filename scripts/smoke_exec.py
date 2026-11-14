import json, sys, time
from farllm.benchmark import load_tasks
from farllm.env.thor_env import ThorEnv
from farllm.graph import TaskGraph
from farllm.alloc.build import build_instance
from farllm.alloc.cpsat import solve_cpsat
from farllm.alloc.greedy import solve_greedy
from farllm.exec.executor import Executor
from farllm.eval.metrics import smart_metrics

G = {"subtasks": [
    {"id": "s1", "description": "open fridge", "actions": [{"skill": "GoToObject", "object": "Fridge"}, {"skill": "OpenObject", "object": "Fridge"}], "after": []},
    {"id": "s2", "description": "apple in fridge", "actions": [{"skill": "GoToObject", "object": "Apple"}, {"skill": "PickupObject", "object": "Apple"},
     {"skill": "GoToObject", "object": "Fridge"}, {"skill": "PutObject", "object": "Apple", "target": "Fridge"}, {"skill": "CloseObject", "object": "Fridge"}], "after": ["s1"],
     "effects": [{"predicate": "inside", "object": "Apple", "target": "Fridge"}]},
    {"id": "s3", "description": "light off", "actions": [{"skill": "GoToObject", "object": "LightSwitch"}, {"skill": "SwitchOff", "object": "LightSwitch"}], "after": []},
]}
task = [t for t in load_tasks() if t.tid == "FP15_1"][0]
env = ThorEnv()
t0 = time.time()
env.reset(task.floor_plan, task.n_robots, seed=0)
print("reset", round(time.time() - t0, 1))
g = TaskGraph.from_json(G)
inst = build_instance(env, g, task.robots)
print("dur", inst.dur, "mass", inst.mass)
for solver in (solve_cpsat, solve_greedy):
    env.reset(task.floor_plan, task.n_robots, seed=0)
    sch = solver(inst)
    print(solver.__name__, sch.status, sch.makespan, sch.team, sch.order)
    t0 = time.time()
    ex = Executor(env, task.robots, g, sch).run()
    m = smart_metrics(task.gt, env.objects(), ex.success_exec, ex.total_exec, ex.transitions(), task.trans, task.max_trans)
    print("exec", round(time.time() - t0, 2), "s makespan", ex.makespan, "trans", ex.transitions(), m)
    for e in ex.log.events:
        print("   ", e)
env.stop()
