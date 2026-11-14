from farllm.benchmark import load_tasks
from farllm.env.thor_env import ThorEnv
from farllm.exec.perturb import Perturbation
env = ThorEnv()
for t in load_tasks():
    if t.n_robots < 2:
        continue
    env.reset(t.floor_plan, t.n_robots, seed=0)
    p = Perturbation("p3", t, 0)
    info = p.apply_relocation(env)
    print(t.tid, t.instruction[:40], "->", info and (info["object"], info["receptacle"], info["from"]))
env.stop()
