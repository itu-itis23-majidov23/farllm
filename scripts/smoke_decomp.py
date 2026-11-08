import sys, time
from farllm.benchmark import load_tasks
from farllm.env.thor_env import ThorEnv
from farllm.llm.client import LLM
from farllm.llm.decompose import decompose
tids = sys.argv[1].split(",")
constrained = (sys.argv[2] if len(sys.argv) > 2 else "1") == "1"
env = ThorEnv()
for t in [t for t in load_tasks() if t.tid in tids]:
    env.reset(t.floor_plan, t.n_robots, seed=0)
    llm = LLM(seed=0)
    t0 = time.time()
    g, info = decompose(llm, t.instruction, env, t.robots, constrained=constrained)
    print(f"== {t.tid} {t.instruction} | valid={info['valid']} rounds={info['rounds']} {llm.cost.as_dict()} {time.time()-t0:.0f}s")
    print(g.pretty())
    for e in info["errors"]:
        print("   errs:", e)
env.stop()
