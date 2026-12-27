# FAR-LLM: Solver-Backed, Failure-Aware Re-Allocation for LLM-Based Multi-Robot Task Planning

YZV406E Robotics (ITU, Fall 2026) term project.

![FAR-LLM recovering from a hidden object in AI2-THOR](docs/demo.gif)

*A recorded run in AI2-THOR. Three robots get "Put apple in fridge and switch off the light", and after planning the apple is hidden in a closed cabinet. robot1 fails to pick it up, and the monitor asks the LLM to rewrite only that subtask (one call). CP-SAT re-assigns the new subtask to robot3, while robot2 switches off the light undisturbed. The task completes at step 34. Full-resolution video: [`docs/demo.mp4`](docs/demo.mp4).*

LLM-based multi-robot planners such as [SMART-LLM](https://github.com/SMARTlab-IU/SMART-LLM) (IROS 2024) let the LLM decompose the instruction, allocate robots and write the plan. The plan then runs open loop, so a single failed action, a robot that drops out or a moved object makes the task fail. FAR-LLM changes three things:

1. **Decomposition only.** The LLM outputs a typed JSON task graph, decoded under a per-scene JSON schema, so every skill and object it names exists. A symbolic validator checks the graph and returns its errors to the LLM for up to three repair rounds.
2. **Solver-based allocation.** A CP-SAT model (OR-Tools) assigns robots and coalitions to subtasks and minimises makespan. It respects robot skills, mass capacities, precedence and travel times.
3. **Closed-loop monitoring.** Failed actions and robot dropouts are handled by re-solving the allocation, with no LLM call. The LLM is asked to rewrite a single subtask only when the world no longer matches the plan (e.g. an object was moved into a closed cabinet).

We evaluate on SMART-LLM's 36-task AI2-THOR benchmark with Llama-3.1-8B-Instruct, plus a seeded failure-injection protocol: action failures (P1), robot dropout (P2), object relocation (P3) and all three combined. The full write-up is in [`report/report.pdf`](report/report.pdf) and the presentation is in [`slides/slides.pdf`](slides/slides.pdf).

## Team

| Member | Responsibilities |
|---|---|
| Azizagha Majidov | AI2-THOR environment, shared executor, execution monitor, failure-injection protocol; LLM serving, task-graph schema and constrained decoding; robustness experiments (E2); report |
| Gaffar Dulkadir | CP-SAT formulation, travel times and re-allocation; validator, repair loop and revision prompts; SMART-LLM port, tracer, baselines B1/A2; metrics, analysis and statistics; nominal experiments (E1); presentation |

The decoding experiments (E3) were shared. Azra Demir, listed on the proposal, left the project before implementation; her planned work was split between the two remaining members.

## Main results

Task completion rate (TCR), Llama-3.1-8B, 36 tasks × 3 seeds. Perturbation results cover the tasks with at least two robots.

| Condition | SMART-LLM-L | B1 (full re-plan) | A1 (open loop) | FAR-LLM |
|---|---|---|---|---|
| Nominal | 0.26 | 0.19 | 0.74 | 0.72 |
| P1: action failures, p = 0.1 | 0.17 | – | 0.56 | 0.70 |
| P2: robot dropout | 0.05 | 0.05 | 0.12 | 0.39 |
| P3: object relocation | 0.00 | 0.00 | 0.04 | 0.47 |

FAR-LLM keeps its nominal TCR up to an action-failure probability of 0.2 and handles dropouts with 0.4 LLM calls per episode. The greedy-allocation variant (A2) is as robust, so the robustness comes from the monitor; CP-SAT shortens the planned makespan by about 5%. See the report for all metrics (SR, GCR, RU, Exe, makespan, LLM cost) and the significance tests.

## Repository layout

```
farllm/
  benchmark.py        SMART-LLM benchmark loader (36 tasks) with documented ground-truth fixes
  graph.py            typed task graph: subtasks, actions, effects, schedule
  env/thor_env.py     multi-agent AI2-THOR wrapper: snapshots, reachable grid, BFS travel times
  llm/                LLM client, per-scene JSON schema, decomposer, validator, subtask revision
  alloc/              CP-SAT and greedy allocators
  exec/               discrete-event executor, FAR-LLM and B1 monitors, failure injection
  baselines/          SMART-LLM prompt port and code tracer
  eval/               experiment runner, metrics, analysis (tables, figure, statistics)
scripts/              background launcher, thermal guard, smoke tests, demo-video recording
docs/                 demo video (GIF for this page, MP4 for slides)
tests/                allocator tests (CP-SAT vs. brute force)
report/               IEEE report (LaTeX), generated tables, figure and statistics
slides/               Beamer presentation
proposal/             accepted project proposal
```

## Setup

Requires Python 3.10 and a GPU-capable Linux machine for AI2-THOR's headless CloudRendering.

```bash
python3.10 -m venv .venv
.venv/bin/pip install ai2thor==5.0.0 ortools==9.15.6755 numpy scipy requests matplotlib pytest

# SMART-LLM benchmark data, prompts and robot library (read-only)
git clone https://github.com/SMARTlab-IU/SMART-LLM third_party/SMART-LLM
git -C third_party/SMART-LLM checkout be42930
```

The LLM is called through an OpenAI-compatible API (OpenRouter by default). Put the key in `~/.config/farllm/api_key` or set `FARLLM_API_KEY`; `FARLLM_API_BASE` changes the endpoint. Model names without a `/` are served by a local Ollama instance instead.

## Running

A single task, three methods, nominal and with object relocation, printing one result line per episode:

```bash
PYTHONPATH=. .venv/bin/python -m farllm.eval.run --exp demo \
  --model meta-llama/llama-3.1-8b-instruct \
  --methods smartllm_l,a1,far --configs nominal,p3 --tasks FP15_1 --seeds 0 -v
```

- **Methods:** `smartllm`, `smartllm_l`, `b1`, `a1`, `a1_greedy`, `a2`, `far`, `a1_free`, `a1_norepair`.
- **Perturbation configs:** `nominal`, `p1_0.05`, `p1_0.1`, `p1_0.2`, `p2`, `p3`, `comb`.
- **Output:** results are appended to `results/<exp>.jsonl`, and each record holds a step-by-step execution log. LLM plans are cached in `results/plans/` per (model, plan family, task, seed), so methods that share a plan family reuse it. A re-run skips finished episodes.

The full experiment set runs in priority order:

```bash
FARLLM_MODEL=meta-llama/llama-3.1-8b-instruct scripts/run_bg.sh   # progress: results/progress.log
```

Regenerate the report tables, the figure and the statistics from `results/`, then build the documents:

```bash
PYTHONPATH=. .venv/bin/python -m farllm.eval.analyze
(cd report && pdflatex report.tex && pdflatex report.tex)
(cd slides && pdflatex slides.tex && pdflatex slides.tex)
```

Tests:

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests
```
