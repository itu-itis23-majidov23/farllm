#!/bin/bash
# Thermally safe, resumable experiment launcher (sequential, pinned to E-cores, low priority).
# Usage: scripts/run_bg.sh [phase...]   phases: core ext b1 e3 sweep   (default: all, in priority order)
# Progress: tail -f results/progress.log      Thermal events: tail -f results/thermal.log
# Re-running after a crash/shutdown resumes where it stopped (finished episodes are skipped).
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=.
PY=.venv/bin/python
E_CORES=16-23
LLM_CORES=24-27
mkdir -p results
MODEL=${FARLLM_MODEL:-qwen2.5:7b-instruct}   # e.g. FARLLM_MODEL=meta-llama/llama-3.1-8b-instruct for the hosted API

if [[ "$MODEL" != */* ]] && ! curl -s -m 3 localhost:11434/api/tags >/dev/null; then
  OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=24h OLLAMA_LOAD_TIMEOUT=15m \
    setsid nohup taskset -c $LLM_CORES nice -n 10 ~/.local/ollama/bin/ollama serve >> results/ollama.log 2>&1 < /dev/null &
  sleep 6
fi
if ! pgrep -f thermal_guard.py >/dev/null; then
  setsid nohup $PY scripts/thermal_guard.py --high 95 --low 90 --gpu-high 80 --interval 2 >> results/thermal.log 2>&1 < /dev/null &
fi

PHASES=${@:-core ext b1 e3 sweep}
run() { taskset -c $E_CORES nice -n 15 $PY -u -m farllm.eval.run --model "$MODEL" "$@" >> results/progress.log 2>&1; }

(
for ph in $PHASES; do
  echo "=== $(date '+%F %T') phase $ph" >> results/progress.log
  case $ph in
    core)    # minimum result set first: E1 + the two key perturbations
      run --exp main --methods smartllm,smartllm_l,a1,a1_greedy,far --configs nominal --seeds 0 1 2
      run --exp main --methods smartllm,smartllm_l,a1,far --configs p2,p3 --seeds 0 1 2 ;;
    ext)
      run --exp main --methods a2 --configs nominal,p2,p3 --seeds 0 1 2
      run --exp main --methods smartllm,smartllm_l,a1,a2,far --configs p1_0.1,comb --seeds 0 1 2 ;;
    b1)
      run --exp main --methods b1 --configs nominal,p2,p3 --seeds 0 1 2 ;;
    e3)
      run --exp e3 --methods a1_free,a1_norepair --configs nominal --seeds 0 1 2 ;;
    sweep)
      run --exp main --methods smartllm_l,a1,far --configs p1_0.05,p1_0.2 --seeds 0 1 2 ;;
  esac
done
echo "=== $(date '+%F %T') ALL DONE" >> results/progress.log
) &
disown
echo "started; follow with: tail -f results/progress.log"
