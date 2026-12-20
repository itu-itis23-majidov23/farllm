"""Thermal guard: pause the experiment (SIGSTOP) when the CPU package gets too hot, resume (SIGCONT)
when it has cooled down. Protects a laptop with a failing fan from thermal shutdowns.

python scripts/thermal_guard.py [--high 93] [--low 86] [--gpu-high 80] [--interval 2]
"""
import argparse
import glob
import os
import signal
import subprocess
import time

# The LLM server is NOT paused: a server frozen mid-request keeps the GPU in P0 (~14 W, full memory clock)
# with 0% use. With only its client paused it finishes the current request and drops to idle power.
# Only the experiment runner is paused. The simulator then idles waiting for its next command; pausing it
# mid-action instead makes the runner's 45 s server timeout fire after a long pause.
PATTERNS = ["farllm.eval.run"]


def cpu_temp():
    best = 0
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            typ = open(f"{z}/type").read().strip()
            if typ in ("x86_pkg_temp", "TCPU", "TCPU_PCI"):
                best = max(best, int(open(f"{z}/temp").read()) // 1000)
        except Exception:
            pass
    return best


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def pids():
    out = []
    for pat in PATTERNS:
        r = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
        out += [int(x) for x in r.stdout.split() if int(x) != os.getpid()]
    return sorted(set(out))


def any_stopped():
    for p in pids():
        try:
            if open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[0] == "T":
                return True
        except Exception:
            pass
    return False


def send(sig):
    for p in pids():
        try:
            os.kill(p, sig)
        except ProcessLookupError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--high", type=int, default=98)
    ap.add_argument("--low", type=int, default=90)
    ap.add_argument("--gpu-high", type=int, default=85)
    ap.add_argument("--interval", type=float, default=3)
    a = ap.parse_args()
    paused, paused_total, t_pause = any_stopped(), 0.0, time.time()   # resume work a previous guard paused
    last_log = 0
    while True:
        c, g = cpu_temp(), gpu_temp()
        now = time.time()
        if not paused and (c >= a.high or g >= a.gpu_high):
            send(signal.SIGSTOP)
            paused, t_pause = True, now
            print(time.strftime("%H:%M:%S"), f"PAUSE cpu={c}C gpu={g}C", flush=True)
        elif paused and c <= a.low and g <= a.gpu_high - 8:
            send(signal.SIGCONT)
            paused = False
            paused_total += now - t_pause
            print(time.strftime("%H:%M:%S"), f"RESUME cpu={c}C gpu={g}C (paused {now - t_pause:.0f}s, total {paused_total/60:.1f} min)", flush=True)
        if now - last_log > 300:
            print(time.strftime("%H:%M:%S"), f"status cpu={c}C gpu={g}C paused={paused}", flush=True)
            last_log = now
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
