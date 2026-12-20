"""Aggregate results/*.jsonl into the report's LaTeX tables, figures and statistics.

python -m farllm.eval.analyze      -> report/tables/{e1,e2,e3}{,_tab}.tex, report/figs/*.pdf, results/stats.txt
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..benchmark import ROOT

RES = ROOT / "results"
TAB = ROOT / "report" / "tables"
FIG = ROOT / "report" / "figs"
# Plan cache of the reported backbone only (an early local-Qwen attempt left plans under another tag).
PLAN_DIR = RES / "plans" / os.environ.get("FARLLM_MODEL", "meta-llama/llama-3.1-8b-instruct").replace("/", "_").replace(":", "_")
NAMES = {"smartllm": "SMART-LLM", "smartllm_l": "SMART-LLM-L", "b1": "B1 (full re-plan)", "a1": "A1 (open loop)",
         "a1_greedy": "A1-greedy", "a2": "A2 (greedy)", "far": r"\ours{}"}
E3_NAMES = {"a1_free": "free", "a1_norepair": "schema", "a1": "schema + repair"}
ORDER = ["smartllm", "smartllm_l", "b1", "a1", "a1_greedy", "a2", "far"]
CONFIGS = ["p1_0.1", "p2", "p3", "comb"]
CFG_NAME = {"nominal": "Nominal", "p1_0.05": "P1 0.05", "p1_0.1": "P1 0.1", "p1_0.2": "P1 0.2", "p2": "P2",
            "p3": "P3", "comb": "Comb"}


def load(prefixes=("main", "e3")):
    recs = {}
    for pre in prefixes:
        for f in sorted(RES.glob(f"{pre}*.jsonl")):
            for line in f.read_text().splitlines():
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if "error" in d or "skipped" in d or d.get("SR") is None:
                    continue
                recs[(d["method"], d["config"], d["task"], d["seed"])] = d   # last write wins
    return list(recs.values())


def per_task(recs, method, config, key):
    """Mean of key over seeds, per task: {task: value}."""
    acc = defaultdict(list)
    for d in recs:
        if d["method"] == method and d["config"] == config and d.get(key) is not None:
            acc[d["task"]].append(float(d[key]))
    return {t: float(np.mean(v)) for t, v in acc.items()}


def mean(recs, method, config, key, filt=None):
    v = [float(d[key]) for d in recs if d["method"] == method and d["config"] == config and d.get(key) is not None
         and (filt is None or filt(d))]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def fmt(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


def tabular(cols, header, rows):
    """Bare tabular (shared by the report float and the slides)."""
    return ("\\begin{tabular}{@{}" + cols + "@{}}\n\\toprule\n" + header + "\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def wrap(env, name, caption, extra=""):
    """IEEE float around tables/{name}_tab.tex (paths are relative to report/)."""
    return (f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{tab:{name}}}\n"
            f"\\footnotesize\n{extra}\n\\input{{tables/{name}_tab.tex}}\n\\end{{{env}}}\n")


def table_e1(recs):
    rows = []
    for m in ORDER:
        n = mean(recs, m, "nominal", "SR")[1]
        if not n:
            continue
        cells = [fmt(mean(recs, m, "nominal", k)[0]) for k in ("SR", "SR_orig", "TCR", "GCR", "RU", "Exe")]
        ms = mean(recs, m, "nominal", "makespan", filt=lambda d: d["TCR"] == 1)[0]
        calls = mean(recs, m, "nominal", "llm_calls")[0]
        rows.append(f"{NAMES[m]} & " + " & ".join(cells) + f" & {fmt(ms, 1)} & {fmt(calls, 1)} \\\\")
    tab = tabular("lcccccccc", r"Method & SR & SR$_o$ & TCR & GCR & RU & Exe & Mksp. & Calls\\", rows)
    return tab, wrap("table", "e1", "Nominal execution (E1), mean over tasks and seeds. SR$_o$ uses SMART-LLM's original RU rule, which "
                     "fails plans that are more parallel than the ground truth. Makespan (steps) is averaged over "
                     "completed episodes.", r"\setlength{\tabcolsep}{3pt}")


def table_e2(recs):
    rows = []
    for m in ORDER:
        if not any(d["method"] == m and d["config"] in CONFIGS for d in recs):
            continue
        cells = []
        for c in CONFIGS:
            tcr = mean(recs, m, c, "TCR")[0]
            sr = mean(recs, m, c, "SR")[0]
            cells.append(f"{fmt(tcr)} / {fmt(sr)}")
        calls = [mean(recs, m, c, "llm_calls_online")[0] for c in ("p2", "p3")]
        rows.append(f"{NAMES[m]} & " + " & ".join(cells) + f" & {fmt(calls[0], 1)} / {fmt(calls[1], 1)} \\\\")
    tab = tabular("lccccc", r"Method & P1 ($p$=0.1) & P2 (dropout) & P3 (relocation) & Comb & Online calls P2 / P3\\", rows)
    return tab, wrap("table*", "e2", r"Robustness (E2): TCR / SR under each perturbation on the 31 tasks with $\ge$2 robots "
                     r"(93 episodes; P3 and Comb only where a relocation is possible, 49 episodes), and online LLM calls per "
                     r"episode under P2 and P3. B1 was run only under P2 and P3.")


def table_e3(recs):
    rows = []
    for m, fam in (("a1_free", "graph_free"), ("a1_norepair", "graph_norepair"), ("a1", "graph")):
        valid = [json.loads(p.read_text()) for p in (PLAN_DIR / fam).glob("*.json")]
        if not valid:
            continue
        pf = np.mean([1.0 if v.get("parse_failures") else 0.0 for v in valid])
        vr = np.mean([1.0 if v.get("valid") else 0.0 for v in valid])
        rounds = np.mean([v.get("rounds", 0) for v in valid])
        calls = np.mean([v["cost"]["calls"] for v in valid])
        tok = np.mean([v["cost"]["prompt_tokens"] + v["cost"]["completion_tokens"] for v in valid]) / 1000
        cells = [fmt(pf), fmt(vr), fmt(rounds), fmt(calls, 1), fmt(tok, 1)] + \
            [fmt(mean(recs, m, "nominal", k)[0]) for k in ("Exe", "TCR", "SR")]
        rows.append(f"{E3_NAMES[m]} & " + " & ".join(cells) + r" \\")
    tab = tabular("lcccccccc", r"Decoding & Unparsed & Valid & Rounds & Calls & kTok & Exe & TCR & SR\\", rows)
    return tab, wrap("table", "e3", "Constrained decoding and repair (E3): 108 plans per variant, executed nominally with "
                     "CP-SAT and no monitor. Unparsed: output is not a task graph; Valid: passes the validator after repair; "
                     "kTok: prompt + completion tokens per plan (thousands).", r"\setlength{\tabcolsep}{2.5pt}")


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def stats(recs):
    from scipy.stats import wilcoxon
    lines, tests = [], []
    for c in ["nominal"] + CONFIGS:
        for base in ("smartllm_l", "a1", "a2", "b1"):
            a, b = per_task(recs, "far", c, "TCR"), per_task(recs, base, c, "TCR")
            common = sorted(set(a) & set(b))
            if len(common) < 5:
                continue
            x, y = np.array([a[t] for t in common]), np.array([b[t] for t in common])
            if np.allclose(x, y):
                p = 1.0
            else:
                p = float(wilcoxon(x, y, zero_method="zsplit").pvalue)
            tests.append((c, base, len(common), x.mean(), y.mean(), p))
    if tests:
        adj = holm(np.array([t[-1] for t in tests]))
        for t, pa in zip(tests, adj):
            lines.append(f"{t[0]:8s} FAR vs {t[1]:10s} n={t[2]:2d}  TCR {t[3]:.3f} vs {t[4]:.3f}  p={t[5]:.4f}  p_holm={pa:.4f}")
    return "\n".join(lines)


def figure_sweep(recs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps = [("nominal", 0.0), ("p1_0.05", 0.05), ("p1_0.1", 0.1), ("p1_0.2", 0.2)]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for m, style in (("smartllm_l", "o--"), ("a1", "s-."), ("far", "D-")):
        xs, ys = [], []
        for c, p in ps:
            v = mean(recs, m, c, "TCR", filt=lambda d: d["n_robots"] >= 2)[0]
            if v is not None:
                xs.append(p)
                ys.append(v)
        if xs:
            ax.plot(xs, ys, style, label=NAMES[m].replace(r"\ours{}", "FAR-LLM"), lw=1.5, ms=4)
    ax.set_xlabel("action failure probability $p$")
    ax.set_ylabel("TCR")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "p1_sweep.pdf")
    plt.close(fig)


def main():
    recs = load()
    TAB.mkdir(parents=True, exist_ok=True)
    for name, fn in (("e1", table_e1), ("e2", table_e2), ("e3", table_e3)):
        tab, flt = fn(recs)
        (TAB / f"{name}_tab.tex").write_text(tab)
        (TAB / f"{name}.tex").write_text(flt)
    figure_sweep(recs)
    s = stats(recs)
    (RES / "stats.txt").write_text(s + "\n")
    n = defaultdict(int)
    for d in recs:
        n[(d["method"], d["config"])] += 1
    print(f"{len(recs)} episodes")
    for k in sorted(n):
        print(f"  {k[0]:12s} {k[1]:8s} {n[k]}")
    print(s)


if __name__ == "__main__":
    main()
