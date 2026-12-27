"""Charts for the slides (slides/figs/*.pdf), computed from results/ with the same helpers as the report tables.

    .venv/bin/python slides/make_figs.py

Colours: one fixed colour per method in every chart (FAR-LLM blue, A1 orange, B1 aqua, SMART-LLM-L yellow,
SMART-LLM grey); the E3 decoding variants use one blue ramp, light -> dark, from free to schema + repair.
sim_kitchen.png / demo_poster.png are frames of the demo video (scripts/compose_demo.py).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from farllm.eval.analyze import PLAN_DIR, load, mean  # noqa: E402

OUT = ROOT / "slides" / "figs"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COL = {"far": "#257de0", "a1": "#f47230", "b1": "#00b894", "smartllm_l": "#f2a600", "smartllm": "#9a9a9a"}
LBL = {"far": "FAR-LLM", "a1": "A1 (open loop)", "b1": "B1 (full re-plan)", "smartllm_l": "SMART-LLM-L",
       "smartllm": "SMART-LLM"}
CRIT = "#dc3c3d"

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 9,
                     "legend.frameon": False, "pdf.fonttype": 42})


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def e1(recs):
    ms = ["smartllm", "smartllm_l", "a1", "far"]
    v = [mean(recs, m, "nominal", "TCR")[0] for m in ms]
    fig, ax = plt.subplots(figsize=(3.6, 2.0))
    y = range(len(ms))[::-1]
    ax.barh(list(y), v, color=[COL[m] for m in ms], height=0.62, edgecolor="white", lw=1)
    for yi, val in zip(y, v):
        ax.text(val + 0.015, yi, f"{val:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y), [LBL[m] for m in ms])
    ax.set_xlim(0, 1)
    ax.set_xlabel("task completion rate (TCR), nominal")
    style(ax, "x")
    save(fig, "e1_tcr.pdf")


def e2(recs):
    cfgs = [("p1_0.1", "P1\nact. failures"), ("p2", "P2\ndropout"), ("p3", "P3\nhidden object"),
            ("comb", "Comb\nall three")]
    ms = ["smartllm_l", "b1", "a1", "far"]
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    w = 0.2
    for i, m in enumerate(ms):
        ax.bar(0, 0, 0, color=COL[m], label=LBL[m])     # legend entry even where the method was not run
        for j, (c, _) in enumerate(cfgs):
            val = mean(recs, m, c, "TCR")[0]
            x = j + (i - 1.5) * w
            if val is None:
                ax.text(x, 0.01, "n/a", ha="center", va="bottom", fontsize=6, color=INK2, rotation=90)
                continue
            ax.bar(x, max(val, 0.006), w, color=COL[m], edgecolor="white", lw=1)
            if m == "far":
                ax.text(x, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(cfgs)), [n for _, n in cfgs])
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("TCR (tasks with $\\geq$2 robots)")
    ax.legend(ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1, columnspacing=0.8)
    style(ax)
    save(fig, "e2_tcr.pdf")


def sweep(recs):
    ps = [("nominal", 0.0), ("p1_0.05", 0.05), ("p1_0.1", 0.1), ("p1_0.2", 0.2)]
    fig, ax = plt.subplots(figsize=(2.9, 2.5))
    for m, mk in (("smartllm_l", "o"), ("a1", "s"), ("far", "D")):
        xs, ys = [], []
        for c, p in ps:
            val = mean(recs, m, c, "TCR", filt=lambda d: d["n_robots"] >= 2)[0]
            if val is not None:
                xs.append(p)
                ys.append(val)
        ax.plot(xs, ys, marker=mk, color=COL[m], lw=2, ms=5, markeredgecolor="white", markeredgewidth=0.8)
        ax.text(xs[-1] + 0.008, ys[-1], LBL[m].replace(" (open loop)", ""), va="center", fontsize=8, color=INK)
    ax.set_xlim(-0.01, 0.27)
    ax.set_xticks([0, 0.05, 0.1, 0.2])
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("failure probability $p$ per action")
    ax.set_ylabel("TCR")
    style(ax)
    save(fig, "p1_sweep_slides.pdf")


def e3(recs):
    fams = [("a1_free", "graph_free", "free text", "#84b9f3"), ("a1_norepair", "graph_norepair", "JSON schema", "#338ced"),
            ("a1", "graph", "schema + repair", "#1757ac")]
    rows = []
    for m, fam, name, col in fams:
        plans = [json.loads(p.read_text()) for p in (PLAN_DIR / fam).glob("*.json")]
        parse = 1 - sum(1 for p in plans if p.get("parse_failures")) / len(plans)
        valid = sum(1 for p in plans if p.get("valid")) / len(plans)
        rows.append((name, col, [parse, valid, mean(recs, m, "nominal", "Exe")[0], mean(recs, m, "nominal", "TCR")[0]]))
    groups = ["parseable", "valid graph", "executable\n(Exe)", "TCR"]
    fig, ax = plt.subplots(figsize=(4.4, 2.3))
    w = 0.26
    for i, (name, col, vals) in enumerate(rows):
        for j, val in enumerate(vals):
            x = j + (i - 1) * w
            ax.bar(x, val, w, color=col, edgecolor="white", lw=1, label=name if j == 0 else None)
            if i == 2 or (i == 0 and j <= 1):
                ax.text(x, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.15), handlelength=1)
    style(ax)
    save(fig, "e3_bars.pdf")


def episode(recs, method, config, task, seed):
    for d in recs:
        if (d["method"], d["config"], d["task"], d["seed"]) == (method, config, task, seed):
            return d
    raise KeyError((method, config, task, seed))


SUB = {"s1": "s1: apple \u2192 fridge", "s2": "s2: light off", "s3": "s3: open cabinet, then fridge"}


def bars(log, end):
    """[(robot, sid, start, stop, failed)] from an episode log."""
    out, open_ = [], {}
    for e in log:
        if e["kind"] == "start":
            open_[e["sid"]] = (e["team"], e["t"], False)
        elif e["kind"] == "fail" and e["sid"] in open_:
            team, t0, _ = open_[e["sid"]]
            open_[e["sid"]] = (team, t0, e["t"])
        elif e["kind"] in ("finish", "abort") and e["sid"] in open_:
            team, t0, f = open_.pop(e["sid"])
            for r in team:
                out.append((r, e["sid"], t0, e["t"], f))
    return out


def gantt(ax, items, robots, end, title):
    yi = {r: i for i, r in enumerate(robots[::-1])}
    for r, sid, t0, t1, f in items:
        col = CRIT if f is not False else COL["far"]
        ax.barh(yi[r], t1 - t0, left=t0, height=0.56, color=col, edgecolor="white", lw=1)
        txt = SUB[sid] + ("  \u2717" if f is not False else "")
        inside = (t1 - t0) > 0.9 * len(txt)
        ax.text(t0 + 0.6 if inside else t1 + 0.6, yi[r], txt, va="center", fontsize=7,
                color="white" if inside else INK)
    ax.set_yticks(list(yi.values()), list(yi.keys()))
    ax.set_xlim(0, end)
    ax.set_title(title, loc="left", fontsize=8, color=INK)
    style(ax, "x")


def gantt_nominal(recs):
    d = episode(recs, "far", "nominal", "FP15_1", 0)
    fig, ax = plt.subplots(figsize=(3.6, 1.3))
    gantt(ax, bars(d["log"], d["makespan"]), ["robot1", "robot2", "robot3"], 40,
          f"FloorPlan15, 3 robots: makespan {d['makespan']} steps")
    ax.axvline(d["makespan"], color=INK2, lw=1, ls=(0, (3, 2)))
    ax.set_xlabel("time (simulation steps)")
    save(fig, "gantt_nominal.pdf")


def gantt_p3(recs):
    a1 = episode(recs, "a1", "p3", "FP15_1", 0)
    far = episode(recs, "far", "p3", "FP15_1", 0)
    fig, axs = plt.subplots(2, 1, figsize=(3.3, 2.4), sharex=True)
    gantt(axs[0], bars(a1["log"], a1["makespan"]), ["robot1", "robot2", "robot3"], 40,
          "Open loop (A1): apple subtask fails")
    gantt(axs[1], bars(far["log"], far["makespan"]), ["robot1", "robot2", "robot3"], 40,
          f"FAR-LLM: 1 LLM call + re-solve, done at step {far['makespan']}")
    rv = next(e["t"] for e in far["log"] if e["kind"] == "revise")
    axs[1].axvline(rv, color=INK2, lw=1, ls=(0, (3, 2)))
    axs[1].set_xlabel("time (simulation steps)")
    fig.tight_layout(h_pad=0.6)
    save(fig, "gantt_p3.pdf")


if __name__ == "__main__":
    recs = load()
    for f in (e1, e2, sweep, e3, gantt_nominal, gantt_p3):
        f(recs)
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
