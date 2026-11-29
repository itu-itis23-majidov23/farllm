"""SMART-LLM metrics (ported from data/aithor_connect/end_thread.py) plus makespan and LLM cost.

Difference from the released script: a goal condition counts once if *any* matching object
satisfies it (the original loop could count one condition several times).
"""
from __future__ import annotations


def _match(name, obj):
    return name.lower() in obj["name"].lower() or name.lower() in obj["objectType"].lower()


def goal_conditions(gt, objects):
    """Return list of (condition string, satisfied bool)."""
    out = []
    for g in gt:
        name, state, contains = g["name"], g.get("state"), g.get("contains") or []
        cands = [o for o in objects if _match(name, o)]
        if state:
            test = {
                "SLICED": lambda o: o.get("isSliced"), "OFF": lambda o: o.get("toggleable") and not o.get("isToggled"),
                "ON": lambda o: o.get("isToggled"), "HOT": lambda o: o.get("temperature") == "Hot",
                "COOKED": lambda o: o.get("isCooked"), "OPENED": lambda o: o.get("isOpen"),
                "CLOSED": lambda o: o.get("openable") and not o.get("isOpen"), "PICKED": lambda o: o.get("isPickedUp"),
                "BROKEN": lambda o: o.get("isBroken"),
            }.get(state, lambda o: False)
            out.append((f"{name}:{state}", any(bool(test(o)) for o in cands)))
        for rec in contains:
            ok = any(any(rec.lower() in rid.lower() for rid in (o.get("receptacleObjectIds") or [])) for o in cands)
            out.append((f"{rec} in {name}", ok))
    return out


def smart_metrics(gt, objects, exe_success, exe_total, transitions, trans_gt, max_trans):
    conds = goal_conditions(gt, objects)
    gcr = 1.0 if not conds else sum(ok for _, ok in conds) / len(conds)
    tc = int(gcr == 1.0)
    mx, gtn, n = max_trans + 1, trans_gt + 1, transitions + 1
    # SMART-LLM's end_thread.py, verbatim: a plan with FEWER sequential transitions than the ground-truth
    # minimum (i.e. more parallel) gets RU=0 when trans==max_trans and RU>1 otherwise; both give SR=0.
    if mx == gtn:
        ru_orig = 1.0 if n == gtn else 0.0
    else:
        ru_orig = (mx - n) / (mx - gtn)
    sr_orig = int(tc == 1 and ru_orig == 1.0)
    # Ours (used in all tables): monotone in the number of transitions, so being more parallel than the
    # ground truth is not penalised; identical to the original whenever n >= gtn.
    if n <= gtn:
        ru = 1.0
    elif mx == gtn:
        ru = 0.0
    else:
        ru = max(0.0, (mx - n) / (mx - gtn))
    sr = int(tc == 1 and ru == 1.0)
    exe = exe_success / exe_total if exe_total else 0.0
    return {"SR": sr, "TCR": tc, "GCR": gcr, "RU": ru, "Exe": exe, "RU_orig": ru_orig, "SR_orig": sr_orig,
            "conditions": conds}
