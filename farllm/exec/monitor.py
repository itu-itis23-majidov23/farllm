"""Execution monitors.

FarMonitor (contribution C1): event-triggered local repair.
  (i)  action failure: retry once; then the subtask is re-assigned (failing robot excluded) by re-solving.
  (ii) robot dropout: the robot is removed from R and the remainder is re-solved.
  (iii) precondition violation (object inaccessible / not found / unmet effect): the LLM rewrites
       only the affected subtask from a compact state difference; the result is validated, spliced
       and re-solved.
  In every case finished subtasks are removed, subtasks in progress on healthy robots stay fixed,
  and the allocator re-solves the remainder warm-started from the previous schedule.
  Only event (iii) calls the LLM.

ReplanMonitor (baseline B1): on any failure, stop and re-run the full SMART-LLM pipeline.
"""
from __future__ import annotations

from ..alloc.build import build_instance
from ..graph import Schedule
from ..llm.decompose import revise

TRANSIENT = "transient execution failure"
ROBOT_SPECIFIC = ("lacks skill", "too heavy", "is unavailable", "hand full")


def state_diff(env, snapshot, names):
    """Compact description of changes since planning for objects with the given type names."""
    now = env.snapshot()
    lines = []
    for oid, cur in now.items():
        if not any(cur["type"].lower().startswith(n.lower()) for n in names if n):
            continue
        old = snapshot.get(oid)
        if old is None:
            continue
        pick = (env.obj(oid) or {}).get("pickupable")
        if pick and old["parents"] != cur["parents"]:
            def typ(ids):
                return ", ".join(sorted({now[i]["type"] for i in ids if i in now})) or "nothing"
            closed = env.closed_container(oid)
            extra = f" ({now[closed]['type']} is closed)" if closed else ""
            lines.append(f"{cur['type']} moved from {typ(old['parents'])} to {typ(cur['parents'])}{extra}")
        if old["isOpen"] != cur["isOpen"] and cur["isOpen"] is not None:
            lines.append(f"{cur['type']} is now {'open' if cur['isOpen'] else 'closed'}")
    return "; ".join(dict.fromkeys(lines))


class FarMonitor:
    def __init__(self, solver, llm, instruction, robots, env, snapshot, max_revisions=3, max_reassign=2,
                 time_limit=2.0, use_llm=True):
        self.solver, self.llm, self.instruction = solver, llm, instruction
        self.robots, self.env, self.snapshot = robots, env, snapshot
        self.max_revisions, self.max_reassign, self.time_limit = max_revisions, max_reassign, time_limit
        self.use_llm = use_llm
        self.forbid = set()
        self.reassign_count = {}
        self.revisions = 0
        self.events = {"retry": 0, "reassign": 0, "dropout": 0, "revise": 0, "resolve": 0, "giveup": 0,
                       "effect_violation": 0}

    # ---------------------------------------------------------------- hooks
    def on_action_failure(self, ex, p, r, a, err, t):
        if err == TRANSIENT and p.retries == 0:
            p.retries = 1
            self.events["retry"] += 1
            return
        if err == TRANSIENT or any(k in err for k in ROBOT_SPECIFIC):
            self.reassign(ex, p, r, t, err)
        else:
            self.revise_subtask(ex, p, a, err, t)

    def on_dropout(self, ex, r, t):
        self.events["dropout"] += 1
        for p in list(ex.running.values()):
            if r in p.team:
                self._drop_held(ex, p.team)
                ex.abort(p, t, f"{r} dropped out")
        self.resolve(ex, t)

    def on_subtask_done(self, ex, p, t):
        s = ex.sub(p.sid)
        bad = [e for e in (s.effects if s else []) if not self.effect_holds(e)]
        if bad and self.use_llm and self.revisions < self.max_revisions:
            self.events["effect_violation"] += 1
            ex.done.discard(p.sid)
            from ..graph import Action
            self.revise_subtask(ex, p, Action("verify", str(bad[0])),
                                f"expected effect {', '.join(map(str, bad))} does not hold", t, finished=True)

    def on_stall(self, ex, t):
        self.resolve(ex, t)
        if not any(ex.sched.team.get(v) for v in ex.pending()):
            for v in ex.pending():
                ex.failed.add(v)
                self.events["giveup"] += 1

    # ---------------------------------------------------------------- events
    def reassign(self, ex, p, r, t, err):
        self.events["reassign"] += 1
        self.reassign_count[p.sid] = self.reassign_count.get(p.sid, 0) + 1
        if self.reassign_count[p.sid] > self.max_reassign:
            if self.use_llm and self.revisions < self.max_revisions:
                from ..graph import Action
                return self.revise_subtask(ex, p, Action("retry", p.sid), err, t)
            ex.abort(p, t, "give up")
            ex.failed.add(p.sid)
            self.events["giveup"] += 1
            ex.dispatch(t)
            return
        self._drop_held(ex, p.team)
        ex.abort(p, t, f"reassign after: {err}")
        others = [x for x in ex.robots if ex.alive[x] and x != r]
        if others:
            self.forbid.add((p.sid, r))
        self.resolve(ex, t)

    def revise_subtask(self, ex, p, a, err, t, finished=False):
        if not self.use_llm or self.revisions >= self.max_revisions:
            if not finished:
                ex.abort(p, t, "give up (revision budget)")
            ex.failed.add(p.sid)
            self.events["giveup"] += 1
            ex.dispatch(t)
            return
        self.revisions += 1
        self.events["revise"] += 1
        if not finished:
            self._drop_held(ex, p.team)
            ex.abort(p, t, f"revise after: {err}")
        failed = ex.sub(p.sid)
        diff = state_diff(self.env, self.snapshot, failed.objects)
        alive = [x for x in self.robots if ex.alive[x.name]]
        done = set(ex.done) | set(ex.failed)
        g, info = revise(self.llm, self.instruction, ex.graph, failed, str(a), err, diff, done, self.env, alive)
        ex.log.add(t, "revise", sid=p.sid, err=err, diff=diff, valid=info["valid"],
                   new=[s.id for s in g.subtasks if s.id not in ex.graph.by_id()])
        ex.graph = g
        self.resolve(ex, t)

    # ---------------------------------------------------------------- re-solve
    def resolve(self, ex, t):
        self.events["resolve"] += 1
        alive = [r for r in self.robots if ex.alive[r.name]]
        pending = set(ex.pending())
        if not pending or not alive:
            if pending and not alive:
                for v in pending:
                    ex.failed.add(v)
            return
        release, rloc, est = {}, {}, {}
        for r in alive:
            p = ex.running_of(r.name)
            if p is not None:
                rem = sum(1 for a in p.actions[p.pc:] if a.skill != "GoToObject") + 2 * sum(
                    1 for a in p.actions[p.pc:] if a.skill == "GoToObject")
                release[r.name] = p.t + rem
            else:
                release[r.name] = max(t, ex.busy_until[r.name])
            rloc[r.name] = self.env.agent_cell[r.idx]
        for v in pending:
            preds = [u for u in ex.sub(v).after if u in ex.running]
            est[v] = max([t] + [release.get(ex.running[u].team[0], t) for u in preds])
        inst = build_instance(self.env, ex.graph, alive, pending=pending, release=release, rloc=rloc, est=est,
                              forbid={(v, r) for (v, r) in self.forbid if v in pending})
        # a subtask with predecessors that are neither done nor pending/running cannot start: drop edge
        sched = self.solver(inst, time_limit=self.time_limit, hint=ex.sched)
        if not sched.team and inst.forbid:
            inst.forbid = set()
            sched = self.solver(inst, time_limit=self.time_limit, hint=ex.sched)
        if not sched.team:
            ex.log.add(t, "resolve_failed", status=sched.status)
            for v in pending:
                ex.sched.team[v] = []
            return
        team = {k: v for k, v in ex.sched.team.items() if k not in pending}
        team.update(sched.team)
        order = {}
        for r in ex.robots:
            run = [p.sid for p in ex.running.values() if r in p.team]
            order[r] = run + sched.order.get(r, [])
        ex.sched = Schedule(team=team, start={**ex.sched.start, **sched.start}, order=order,
                            makespan=sched.makespan, solver=sched.solver, status=sched.status)
        ex.prepos = {}
        ex.log.add(t, "resolve", status=sched.status, team={v: sched.team[v] for v in pending})
        ex.dispatch(t)

    # ---------------------------------------------------------------- utils
    def _drop_held(self, ex, team):
        for m in team:
            i = ex.idx[m]
            if self.env.held(i) is not None:
                self.env.step(action="DropHandObject", forceAction=True, agentId=i)

    def effect_holds(self, e):
        env = self.env
        objs = env.candidates(e.obj)
        if not objs:
            return True
        if e.predicate == "inside" and e.target:
            tids = {o["objectId"] for o in env.candidates(e.target, "receptacle")} | {
                o["objectId"] for o in env.candidates(e.target)}
            return any(set(o.get("parentReceptacles") or []) & tids for o in objs)
        test = {"isOpen": lambda o: o.get("isOpen"), "isClosed": lambda o: not o.get("isOpen"),
                "isOn": lambda o: o.get("isToggled"), "isOff": lambda o: not o.get("isToggled"),
                "isSliced": lambda o: o.get("isSliced") or "Sliced" in o["objectType"],
                "isBroken": lambda o: o.get("isBroken"), "isCooked": lambda o: o.get("isCooked"),
                "isHeld": lambda o: True}.get(e.predicate)
        return True if test is None else any(test(o) for o in objs)


class ReplanMonitor:
    """B1: on the first failure of any kind, stop and re-run the full SMART-LLM pipeline (with the same
    state-difference text FAR-LLM receives), up to max_replans times; otherwise behave open-loop."""

    def __init__(self, replan_fn, robots, env, snapshot, max_replans=2):
        self.replan_fn, self.robots, self.env, self.snapshot = replan_fn, robots, env, snapshot
        self.max_replans = max_replans
        self.replans = 0
        self.events = {"replan": 0}

    def _replan(self, ex, t, reason, names):
        if self.replans >= self.max_replans:
            return False
        self.replans += 1
        self.events["replan"] += 1
        for p in list(ex.running.values()):
            for m in p.team:
                if self.env.held(ex.idx[m]) is not None:
                    self.env.step(action="DropHandObject", forceAction=True, agentId=ex.idx[m])
            ex.abort(p, t, "full re-plan")
        diff = state_diff(self.env, self.snapshot, names)
        alive = [r for r in self.robots if ex.alive[r.name]]
        graph, sched = self.replan_fn(alive, reason, diff, tag=f"r{self.replans}")
        ex.graph, ex.sched = graph, sched
        ex.done, ex.failed = set(), set()
        ex.prepos = {}
        ex.log.add(t, "replan", reason=reason, diff=diff, n=len(graph.subtasks))
        ex.dispatch(t)
        return True

    def on_action_failure(self, ex, p, r, a, err, t):
        if not self._replan(ex, t, f"{a} failed: {err}", [a.obj, a.target]):
            p.pc += 1
            if p.pc >= len(p.actions):
                ex.finish(p)

    def on_dropout(self, ex, r, t):
        if not self._replan(ex, t, f"{r} is no longer available", []):
            # open-loop fallback: dead robot's actions fail (executor handles alive=False)
            pass

    def on_subtask_done(self, ex, p, t):
        pass

    def on_stall(self, ex, t):
        pass
