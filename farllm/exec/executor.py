"""Step-synchronous discrete-event multi-robot executor shared by all methods.

Each running subtask is a process with a team of robots. Processes advance one primitive at a
time in global time order, so the AI2-THOR state always reflects the chronological order of
actions across robots. Navigation costs its BFS path length, an interaction costs one step, and
a primitive whose effect already holds is skipped at no cost. Makespan is the time the last
process finishes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..graph import Schedule, TaskGraph

STRUCTURAL = ("not found", "inside closed", "receptacle closed", "not holding", "lacks skill", "too heavy",
              "hand full", "not toggleable", "cannot")


@dataclass
class Proc:
    sid: str
    team: list            # robot names
    actions: list
    performers: list | None
    start: int
    t: int                # time at which the next primitive starts
    pc: int = 0
    retries: int = 0
    failed_actions: int = 0


@dataclass
class EpisodeLog:
    events: list = field(default_factory=list)

    def add(self, t, kind, **kw):
        self.events.append({"t": t, "kind": kind, **kw})


class Executor:
    def __init__(self, env, robots, graph: TaskGraph, schedule: Schedule, perturb=None, monitor=None,
                 max_time=600, log: EpisodeLog | None = None):
        self.env = env
        self.robots = {r.name: r for r in robots}
        self.idx = {r.name: r.idx for r in robots}
        self.graph = graph
        self.sched = schedule
        self.perturb = perturb
        self.monitor = monitor
        self.max_time = max_time
        self.log = log or EpisodeLog()
        self.alive = {r.name: True for r in robots}
        self.busy_until = {r.name: 0 for r in robots}
        self.done, self.failed = set(), set()
        self.running: dict[str, Proc] = {}
        self.executed_by = {}      # sid -> team that finished it
        self.finish_time = {}
        self.total_exec = 0
        self.success_exec = 0
        self.t = 0
        self.dropout_done = False
        self.stopped = False
        self.prepos = {}

    # ------------------------------------------------------------------ helpers
    def sub(self, sid):
        return self.graph.by_id().get(sid)

    def preds(self, sid):
        s = self.sub(sid)
        ids = {x.id for x in self.graph.subtasks}
        return [u for u in s.after if u in ids]

    def finished(self, sid):
        return sid in self.done or sid in self.failed

    def pending(self):
        return [s.id for s in self.graph.subtasks if not self.finished(s.id) and s.id not in self.running]

    def robot_has(self, name, skill):
        return skill in self.robots[name].skills

    # ------------------------------------------------------------------ dispatch
    def dispatch(self, t):
        started = True
        while started:
            started = False
            for sid in list(self.pending()):
                team = self.sched.team.get(sid)
                if not team:
                    continue
                if not all(self.finished(u) for u in self.preds(sid)):
                    continue
                if any(self.running_of(r) for r in team):
                    continue
                # every team member must have this as its next unfinished subtask in its order
                ok = True
                for r in team:
                    nxt = next((x for x in self.sched.order.get(r, []) if not self.finished(x) and x not in self.running), None)
                    if nxt != sid:
                        ok = False
                        break
                if not ok:
                    continue
                if self.monitor is not None and not all(self.alive[r] for r in team):
                    continue
                st = max([t] + [self.busy_until[r] for r in team])
                s = self.sub(sid)
                self.running[sid] = Proc(sid=sid, team=list(team), actions=list(s.actions),
                                         performers=list(s.performers) if s.performers else None, start=st, t=st)
                self.log.add(st, "start", sid=sid, team=list(team))
                started = True
        self.preposition(t)

    def preposition(self, t):
        """Idle robots move toward the first object of their next assigned subtask while it waits
        for predecessors (applied identically to every method)."""
        for r in self.robots:
            if not self.alive[r] or self.running_of(r):
                continue
            nxt = next((x for x in self.sched.order.get(r, []) if not self.finished(x) and x not in self.running), None)
            if nxt is None or self.prepos.get(r) == nxt:
                continue
            s = self.sub(nxt)
            first = next((a for a in s.actions if a.obj), None) if s else None
            if first is None:
                continue
            name = first.target if first.skill == "PutObject" and first.target else first.obj
            oid = self.env.resolve(name, self.idx[r])
            if oid is None:
                continue
            c = self.env.goto(self.idx[r], oid)
            self.busy_until[r] = max(self.busy_until[r], t) + (c or 0)
            self.prepos[r] = nxt

    def running_of(self, r):
        for p in self.running.values():
            if r in p.team:
                return p
        return None

    # ------------------------------------------------------------------ main loop
    def run(self):
        self.dispatch(0)
        while self.running and not self.stopped:
            p = min(self.running.values(), key=lambda q: (q.t, q.sid))
            if (self.perturb is not None and self.perturb.dropout_time is not None and not self.dropout_done
                    and self.perturb.dropout_time <= p.t):
                self.t = max(self.t, self.perturb.dropout_time)
                self.handle_dropout(self.perturb.dropout_robot, self.t)
                continue
            if p.t > self.max_time:
                self.log.add(p.t, "timeout")
                break
            self.t = p.t
            self.step_proc(p)
            if not self.running:
                self.dispatch(self.t)
                if not self.running and self.monitor is not None and self.pending():
                    self.monitor.on_stall(self, self.t)
                    self.dispatch(self.t)
        self.makespan = max(self.finish_time.values(), default=0)
        return self

    def finish(self, p, failed=False):
        self.running.pop(p.sid, None)
        end = p.t
        for r in p.team:
            self.busy_until[r] = max(self.busy_until[r], end)
        if failed:
            self.failed.add(p.sid)
        else:
            self.done.add(p.sid)
        self.executed_by[p.sid] = list(p.team)
        self.finish_time[p.sid] = end
        self.log.add(end, "finish", sid=p.sid, failed=failed, failed_actions=p.failed_actions)
        if not failed and self.monitor is not None:
            self.monitor.on_subtask_done(self, p, end)
        self.dispatch(end)

    def abort(self, p, t, reason):
        """Stop a running subtask without finishing it (closed-loop re-allocation)."""
        self.running.pop(p.sid, None)
        for r in p.team:
            self.busy_until[r] = max(self.busy_until[r], t)
        self.log.add(t, "abort", sid=p.sid, reason=reason)

    # ------------------------------------------------------------------ primitives
    def performer(self, p, a, k):
        alive_team = [r for r in p.team if self.alive[r]] or p.team
        if p.performers and p.performers[k]:
            return p.performers[k]
        if a.skill == "PutObject":
            for r in alive_team:
                h = self.env.held(self.idx[r])
                if h and self.matches(h, a.obj):
                    return r
        capable = [r for r in alive_team if self.robot_has(r, a.skill)]
        return capable[0] if capable else alive_team[0]

    def matches(self, oid, name):
        o = self.env.obj(oid)
        if o is None:
            return False
        ids = {x["objectId"] for x in self.env.candidates(name)}
        return oid in ids

    def step_proc(self, p):
        if p.pc >= len(p.actions):
            self.finish(p)
            return
        a = p.actions[p.pc]
        k = p.pc
        r = self.performer(p, a, k)
        cost, ok, err, counted = self.execute(p, r, a)
        p.t += cost
        if ok:
            p.pc += 1
            p.retries = 0
            if p.pc >= len(p.actions):
                self.finish(p)
            return
        p.failed_actions += 1
        self.log.add(self.t, "fail", sid=p.sid, robot=r, action=str(a), err=err)
        if self.monitor is None:
            p.pc += 1                     # open loop: keep executing the script
            if p.pc >= len(p.actions):
                self.finish(p)
            return
        self.monitor.on_action_failure(self, p, r, a, err, p.t)

    def execute(self, p, r, a):
        """Run one primitive. Returns (cost, success, error, counted_in_exe)."""
        env, i = self.env, self.idx[r]
        if not self.alive[r]:
            if a.skill != "GoToObject":
                self.total_exec += 1
            return 0, False, f"{r} is unavailable", True
        related = [x for b in p.actions for x in (b.obj, b.target) if x]
        if a.skill == "GoToObject":
            oid = env.resolve(a.obj, i, contents=related)
            if oid is None:
                return 1, False, f"object {a.obj} not found", False
            cost = 0
            for m in p.team:
                if self.alive[m]:
                    c = env.goto(self.idx[m], oid)
                    cost = max(cost, c if c is not None else 1)
            return cost, True, "", False
        if not self.robot_has(r, a.skill):
            self.total_exec += 1
            return 1, False, f"{r} lacks skill {a.skill}", True

        purpose = {"PickupObject": "pickup", "SwitchOn": "toggle", "SwitchOff": "toggle",
                   "SliceObject": "slice"}.get(a.skill, "any")
        if a.skill == "PutObject":
            held = env.held(i)
            if held is None or not self.matches(held, a.obj):
                # coalition hand-over: a teammate holds it
                mate = next((m for m in p.team if m != r and env.held(self.idx[m]) and
                             self.matches(env.held(self.idx[m]), a.obj)), None)
                if mate is not None and not env.held(i):
                    hid = env.held(self.idx[mate])
                    env.step(action="DropHandObject", forceAction=True, agentId=self.idx[mate])
                    env.step(action="PickupObject", objectId=hid, forceAction=True, agentId=i)
                    held = env.held(i)
            if held is None or not self.matches(held, a.obj):
                self.total_exec += 1
                return 1, False, f"not holding {a.obj}", True
            tid = env.resolve(a.target or "", i, purpose="receptacle")
            if tid is None:
                self.total_exec += 1
                return 1, False, f"receptacle {a.target} not found", True
            tobj = env.obj(tid)
            if held in (tobj.get("receptacleObjectIds") or []):
                return 0, True, "", False
            nav = 0 if env.near(i, tid) else (env.goto(i, tid) or 1)
            if tobj.get("openable") and not tobj.get("isOpen"):
                self.total_exec += 1
                return nav + 1, False, f"receptacle closed: {tobj['objectType']}", True
            return self._interact(nav, dict(action="PutObject", objectId=tid, forceAction=True,
                                            placeStationary=True, agentId=i))

        if a.skill == "DropHandObject":
            if env.held(i) is None:
                return 0, True, "", False
            return self._interact(0, dict(action="DropHandObject", forceAction=True, agentId=i))
        if a.skill == "ThrowObject":
            if env.held(i) is None:
                self.total_exec += 1
                return 1, False, f"not holding {a.obj}", True
            return self._interact(0, dict(action="ThrowObject", moveMagnitude=50, forceAction=True, agentId=i))

        oid = env.resolve(a.obj, i, purpose=purpose, contents=related if a.skill in ("OpenObject", "CloseObject") else ())
        if oid is None:
            self.total_exec += 1
            return 1, False, f"object {a.obj} not found", True
        o = env.obj(oid)
        # effect already holds -> skip
        skip = {"OpenObject": o.get("isOpen") is True, "CloseObject": o.get("openable") and o.get("isOpen") is False,
                "SwitchOn": o.get("isToggled") is True, "SwitchOff": o.get("toggleable") and o.get("isToggled") is False,
                "SliceObject": o.get("isSliced") is True, "BreakObject": o.get("isBroken") is True,
                "PickupObject": env.held(i) == oid}.get(a.skill, False)
        if skip:
            return 0, True, "", False
        if o["objectType"] == "Blinds" and a.skill in ("OpenObject", "CloseObject"):
            # AI2-THOR 5.0 hangs (server timeout) on opening/closing Blinds: fail the action without calling it
            self.total_exec += 1
            return 1, False, "Blinds cannot be opened or closed", True
        nav = 0 if env.near(i, oid) else (env.goto(i, oid) or 1)
        closed = env.closed_container(oid)
        if closed is not None and a.skill != "OpenObject" and a.skill != "CloseObject":
            self.total_exec += 1
            return nav + 1, False, f"{o['objectType']} is inside closed {env.obj(closed)['objectType']}", True
        if a.skill == "PickupObject":
            if env.held(i) is not None:
                self.total_exec += 1
                return nav + 1, False, f"hand full ({env.obj(env.held(i))['objectType']})", True
            team_cap = sum(self.robots[m].capacity for m in p.team if self.alive[m])
            if o.get("mass", 0) > team_cap + 1e-9:
                self.total_exec += 1
                return nav + 1, False, f"{o['objectType']} too heavy ({o['mass']:.2f}>{team_cap:.2f})", True
        thor = {"OpenObject": "OpenObject", "CloseObject": "CloseObject", "BreakObject": "BreakObject",
                "SliceObject": "SliceObject", "SwitchOn": "ToggleObjectOn", "SwitchOff": "ToggleObjectOff",
                "PickupObject": "PickupObject", "PushObject": "PushObject", "PullObject": "PullObject"}.get(a.skill)
        if thor is None:
            self.total_exec += 1
            return 1, False, f"cannot execute {a.skill}", True
        kw = dict(action=thor, objectId=oid, forceAction=True, agentId=i)
        if thor in ("PushObject", "PullObject"):
            kw["moveMagnitude"] = 50
        return self._interact(nav, kw)

    def _interact(self, nav, kw):
        self.total_exec += 1
        if self.perturb is not None and self.perturb.draw_action_failure():
            return nav + 1, False, "transient execution failure", True
        ok, err = self.env.step(**kw)
        if ok:
            self.success_exec += 1
            return nav + 1, True, "", True
        return nav + 1, False, (err or "action failed")[:160], True

    # ------------------------------------------------------------------ perturbations
    def handle_dropout(self, r, t):
        self.dropout_done = True
        if r is None or r not in self.alive:
            return
        self.alive[r] = False
        i = self.idx[r]
        if self.env.held(i) is not None:
            self.env.step(action="DropHandObject", forceAction=True, agentId=i)
        self.log.add(t, "dropout", robot=r)
        if self.monitor is not None:
            self.monitor.on_dropout(self, r, t)

    # ------------------------------------------------------------------ structure
    def transitions(self):
        """Robot-utilisation transitions: length of the longest chain of executed subtasks (precedence
        or same-robot sequencing) minus one."""
        ex = [s for s in self.graph.subtasks if s.id in self.finish_time]
        if not ex:
            return 0
        ids = {s.id for s in ex}
        succ = {s.id: set() for s in ex}
        for s in ex:
            for u in s.after:
                if u in ids:
                    succ[u].add(s.id)
        for r in self.robots:
            seq = sorted([s.id for s in ex if r in self.executed_by.get(s.id, [])], key=lambda x: self.finish_time[x])
            for a, b in zip(seq, seq[1:]):
                succ[a].add(b)
        memo = {}

        def longest(u, stack=()):
            if u in memo:
                return memo[u]
            if u in stack:
                return 1
            memo[u] = 1 + max([longest(v, stack + (u,)) for v in succ[u]] + [0])
            return memo[u]
        return max(longest(s.id) for s in ex) - 1
