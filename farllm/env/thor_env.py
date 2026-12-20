"""AI2-THOR multi-agent wrapper used by every method (shared executor substrate).

Navigation is a teleport to the closest free reachable grid cell next to the object; its cost
is the BFS path length on the 0.25 m reachable-position grid (one step per cell). Every
interaction costs one step. Interactions use forceAction (as SMART-LLM does), but we add
explicit checks the released SMART-LLM executor does not perform: the robot must have the skill,
the team must carry the object's mass, objects inside closed receptacles are inaccessible,
and PutObject requires holding the object and an open receptacle.
"""
from __future__ import annotations

import math
import random
import re
from collections import deque

from ai2thor.controller import Controller

GRID = 0.25

ALIASES = {
    "light": "LightSwitch", "lights": "LightSwitch", "lightswitch": "LightSwitch", "switch": "LightSwitch",
    "trash": "GarbageCan", "trashcan": "GarbageCan", "garbage": "GarbageCan", "garbagebin": "GarbageCan",
    "dustbin": "GarbageCan", "bin": "GarbageCan", "trashbin": "GarbageCan",
    "tv": "Television", "television": "Television", "refrigerator": "Fridge", "fridge": "Fridge",
    "phone": "CellPhone", "mobilephone": "CellPhone", "cellphone": "CellPhone", "mobile": "CellPhone",
    "breadloaf": "Bread", "loaf": "Bread", "keychain": "KeyChain", "keys": "KeyChain",
    "countertop": "CounterTop", "counter": "CounterTop", "coffeemachine": "CoffeeMachine",
    "lamp": "FloorLamp", "floorlamp": "FloorLamp", "desklamp": "DeskLamp", "stove": "StoveBurner",
    "bathtub": "BathtubBasin", "tub": "BathtubBasin", "sink": "SinkBasin", "soap": "SoapBar",
    "barofsoap": "SoapBar", "sponge": "DishSponge", "dishsponge": "DishSponge", "racket": "TennisRacket",
    "bat": "BaseballBat", "cloth": "Cloth", "towel": "Towel", "table": "DiningTable",
}
TOGGLE_FALLBACK = {"FloorLamp": ["DeskLamp"], "DeskLamp": ["FloorLamp"], "StoveBurner": ["StoveKnob"]}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


class ThorEnv:
    def __init__(self, width=300, height=300, platform="CloudRendering"):
        self.width, self.height, self.platform = width, height, platform
        self.c = None
        self.scene = None
        self.n = 0

    # ------------------------------------------------------------------ lifecycle
    def reset(self, floor_plan: int, n_agents: int, seed: int):
        scene = f"FloorPlan{floor_plan}"
        kw = dict(scene=scene, agentCount=n_agents, gridSize=GRID, width=self.width, height=self.height,
                  visibilityDistance=1.5, snapToGrid=False, renderDepthImage=False,
                  renderInstanceSegmentation=False)
        if self.c is None:
            if self.platform == "CloudRendering":
                from ai2thor.platform import CloudRendering
                kw["platform"] = CloudRendering
            self.c = Controller(server_timeout=45.0, **kw)
        else:
            self.c.reset(**kw)
        self.scene, self.n = scene, n_agents
        rp = self.c.step(action="GetReachablePositions").metadata["actionReturn"]
        self.y0 = rp[0]["y"]
        self.cells = {}
        for p in rp:
            self.cells[(round(p["x"] / GRID), round(p["z"] / GRID))] = (p["x"], p["y"], p["z"])
        self._bfs_cache = {}
        rng = random.Random(10_000 + seed)
        keys = sorted(self.cells)
        rng.shuffle(keys)
        self.agent_cell = {}
        placed = 0
        for k in keys:
            if placed == n_agents:
                break
            if any(abs(k[0] - o[0]) + abs(k[1] - o[1]) < 2 for o in self.agent_cell.values()):
                continue
            ev = self._teleport(placed, k, yaw=rng.choice([0, 90, 180, 270]))
            if ev:
                self.agent_cell[placed] = k
                placed += 1
        assert placed == n_agents, "could not place agents"
        return self

    def stop(self):
        if self.c is not None:
            self.c.stop()
            self.c = None

    def kill(self):
        """Force-kill a hung or crashed simulator; the next reset() boots a fresh one."""
        c, self.c = self.c, None
        if c is None:
            return
        try:
            proc = c.server.unity_proc
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
        except Exception:
            pass
        try:
            c.stop()
        except Exception:
            pass

    # ------------------------------------------------------------------ state
    def objects(self):
        return self.c.last_event.metadata["objects"]

    def obj(self, oid):
        for o in self.objects():
            if o["objectId"] == oid:
                return o
        return None

    def held(self, i):
        """objectId held by agent i (per-agent metadata) or None."""
        md = self.c.last_event.events[i].metadata
        for o in md["objects"]:
            if o["isPickedUp"]:
                # isPickedUp is global; confirm it is in this agent's hand
                inv = md.get("inventoryObjects") or []
                if any(x["objectId"] == o["objectId"] for x in inv):
                    return o["objectId"]
        inv = md.get("inventoryObjects") or []
        return inv[0]["objectId"] if inv else None

    def object_types(self):
        return sorted({o["objectType"] for o in self.objects()})

    def snapshot(self):
        """Compact symbolic state used for planning-time beliefs and state-diffs."""
        snap = {}
        for o in self.objects():
            snap[o["objectId"]] = {
                "type": o["objectType"], "parents": tuple(sorted(o.get("parentReceptacles") or [])),
                "isOpen": o.get("isOpen"), "isToggled": o.get("isToggled"), "isSliced": o.get("isSliced"),
                "isBroken": o.get("isBroken"), "isPickedUp": o.get("isPickedUp"),
                "pos": (o["position"]["x"], o["position"]["z"])}
        return snap

    # ------------------------------------------------------------------ grid
    def cell_of_point(self, x, z):
        k = (round(x / GRID), round(z / GRID))
        if k in self.cells:
            return k
        return min(self.cells, key=lambda c: (c[0] - x / GRID) ** 2 + (c[1] - z / GRID) ** 2)

    def bfs(self, src):
        if src in self._bfs_cache:
            return self._bfs_cache[src]
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = (u[0] + dx, u[1] + dz)
                if v in self.cells and v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        self._bfs_cache[src] = dist
        return dist

    def path_len(self, a, b):
        if a == b:
            return 0
        d = self.bfs(a).get(b)
        if d is None:
            d = abs(a[0] - b[0]) + abs(a[1] - b[1])
        return d

    # ------------------------------------------------------------------ objects
    def candidates(self, name: str, purpose: str = "any"):
        """Object instances matching a (possibly informal) object name."""
        objs = self.objects()
        n = norm(name)
        types = {norm(o["objectType"]): o["objectType"] for o in objs}
        want = []
        if n in types:
            want.append(types[n])
        if n in ALIASES and norm(ALIASES[n]) in types and ALIASES[n] not in want:
            want.append(ALIASES[n])
        if not want:
            # singular/plural and substring matches, e.g. "Tomatoes", "LightSwitches"
            for t_norm, t in types.items():
                if n.rstrip("s") == t_norm or (len(n) > 3 and (t_norm.startswith(n) or n.startswith(t_norm))):
                    want.append(t)
        out = []
        for t in want:
            out += [o for o in objs if o["objectType"] == t]
            out += [o for o in objs if o["objectType"] == t + "Sliced"]
        if purpose == "receptacle":
            basins = [o for o in objs if any(o["objectType"] == t + "Basin" for t in want)]
            rec = [o for o in out if o.get("receptacle")]
            out = basins + rec if basins else rec or out
        if purpose == "toggle":
            tog = [o for o in out if o.get("toggleable")]
            if not tog:
                for t in want:
                    for alt in TOGGLE_FALLBACK.get(t, []):
                        tog += [o for o in objs if o["objectType"] == alt and o.get("toggleable")]
            out = tog or out
        if purpose == "pickup":
            # prefer whole objects; after slicing prefer slices
            whole = [o for o in out if o.get("pickupable") and not o.get("isSliced") and "Sliced" not in o["objectType"]]
            sliced = [o for o in out if o.get("pickupable") and "Sliced" in o["objectType"]]
            out = whole + sliced if whole else sliced or [o for o in out if o.get("pickupable")]
        if purpose == "slice":
            out = [o for o in out if o.get("sliceable") and not o.get("isSliced")] or out
        return out

    def resolve(self, name: str, agent: int | None = None, purpose="any", contents=()):
        """Instance for an object name: nearest to the agent; with `contents` (other object names of the
        same subtask), a receptacle instance that contains one of them comes first, e.g. OpenObject(Cabinet)
        in a subtask that picks up the Apple opens the cabinet the apple is in, not the nearest one."""
        cands = self.candidates(name, purpose)
        if not cands:
            return None
        inside = set()
        for c in contents:
            if c and norm(c) != norm(name):
                inside |= {o["objectId"] for o in self.candidates(c)}
        if agent is not None:
            ax, az = self.agent_xz(agent)
            dist = lambda o: (o["position"]["x"] - ax) ** 2 + (o["position"]["z"] - az) ** 2
        else:
            dist = lambda o: 0.0
        cands = sorted(cands, key=lambda o: (not (inside & set(o.get("receptacleObjectIds") or [])), dist(o)))
        return cands[0]["objectId"]

    def agent_xz(self, i):
        p = self.c.last_event.events[i].metadata["agent"]["position"]
        return p["x"], p["z"]

    def obj_cell(self, oid, occupied=()):
        """Best navigation cell next to an object (nearest free reachable cell)."""
        o = self.obj(oid)
        ox, oz = o["position"]["x"], o["position"]["z"]
        cells = sorted(self.cells, key=lambda c: (c[0] * GRID - ox) ** 2 + (c[1] * GRID - oz) ** 2)
        for c in cells:
            if c not in occupied:
                return c
        return cells[0]

    def name_cell(self, name, from_cell=None):
        """Planning-time estimate: navigation cell of the instance nearest to from_cell."""
        cands = self.candidates(name)
        if not cands:
            return None
        if from_cell is not None:
            fx, fz = from_cell[0] * GRID, from_cell[1] * GRID
            cands = sorted(cands, key=lambda o: (o["position"]["x"] - fx) ** 2 + (o["position"]["z"] - fz) ** 2)
        return self.obj_cell(cands[0]["objectId"])

    # ------------------------------------------------------------------ motion
    def _teleport(self, i, cell, yaw=None, look_at=None):
        x, y, z = self.cells[cell]
        horizon = 30
        if look_at is not None:
            dx, dz = look_at[0] - x, look_at[2] - z
            yaw = (math.degrees(math.atan2(dx, dz)) + 360) % 360
            d = max(math.hypot(dx, dz), 0.1)
            horizon = max(-30, min(60, math.degrees(math.atan2(y + 0.9 - look_at[1], d))))
        ev = self.c.step(action="Teleport", position=dict(x=x, y=y, z=z), rotation=dict(x=0, y=yaw or 0, z=0),
                         horizon=horizon, standing=True, agentId=i)
        if ev.metadata["lastActionSuccess"]:
            self.agent_cell[i] = cell
            return True
        return False

    def goto(self, i, oid):
        """Teleport agent i next to object oid; returns path cost in steps (None if impossible)."""
        o = self.obj(oid)
        if o is None:
            return None
        occupied = {c for j, c in self.agent_cell.items() if j != i}
        ox, oy, oz = o["position"]["x"], o["position"]["y"], o["position"]["z"]
        cells = sorted(self.cells, key=lambda c: (c[0] * GRID - ox) ** 2 + (c[1] * GRID - oz) ** 2)
        src = self.agent_cell[i]
        for c in cells[:12]:
            if c in occupied:
                continue
            if c == src:
                return 0
            cost = self.path_len(src, c)
            if self._teleport(i, c, look_at=(ox, oy, oz)):
                return cost
        return None

    def near(self, i, oid, radius=1.6):
        o = self.obj(oid)
        if o is None:
            return False
        ax, az = self.agent_xz(i)
        return math.hypot(o["position"]["x"] - ax, o["position"]["z"] - az) <= radius

    # ------------------------------------------------------------------ checks
    def closed_container(self, oid):
        """Return the closed openable receptacle containing oid, else None."""
        o = self.obj(oid)
        for pid in (o.get("parentReceptacles") or []) if o else []:
            p = self.obj(pid)
            if p and p.get("openable") and not p.get("isOpen"):
                return pid
        return None

    def step(self, **kw):
        ev = self.c.step(**kw)
        return ev.metadata["lastActionSuccess"], ev.metadata.get("errorMessage", "")
