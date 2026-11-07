"""Allocation instance shared by the CP-SAT and greedy allocators."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class AllocInstance:
    ids: list                      # pending subtask ids
    K: dict                        # id -> list of required skills
    mass: dict                     # id -> heaviest picked object mass (kg), 0 if none
    dur: dict                      # id -> duration in steps (interactions + intra-subtask travel)
    edges: list                    # (u, v) precedence among pending subtasks
    est: dict                      # id -> earliest start (e.g. predecessor still running)
    robots: list                   # robot names available
    skills: dict                   # robot -> set of skills
    cap: dict                      # robot -> mass capacity
    release: dict                  # robot -> time robot becomes free
    rloc: dict                     # robot -> location key at release
    sloc: dict                     # id -> location key where subtask starts
    eloc: dict                     # id -> location key where subtask ends
    travel: Callable               # (loc_a, loc_b) -> steps
    forbid: set = field(default_factory=set)   # (id, robot) pairs not allowed (e.g. robot just failed it)

    def can_cover(self, v, team):
        sk = set()
        for r in team:
            sk |= set(self.skills[r])
        if not set(self.K[v]) <= sk:
            return False
        if self.mass.get(v, 0) > 0 and sum(self.cap[r] for r in team) + 1e-9 < self.mass[v]:
            return False
        return all((v, r) not in self.forbid for r in team)
