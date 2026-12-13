"""Per-scene JSON schema for the task graph. Ollama compiles it into a llama.cpp grammar, so skill
names, object types and effect predicates are enumerated from the robot library and the scene:
the output is syntactically valid and grounded by construction (C3)."""
from __future__ import annotations

from ..graph import ALL_SKILLS, PREDICATES


def task_graph_schema(object_types, skills=None, max_subtasks=8):
    skills = list(skills or ALL_SKILLS)
    objs = sorted(set(object_types))
    action = {"type": "object", "properties": {
        "skill": {"type": "string", "enum": skills},
        "object": {"type": "string", "enum": objs},
        "target": {"type": "string", "enum": objs + [""]}},
        "required": ["skill", "object", "target"], "additionalProperties": False}
    effect = {"type": "object", "properties": {
        "predicate": {"type": "string", "enum": PREDICATES},
        "object": {"type": "string", "enum": objs},
        "target": {"type": "string", "enum": objs + [""]}},
        "required": ["predicate", "object", "target"], "additionalProperties": False}
    subtask = {"type": "object", "properties": {
        "id": {"type": "string", "pattern": "^s[0-9]+$"},
        "description": {"type": "string"},
        "actions": {"type": "array", "items": action, "minItems": 1, "maxItems": 24},
        "after": {"type": "array", "items": {"type": "string", "pattern": "^s[0-9]+$"}},
        "effects": {"type": "array", "items": effect}},
        "required": ["id", "description", "actions", "after", "effects"], "additionalProperties": False}
    return {"type": "object", "properties": {
        "goals": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": max_subtasks},
        "subtasks": {"type": "array", "items": subtask, "minItems": 1, "maxItems": max_subtasks}},
        "required": ["goals", "subtasks"], "additionalProperties": False}
