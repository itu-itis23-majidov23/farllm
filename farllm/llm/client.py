"""Minimal Ollama client with cost accounting (calls, tokens, wall-clock)."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

import requests

OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("FARLLM_MODEL", "qwen2.5:7b-instruct")


@dataclass
class Cost:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    log: list = field(default_factory=list)

    def add(self, other: "Cost"):
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.seconds += other.seconds
        self.log += other.log

    def as_dict(self):
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "seconds": round(self.seconds, 2)}


class LLM:
    def __init__(self, model=DEFAULT_MODEL, temperature=0.6, num_ctx=12288, seed=0):
        self.model, self.temperature, self.num_ctx, self.seed = model, temperature, num_ctx, seed
        self.cost = Cost()

    def chat(self, messages, schema=None, max_tokens=1500, tag="", json_mode=False):
        if "/" in self.model:          # hosted OpenAI-compatible endpoint, e.g. "meta-llama/llama-3.1-8b-instruct"
            return self._chat_api(messages, schema, max_tokens, tag, json_mode)
        opts = {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx, "num_predict": max_tokens,
                "num_thread": 4}
        body = {"model": self.model, "messages": messages, "stream": False, "options": opts}
        if schema is not None:
            body["format"] = schema
        elif json_mode:
            body["format"] = "json"
        if self.model.startswith("qwen3"):
            body["think"] = False
        t0 = time.time()
        for attempt in range(3):
            try:
                r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=900)
                r.raise_for_status()
                d = r.json()
                break
            except Exception as e:  # transient server errors
                if attempt == 2:
                    raise
                time.sleep(5)
        dt = time.time() - t0
        text = d["message"]["content"]
        c = Cost(calls=1, prompt_tokens=d.get("prompt_eval_count", 0) or 0,
                 completion_tokens=d.get("eval_count", 0) or 0, seconds=dt,
                 log=[{"tag": tag, "prompt_tokens": d.get("prompt_eval_count", 0), "completion_tokens": d.get("eval_count", 0),
                       "seconds": round(dt, 2)}])
        self.cost.add(c)
        return text

    def _chat_api(self, messages, schema, max_tokens, tag, json_mode):
        """Same open-weight model served by an OpenAI-compatible API (OpenRouter by default), used when
        the laptop cannot run local inference. JSON-schema constrained decoding is requested via
        response_format and only providers that support it are allowed (require_parameters)."""
        base = os.environ.get("FARLLM_API_BASE", "https://openrouter.ai/api/v1")
        key = os.environ.get("FARLLM_API_KEY")
        if not key:
            kf = os.path.expanduser("~/.config/farllm/api_key")
            key = open(kf).read().strip() if os.path.exists(kf) else ""
        body = {"model": self.model, "messages": messages, "temperature": self.temperature, "seed": self.seed,
                "max_tokens": max_tokens, "usage": {"include": True}}
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "task_graph", "strict": True, "schema": schema}}
            body["provider"] = {"require_parameters": True}
        elif json_mode:
            body["response_format"] = {"type": "json_object"}
        t0 = time.time()
        for attempt in range(5):
            try:
                r = requests.post(f"{base}/chat/completions", json=body, timeout=300,
                                  headers={"Authorization": f"Bearer {key}"})
                if r.status_code == 429 or r.status_code >= 500:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                d = r.json()
                if "choices" not in d:
                    raise RuntimeError(str(d)[:300])
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        dt = time.time() - t0
        text = d["choices"][0]["message"].get("content") or ""
        u = d.get("usage") or {}
        c = Cost(calls=1, prompt_tokens=u.get("prompt_tokens", 0) or 0, completion_tokens=u.get("completion_tokens", 0) or 0,
                 seconds=dt, log=[{"tag": tag, "prompt_tokens": u.get("prompt_tokens", 0),
                                   "completion_tokens": u.get("completion_tokens", 0), "seconds": round(dt, 2),
                                   "provider": d.get("provider"), "usd": u.get("cost")}])
        self.cost.add(c)
        return text


def parse_json(text):
    """Parse a JSON object from model output (handles fences and leading prose)."""
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            return None
    return None
