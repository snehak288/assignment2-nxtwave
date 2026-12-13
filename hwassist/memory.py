"""Session memory: what the assistant remembers during one chat.

Two kinds of memory:
  1. Tool cache: hardware JSON from tools already run in this chat.
     Hardware doesn't change mid-chat, so asking the CPU twice reuses the
     first result instead of running the command again.
  2. Conversation history: the last few questions and answers, so a
     follow-up like "and how many threads?" makes sense to the model.

Only plain question/answer text goes into the history (not raw tool JSON),
so the small model's context stays small. Nothing is saved to disk: when
the chat ends, the memory is gone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

MAX_TURNS = 6  # question+answer pairs kept for the model


def cache_key(name: str, args: Any) -> str:
    """Same tool + same arguments -> same key. {} and None count as equal."""
    return f"{name}:{json.dumps(args or {}, sort_keys=True, default=str)}"


@dataclass
class SessionMemory:
    max_turns: int = MAX_TURNS
    cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    turns: list[tuple[str, str]] = field(default_factory=list)  # (question, answer)
    hits: int = 0  # how many times the cache saved running a tool

    # ---- tool cache ----
    def run_tool(self, name: str, args: Any,
                 run: Callable[[str, Any], dict[str, Any]]) -> tuple[dict[str, Any], bool]:
        """Return (result, was_cached). Only successful results are cached,
        so a failed tool is tried again next time."""
        key = cache_key(name, args)
        if key in self.cache:
            self.hits += 1
            return self.cache[key], True
        result = run(name, args)
        if isinstance(result, dict) and result.get("ok") is True:
            self.cache[key] = result
        return result, False

    # ---- conversation history ----
    def add_turn(self, question: str, answer: str) -> None:
        self.turns.append((question, answer))
        del self.turns[:-self.max_turns]  # keep only the newest turns

    def history(self) -> list[dict[str, str]]:
        """Earlier turns in the message format the model expects."""
        messages: list[dict[str, str]] = []
        for question, answer in self.turns:
            messages.append({"role": "user", "content": question})
            messages.append({"role": "assistant", "content": answer})
        return messages

    def clear(self) -> None:
        self.cache.clear()
        self.turns.clear()
        self.hits = 0
