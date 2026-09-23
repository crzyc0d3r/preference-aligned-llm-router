"""Append-only record of routing decisions.

Routing is only trustworthy if you can go back and ask why a given prompt went
where it did.  Each record holds the ranked scores, so a bad decision is
debuggable as "the code route scored 0.31 and conversation scored 0.29" rather
than as an opaque model name in a bill.

Prompts are stored as a truncated preview plus a hash, never in full: the log
is an operational artefact and should not become a second copy of user data.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .matcher import RoutingDecision

PREVIEW_CHARS = 80


@dataclass(frozen=True)
class TraceRecord:
    timestamp: float
    prompt_hash: str
    prompt_preview: str
    route: str
    provider: str
    model: str
    score: float
    margin: float
    fallback: bool
    scores: List[List[Any]]
    latency_ms: Optional[float] = None
    error: Optional[str] = None

    @classmethod
    def build(
        cls,
        prompt: str,
        decision: RoutingDecision,
        latency_ms: Optional[float] = None,
        error: Optional[str] = None,
    ) -> "TraceRecord":
        preview = prompt[:PREVIEW_CHARS].replace("\n", " ")
        if len(prompt) > PREVIEW_CHARS:
            preview += "..."
        return cls(
            timestamp=time.time(),
            prompt_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
            prompt_preview=preview,
            route=decision.route,
            provider=decision.provider.name,
            model=decision.provider.model,
            score=round(decision.score, 4),
            margin=round(decision.margin, 4),
            fallback=decision.fallback,
            scores=[[name, round(score, 4)] for name, score in decision.scores],
            latency_ms=latency_ms,
            error=error,
        )


class TraceLog:
    """Bounded in-memory ring, optionally mirrored to a JSONL file."""

    def __init__(self, path: str | Path | None = None, capacity: int = 500) -> None:
        self.path = Path(path) if path else None
        self.capacity = capacity
        self._records: List[TraceRecord] = []
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, record: TraceRecord) -> TraceRecord:
        with self._lock:
            self._records.append(record)
            if len(self._records) > self.capacity:
                del self._records[: len(self._records) - self.capacity]
            if self.path:
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(asdict(record)) + "\n")
        return record

    def recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return [asdict(r) for r in self._records[-limit:]][::-1]

    def summary(self) -> Dict[str, Any]:
        """Route/provider mix -- the number you actually watch after rollout."""
        with self._lock:
            records = list(self._records)
        if not records:
            return {"requests": 0, "by_route": {}, "by_provider": {}, "fallback_rate": 0.0}
        by_route: Dict[str, int] = {}
        by_provider: Dict[str, int] = {}
        for r in records:
            by_route[r.route] = by_route.get(r.route, 0) + 1
            by_provider[r.provider] = by_provider.get(r.provider, 0) + 1
        return {
            "requests": len(records),
            "by_route": by_route,
            "by_provider": by_provider,
            "fallback_rate": round(
                sum(1 for r in records if r.fallback) / len(records), 4
            ),
        }
