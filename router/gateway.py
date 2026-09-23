"""OpenAI-compatible gateway that dispatches by declared preference.

An agent harness that speaks the OpenAI chat API can be pointed at this
process without a single code change: it keeps sending POSTs to
``/v1/chat/completions`` with some model name, and the gateway quietly decides
which real provider should answer.  That is the whole trick -- the routing
policy lives in ``config.yaml``, outside the application.

Run it with::

    uvicorn router.gateway:app --port 12000
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict

import httpx
from fastapi import FastAPI, HTTPException, Request

from .config import Provider, RouterConfig, load_config
from .matcher import PreferenceMatcher
from .trace import TraceLog, TraceRecord

CONFIG_PATH = os.environ.get("ROUTER_CONFIG", "config.yaml")
TRACE_PATH = os.environ.get("ROUTER_TRACE", "traces/decisions.jsonl")
REQUEST_TIMEOUT = float(os.environ.get("ROUTER_TIMEOUT", "120"))


def create_app(config: RouterConfig | None = None, trace: TraceLog | None = None) -> FastAPI:
    config = config or load_config(Path(CONFIG_PATH))
    matcher = PreferenceMatcher(config)
    trace = trace if trace is not None else TraceLog(TRACE_PATH)
    app = FastAPI(title="preference-aligned-llm-router")
    app.state.config = config
    app.state.matcher = matcher
    app.state.trace = trace

    @app.get("/healthz")
    def healthz() -> Dict[str, Any]:
        return {"status": "ok", "routes": [r.name for r in config.routes]}

    @app.get("/v1/routes")
    def routes() -> Dict[str, Any]:
        """The active policy, so operators can confirm what is deployed."""
        return {
            "default_route": config.default_route,
            "min_score": config.min_score,
            "routes": [
                {
                    "name": r.name,
                    "provider": r.provider,
                    "model": config.providers[r.provider].model,
                    "description": r.description,
                }
                for r in config.routes
            ],
        }

    @app.post("/v1/route")
    async def explain(body: Dict[str, Any]) -> Dict[str, Any]:
        """Classify without dispatching -- useful for tuning descriptions."""
        prompt = body.get("prompt") or matcher.prompt_from_messages(
            body.get("messages", [])
        )
        if not prompt:
            raise HTTPException(400, "supply either 'prompt' or 'messages'")
        decision = matcher.route(prompt)
        return {
            "route": decision.route,
            "provider": decision.provider.name,
            "model": decision.provider.model,
            "score": round(decision.score, 4),
            "margin": round(decision.margin, 4),
            "fallback": decision.fallback,
            "scores": [[n, round(s, 4)] for n, s in decision.scores],
        }

    @app.get("/v1/traces")
    def traces(limit: int = 50) -> Dict[str, Any]:
        return {"summary": trace.summary(), "records": trace.recent(limit)}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Dict[str, Any]:
        body = await request.json()
        messages = body.get("messages") or []
        if not messages:
            raise HTTPException(400, "'messages' is required")

        prompt = matcher.prompt_from_messages(messages)
        decision = matcher.route(prompt)
        provider = decision.provider

        # The caller's `model` field is intentionally discarded: the harness
        # sends a placeholder, the policy picks the real model.
        payload = dict(body)
        payload["model"] = provider.model

        started = time.perf_counter()
        try:
            data = await _forward(provider, payload)
        except httpx.HTTPError as exc:
            trace.add(
                TraceRecord.build(
                    prompt,
                    decision,
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    error=type(exc).__name__,
                )
            )
            raise HTTPException(502, f"upstream {provider.name} failed: {type(exc).__name__}")

        trace.add(
            TraceRecord.build(
                prompt,
                decision,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        )
        # Surface the decision on the response so callers can log it too.
        data.setdefault("x_router", {})
        data["x_router"] = {
            "route": decision.route,
            "provider": provider.name,
            "model": provider.model,
            "fallback": decision.fallback,
        }
        return data

    return app


async def _forward(provider: Provider, payload: Dict[str, Any]) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    key = provider.api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        response = await client.post(
            f"{provider.base_url}/chat/completions", json=payload, headers=headers
        )
        response.raise_for_status()
        return response.json()


# Built at import so `uvicorn router.gateway:app` works out of the box.  A
# missing or invalid config must not make the module unimportable (the unit
# tests import it with their own in-memory config), so failure is deferred.
try:
    app = create_app()
except Exception as _exc:  # pragma: no cover - exercised only on misconfig
    _startup_error = _exc
    app = FastAPI(title="preference-aligned-llm-router (unconfigured)")

    @app.get("/healthz")
    def _broken() -> Dict[str, Any]:
        raise HTTPException(500, f"config error: {_startup_error}")
