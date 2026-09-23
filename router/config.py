"""Typed loading of the router's declarative configuration.

The whole point of preference-aligned routing is that the routing policy is a
document a human wrote in plain English, not a threshold someone tuned.  This
module is the boundary where that document becomes typed objects, and it fails
loudly on anything ambiguous (a route pointing at an unknown provider, a
duplicate name, a missing default) so that misconfiguration surfaces at start
up rather than on a live request.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml


@dataclass(frozen=True)
class Provider:
    """One downstream OpenAI-compatible endpoint."""

    name: str
    model: str
    base_url: str
    api_key_env: str
    price_per_mtok: float = 0.0

    def api_key(self) -> str:
        """Read the key from the environment at call time.

        Deliberately not cached and never logged: the key exists in this
        process only for the lifetime of one outbound request.
        """
        return os.environ.get(self.api_key_env, "")


@dataclass(frozen=True)
class Route:
    """A plain-English preference plus the provider it selects."""

    name: str
    provider: str
    description: str


@dataclass(frozen=True)
class RouterConfig:
    providers: Dict[str, Provider] = field(default_factory=dict)
    routes: List[Route] = field(default_factory=list)
    default_route: str = ""
    min_score: float = 0.05

    def provider_for(self, route_name: str) -> Provider:
        for route in self.routes:
            if route.name == route_name:
                return self.providers[route.provider]
        raise KeyError(f"unknown route: {route_name}")


def _require(mapping: Dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ValueError(f"missing required field {key!r} in {where}")
    return mapping[key]


def parse_config(raw: Dict[str, Any]) -> RouterConfig:
    """Validate a already-deserialised config mapping."""
    providers: Dict[str, Provider] = {}
    for entry in _require(raw, "providers", "config root"):
        name = _require(entry, "name", "provider")
        if name in providers:
            raise ValueError(f"duplicate provider name: {name}")
        providers[name] = Provider(
            name=name,
            model=_require(entry, "model", f"provider {name}"),
            base_url=_require(entry, "base_url", f"provider {name}").rstrip("/"),
            api_key_env=_require(entry, "api_key_env", f"provider {name}"),
            price_per_mtok=float(entry.get("price_per_mtok", 0.0)),
        )

    routes: List[Route] = []
    seen = set()
    for entry in _require(raw, "routes", "config root"):
        name = _require(entry, "name", "route")
        if name in seen:
            raise ValueError(f"duplicate route name: {name}")
        seen.add(name)
        provider = _require(entry, "provider", f"route {name}")
        if provider not in providers:
            raise ValueError(f"route {name!r} points at unknown provider {provider!r}")
        routes.append(
            Route(
                name=name,
                provider=provider,
                description=" ".join(
                    _require(entry, "description", f"route {name}").split()
                ),
            )
        )

    if not routes:
        raise ValueError("config declares no routes")

    default_route = raw.get("default_route") or routes[0].name
    if default_route not in seen:
        raise ValueError(f"default_route {default_route!r} is not a declared route")

    return RouterConfig(
        providers=providers,
        routes=routes,
        default_route=default_route,
        min_score=float(raw.get("min_score", 0.05)),
    )


def load_config(path: str | Path) -> RouterConfig:
    """Load and validate ``config.yaml``."""
    with open(path, "r", encoding="utf-8") as handle:
        return parse_config(yaml.safe_load(handle))
