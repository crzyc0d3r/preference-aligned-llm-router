"""Decide which declared preference a prompt belongs to.

The matcher never asks "which model is smarter?".  It asks "which of the
route descriptions the operator wrote does this prompt look like?" -- a
similarity problem over short documents, not a capability judgement.

Two scorers ship here:

``LexicalScorer``
    Dependency-free TF-IDF style cosine similarity.  Deterministic, runs
    offline, and is what the tests and the demo use.

``EmbeddingScorer``
    Wraps any callable that turns text into a vector, so a real deployment can
    plug in a small classifier such as an Arch-Router-style preference model or
    an embedding endpoint without touching the rest of the gateway.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

from .config import Provider, RouterConfig, Route

_TOKEN = re.compile(r"[a-z0-9]+")

# Very common English words carry no routing signal; dropping them keeps the
# idf weights from being dominated by "the" and "a".
_STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from how i if in into is it
    its me my of on or that the their them then there these this to us was we
    what when where which who why will with you your""".split()
)


# Suffixes stripped longest-first.  This is not a linguistically correct
# stemmer and does not try to be: it exists so that a route description
# written as "refactoring source code" still matches a prompt that says
# "refactor this module".  Without it, lexical matching fails on ordinary
# English morphology and almost everything lands on the fallback route.
_SUFFIXES = (
    "ations", "ising", "izing", "ation", "ments", "ement", "ingly",
    "ing", "ised", "ized", "ise", "ize", "ment", "edly", "ies", "ers",
    "ed", "er", "es", "ly", "al", "s",
)
_MIN_STEM = 4


def stem(token: str) -> str:
    """Trim a common English suffix when a usable stem remains."""
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= _MIN_STEM:
            token = token[: -len(suffix)]
            break
    # "planning" -> "plann" -> "plan"; "stopped" -> "stopp" -> "stop".
    if len(token) > _MIN_STEM and token[-1] == token[-2] and token[-1] not in "aeiou":
        token = token[:-1]
    # "summaris" and "summarise" should agree; so should "writ" and "write".
    return token.rstrip("e")


def tokenize(text: str) -> List[str]:
    return [
        stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS
    ]


@dataclass(frozen=True)
class RoutingDecision:
    """The outcome of one routing call, including the runners-up."""

    route: str
    provider: Provider
    score: float
    fallback: bool
    scores: Tuple[Tuple[str, float], ...]

    @property
    def runner_up(self) -> Tuple[str, float] | None:
        return self.scores[1] if len(self.scores) > 1 else None

    @property
    def margin(self) -> float:
        """Gap to the second-best route -- a cheap confidence proxy."""
        second = self.runner_up
        return self.score - second[1] if second else self.score


class LexicalScorer:
    """Cosine similarity over idf-weighted bags of words."""

    def __init__(self, documents: Sequence[str]) -> None:
        self._docs = [tokenize(doc) for doc in documents]
        n = max(len(self._docs), 1)
        df: Counter[str] = Counter()
        for doc in self._docs:
            df.update(set(doc))
        # Smoothed idf: a term in every route description is worthless for
        # telling those routes apart, so it tends to zero.
        self._idf: Dict[str, float] = {
            term: math.log((n + 1) / (count + 1)) + 1.0 for term, count in df.items()
        }
        self._vectors = [self._vector(doc) for doc in self._docs]

    def _vector(self, tokens: Iterable[str]) -> Dict[str, float]:
        counts = Counter(tokens)
        if not counts:
            return {}
        vec = {
            term: (count / len(counts)) * self._idf.get(term, 1.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {term: v / norm for term, v in vec.items()}

    def score(self, query: str) -> List[float]:
        q = self._vector(tokenize(query))
        out = []
        for vec in self._vectors:
            # Iterate the shorter side; both vectors are already L2-normalised
            # so the dot product is the cosine.
            small, large = (q, vec) if len(q) <= len(vec) else (vec, q)
            out.append(sum(v * large.get(term, 0.0) for term, v in small.items()))
        return out


class EmbeddingScorer:
    """Cosine similarity in whatever space ``embed`` produces."""

    def __init__(self, documents: Sequence[str], embed: Callable[[str], Sequence[float]]) -> None:
        self._embed = embed
        self._vectors = [self._unit(embed(doc)) for doc in documents]

    @staticmethod
    def _unit(vec: Sequence[float]) -> List[float]:
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def score(self, query: str) -> List[float]:
        q = self._unit(self._embed(query))
        return [sum(a * b for a, b in zip(q, vec)) for vec in self._vectors]


class PreferenceMatcher:
    """Map a prompt onto one of the operator's declared preferences."""

    def __init__(self, config: RouterConfig, scorer=None) -> None:
        self.config = config
        self._routes: List[Route] = list(config.routes)
        docs = [f"{r.name} {r.description}" for r in self._routes]
        self._scorer = scorer if scorer is not None else LexicalScorer(docs)

    @staticmethod
    def prompt_from_messages(messages: Sequence[Dict[str, str]]) -> str:
        """Collapse a chat request into the text the routing decision sees.

        Only user turns are considered: a long system prompt is a property of
        the application, identical on every request, so including it would wash
        out the differences between prompts.  The last few user turns are kept
        because a follow-up like "now add tests" only makes sense in context.
        """
        user_turns = [
            str(m.get("content", ""))
            for m in messages
            if m.get("role") == "user" and m.get("content")
        ]
        return "\n".join(user_turns[-3:])

    def route(self, prompt: str) -> RoutingDecision:
        raw = self._scorer.score(prompt)
        ranked = sorted(
            ((r.name, s) for r, s in zip(self._routes, raw)),
            key=lambda pair: pair[1],
            reverse=True,
        )
        best_name, best_score = ranked[0]
        fallback = best_score < self.config.min_score
        chosen = self.config.default_route if fallback else best_name
        return RoutingDecision(
            route=chosen,
            provider=self.config.provider_for(chosen),
            score=best_score,
            fallback=fallback,
            scores=tuple(ranked),
        )
