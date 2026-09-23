"""Behavioural tests for the preference matcher and the config loader."""

from __future__ import annotations

import pytest

from router.config import parse_config
from router.matcher import EmbeddingScorer, PreferenceMatcher, stem, tokenize
from router.trace import TraceLog, TraceRecord

RAW = {
    "providers": [
        {"name": "cheap", "model": "m-small", "base_url": "http://x/v1", "api_key_env": "A"},
        {"name": "strong", "model": "m-large", "base_url": "http://y/v1/", "api_key_env": "B"},
    ],
    "routes": [
        {
            "name": "conversation",
            "provider": "cheap",
            "description": "chit chat brainstorming summarising a discussion general knowledge",
        },
        {
            "name": "code",
            "provider": "strong",
            "description": "writing refactoring reviewing source code debugging a stack trace unit tests",
        },
    ],
    "default_route": "conversation",
    "min_score": 0.05,
}


@pytest.fixture()
def config():
    return parse_config(RAW)


def test_base_url_is_normalised(config):
    assert config.providers["strong"].base_url == "http://y/v1"


def test_unknown_provider_is_rejected():
    raw = {**RAW, "routes": [{"name": "x", "provider": "nope", "description": "d"}]}
    with pytest.raises(ValueError, match="unknown provider"):
        parse_config(raw)


def test_duplicate_route_is_rejected():
    raw = {**RAW, "routes": RAW["routes"] + [RAW["routes"][0]]}
    with pytest.raises(ValueError, match="duplicate route"):
        parse_config(raw)


def test_default_route_must_exist():
    with pytest.raises(ValueError, match="default_route"):
        parse_config({**RAW, "default_route": "missing"})


def test_stopwords_are_dropped():
    assert tokenize("This is the plan for you") == ["plan"]


@pytest.mark.parametrize(
    "word,expected",
    [
        ("refactoring", "refactor"),
        ("refactor", "refactor"),
        ("planning", "plan"),
        ("summarising", "summar"),
        ("summarise", "summar"),
        ("tests", "test"),
        ("debugging", "debug"),
    ],
)
def test_stemmer_collapses_morphology(word, expected):
    assert stem(word) == expected


def test_stemmer_leaves_short_words_alone():
    assert stem("api") == "api"
    assert stem("css") == "css"


def test_code_prompt_picks_the_code_route(config):
    decision = PreferenceMatcher(config).route(
        "Please refactor this source code and add unit tests"
    )
    assert decision.route == "code"
    assert decision.provider.model == "m-large"
    assert not decision.fallback


def test_chat_prompt_picks_the_conversation_route(config):
    decision = PreferenceMatcher(config).route(
        "Let's brainstorm, summarising our discussion so far"
    )
    assert decision.route == "conversation"
    assert decision.provider.model == "m-small"


def test_unmatched_prompt_falls_back(config):
    decision = PreferenceMatcher(config).route("zzz qqq vvv")
    assert decision.fallback
    assert decision.route == config.default_route


def test_decision_exposes_full_ranking(config):
    decision = PreferenceMatcher(config).route("debugging a stack trace")
    names = [name for name, _ in decision.scores]
    assert sorted(names) == ["code", "conversation"]
    assert decision.margin >= 0


def test_only_recent_user_turns_are_routed(config):
    messages = [
        {"role": "system", "content": "You are a brainstorming partner for chit chat"},
        {"role": "user", "content": "refactor the source code in utils.py"},
        {"role": "assistant", "content": "sure"},
    ]
    prompt = PreferenceMatcher.prompt_from_messages(messages)
    assert "brainstorming" not in prompt
    assert PreferenceMatcher(config).route(prompt).route == "code"


def test_embedding_scorer_is_pluggable(config):
    # A toy embedder: dimension 0 fires on "code", dimension 1 on "chat".
    def embed(text):
        low = text.lower()
        return [float("code" in low), float("chat" in low) + 0.001]

    matcher = PreferenceMatcher(
        config,
        scorer=EmbeddingScorer(
            [f"{r.name} {r.description}" for r in config.routes], embed
        ),
    )
    assert matcher.route("some code here").route == "code"


def test_trace_redacts_and_summarises(config):
    trace = TraceLog()
    decision = PreferenceMatcher(config).route("refactor source code")
    record = TraceRecord.build("x" * 500, decision)
    trace.add(record)
    assert len(record.prompt_preview) <= 83
    assert "x" * 500 not in record.prompt_preview
    assert len(record.prompt_hash) == 16
    assert trace.summary()["requests"] == 1
    assert trace.summary()["by_route"]["code"] == 1
