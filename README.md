# preference-aligned-llm-router

An OpenAI-compatible gateway that picks the downstream model per request, based
on **preferences you declare in plain English** rather than on a cost tier or a
difficulty score.

## What it does and why

A coding agent that renames a variable and a coding agent that redesigns a
retry policy both hit the same hardcoded frontier model, so both are billed at
the frontier rate. The obvious fix — swap everything to a cheaper model —
degrades exactly the requests you cared about. That trade-off only exists if
you assume every prompt deserves the same model.

Most routers try to resolve this by ranking models on benchmarks and sending
"hard" prompts to the "smarter" one. That framing is brittle: benchmark scores
move, they do not describe your workload, and nobody on the team can look at a
routing decision and say whether it was right.

This router inverts it. You write, in `config.yaml`, sentences like:

```yaml
- name: code
  provider: deep-code
  description: >
    Writing, refactoring or reviewing source code, functions, classes and
    modules, debugging a stack trace or exception, designing an API, ...
```

Each incoming prompt is matched against those descriptions and dispatched to
the provider whose description it most resembles. The routing policy becomes a
document a human wrote and can argue with, and every decision is traceable back
to the sentence that caused it. This is the design behind preference-based
routing models such as
[Arch-Router-1.5B](https://huggingface.co/katanemo/Arch-Router-1.5B) and the
[Plano](https://github.com/katanemo/plano) gateway; this repository is a
self-contained, dependency-light implementation of the same idea that runs
offline.

Because the gateway speaks the OpenAI chat API, any harness that can be pointed
at a custom base URL uses it with **zero application changes**: keep sending
`POST /v1/chat/completions`, and the `model` field you send is ignored in
favour of the policy.

## Architecture

```mermaid
flowchart TD
    A["Agent / app<br/>(OpenAI-compatible client)"] -->|"POST /v1/chat/completions"| B["gateway.py<br/>FastAPI, port 12000"]
    B --> C["matcher.py<br/>prompt_from_messages()"]
    C --> D{"PreferenceMatcher<br/>score prompt vs each<br/>route description"}
    P["config.yaml<br/>providers + plain-English routes"] -->|"load_config()"| E["config.py<br/>validate &amp; type"]
    E --> D
    D -->|"best score &lt; min_score"| F["default route"]
    D -->|"best score &ge; min_score"| G["winning route"]
    F --> H["resolve provider"]
    G --> H
    H -->|"rewrite model field,<br/>inject key from env"| I["_forward() via httpx"]
    I --> J["fast-chat<br/>(conversation, agentic)"]
    I --> K["deep-code<br/>(code, reasoning)"]
    I --> L["local<br/>(self-hosted)"]
    D -.->|"ranked scores"| M["trace.py<br/>TraceLog &rarr; traces/decisions.jsonl"]
    M -.->|"GET /v1/traces"| A
```

Two scorers are provided. `LexicalScorer` (the default) is idf-weighted cosine
similarity over stemmed bags of words — deterministic, offline, and good enough
to demonstrate the policy. `EmbeddingScorer` accepts any `text -> vector`
callable, so a production deployment can drop in a real preference classifier
or an embedding endpoint without touching the gateway.

The lightweight stemmer in `matcher.py` matters more than it looks. Without it,
a route described as "refactoring source code" does not match a prompt that
says "refactor this module", and ordinary English morphology pushes most
traffic onto the fallback route.

## Code map

| File | Responsibility |
|---|---|
| `config.yaml` | The routing policy itself: providers, plain-English route descriptions, default route, `min_score` floor. The only file you edit day to day. |
| `router/config.py` | Turns that YAML into frozen `Provider` / `Route` / `RouterConfig` objects. Validates eagerly — unknown provider, duplicate name, or a `default_route` that is not a declared route all fail at startup. API keys are read from the environment per request, never stored in config. |
| `router/matcher.py` | The routing decision. `tokenize`/`stem` normalise text; `LexicalScorer` and `EmbeddingScorer` score a prompt against every route description; `PreferenceMatcher.prompt_from_messages` collapses a chat request into routable text (last three user turns, system prompt deliberately excluded); `RoutingDecision` carries the winner plus the full ranking and the margin over the runner-up. |
| `router/trace.py` | `TraceRecord.build` captures one decision with its ranked scores, a truncated preview and a SHA-256 prefix instead of the raw prompt; `TraceLog` is a bounded ring optionally mirrored to JSONL, and `summary()` gives the route/provider traffic mix. |
| `router/gateway.py` | The FastAPI app. `POST /v1/chat/completions` routes and forwards; `POST /v1/route` classifies without dispatching (use this while tuning descriptions); `GET /v1/routes` shows the live policy; `GET /v1/traces` returns recent decisions and the mix; `GET /healthz` for liveness. |
| `demo.py` | Scores a handful of representative prompts against `config.yaml` and prints the resulting traffic mix. Calls no provider and needs no API key. |
| `tests/test_router.py` | Config validation, stemming, routing behaviour, fallback, system-prompt exclusion, the pluggable scorer, and trace redaction. |

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Offline demo — no keys, no network:

```bash
python demo.py
pytest -q
```

Run the gateway:

```bash
export MOONSHOT_API_KEY=...      # names come from config.yaml
export ANTHROPIC_API_KEY=...     # placeholders only; never commit real keys
uvicorn router.gateway:app --port 12000
```

Check a decision without spending anything:

```bash
curl -s localhost:12000/v1/route \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "debug this stack trace from prod"}'
```

Point a harness at it by setting its base URL to `http://localhost:12000/v1`.
Any non-empty string works as the client-side API key — the gateway holds the
real provider credentials — and the client's `model` field is ignored. Set a
context window of at least 128k if the harness asks, since the largest
configured model decides the real ceiling.

Inspect what happened:

```bash
curl -s localhost:12000/v1/traces | python -m json.tool
```

### Configuration

| Env var | Default | Meaning |
|---|---|---|
| `ROUTER_CONFIG` | `config.yaml` | Path to the policy file. |
| `ROUTER_TRACE` | `traces/decisions.jsonl` | Where decisions are mirrored. |
| `ROUTER_TIMEOUT` | `120` | Upstream request timeout in seconds. |

Provider keys are supplied through the env vars named by `api_key_env` in
`config.yaml`. No key is ever written to config, to the trace log, or to a
response.

## Tuning the policy

1. Run `demo.py` (or `POST /v1/route`) over prompts drawn from your real
   traffic.
2. Watch the **margin**, not just the winner. A margin near zero means two
   descriptions overlap and the decision is close to arbitrary.
3. Fix it by editing prose — add the vocabulary your users actually use to the
   description that should have won.
4. Watch `fallback_rate` in `GET /v1/traces`. A high rate means your
   descriptions do not cover the workload, not that `min_score` is too high.

## Related work

- [katanemo/plano](https://github.com/katanemo/plano) — the production AI-native
  proxy this pattern comes from (routing, guardrails, observability).
- [katanemo/Arch-Router-1.5B](https://huggingface.co/katanemo/Arch-Router-1.5B)
  — a routing model trained on human preference data rather than benchmarks.
