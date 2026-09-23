#!/usr/bin/env python3
"""Show the routing policy at work without calling any provider.

Every prompt below is scored against the plain-English route descriptions in
``config.yaml``; nothing leaves the machine.  This is the fastest way to tell
whether a description needs rewording before you put the gateway in front of a
real agent.
"""

from __future__ import annotations

from router import PreferenceMatcher, TraceLog, load_config
from router.trace import TraceRecord

PROMPTS = [
    "Refactor this function so the retry logic lives in a decorator.",
    "What's a good name for a golden retriever puppy?",
    "Here's a stack trace from prod, why is it raising KeyError on cold start?",
    "Plan the steps: read the CSV, call the geocoding API, then write results back.",
    "Prove that the sum of the first n odd numbers is n squared.",
    "Summarise what we agreed in the meeting notes below.",
    "asdkjh qwe zxc",
]


def main() -> None:
    config = load_config("config.yaml")
    matcher = PreferenceMatcher(config)
    trace = TraceLog()

    width = max(len(p) for p in PROMPTS)
    print(f"{'prompt'.ljust(width)}  {'route':<13} {'model':<22} score  margin")
    print("-" * (width + 52))
    for prompt in PROMPTS:
        decision = matcher.route(prompt)
        trace.add(TraceRecord.build(prompt, decision))
        flag = " (fallback)" if decision.fallback else ""
        print(
            f"{prompt.ljust(width)}  {decision.route:<13} "
            f"{decision.provider.model:<22} {decision.score:.3f}  "
            f"{decision.margin:.3f}{flag}"
        )

    print("\ntraffic mix:", trace.summary())


if __name__ == "__main__":
    main()
