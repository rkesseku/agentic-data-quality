"""Deterministic stand-in for an LLM, shared by the three offline model adapters.

The policy is simple. Ask for ``schema_summary``, then ask for every check in
``rules.plan_checks``, then write the report with ``rules.report_from_results``.
It sees the data only through tool results that the framework fed back into the
conversation, so a correct offline report proves that tool registration, tool
execution, message passing and output validation all work. It says nothing
about how well a real model would audit.
"""

from __future__ import annotations

import json
from typing import Any

from ..rules import ToolCall, plan_checks, report_from_results
from ..schema import AuditReport

Observation = tuple[str, dict[str, Any], str]  # tool name, args, raw output


def _key(name: str, args: dict[str, Any]) -> str:
    return name + json.dumps(args, sort_keys=True)


def next_action(observations: list[Observation]) -> list[ToolCall] | AuditReport:
    """Return the next tool calls to make, or the final report."""
    parsed: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for name, args, raw in observations:
        try:
            parsed.append((name, args, json.loads(raw)))
        except (json.JSONDecodeError, TypeError):
            continue
    schema = next((p for n, _, p in parsed if n == "schema_summary"), None)
    if schema is None:
        return [("schema_summary", {})]
    done = {_key(n, a) for n, a, _ in parsed}
    remaining = [(n, a) for n, a in plan_checks(schema) if _key(n, a) not in done]
    if remaining:
        return remaining
    return report_from_results([p for p in parsed if p[0] != "schema_summary"])
