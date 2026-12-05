"""Common pieces for the three agent implementations."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from ..schema import AuditReport

# Groq retired its Llama 3.x chat models for free and developer tiers in August 2026.
# gpt-oss-120b is the production model Groq recommends in their place.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# The local proxy (llm_proxy.py) handles 429s and retries itself, so framework clients only
# retry transport hiccups.
GROQ_MAX_RETRIES = 2
# Long, because the proxy may hold a request while it waits out a per-minute limit.
CLIENT_TIMEOUT_S = 1800

SYSTEM_PROMPT = """You are a data-quality auditor for a tabular health encounter extract.
Use the tools to inspect the data. Never guess numbers: every finding must cite tool output.
Start with schema_summary. Then check missingness, constant columns, duplicate ids, date logic,
range_check and unit_check (column "all" covers every ruled column), and drift_check on the
categorical columns when the data has more than one batch.

Some problems pass every one of those checks because each value is valid on its own. When the
table has clinical fields (diagnosis, treatment, free-text notes, labs), also look for values
that cannot all be true together: use crosstab on pairs of coded fields, group_summary to
compare a lab across facilities, and sample_rows to read notes next to the coded fields.

Report an issue only when the tool evidence is clear. Allowed issue_type values:
missingness, out_of_range, duplicate_id, date_logic, unit_mismatch, category_drift,
constant_column, note_contradiction (a note disagrees with a coded field),
implausible_pairing (two coded values that make no clinical sense together),
mislabeled_category (a category label that is wrong for the record).
Use the exact column name. For date logic problems use the end date column. When two fields
disagree, report the field more likely to be wrong: the coded field rather than the note, the
treatment rather than the diagnosis, the demographic label rather than the diagnosis.
Values that a unit factor explains are a unit_mismatch, not out_of_range.
Severity is low, medium or high."""

REPORT_FORMAT = (
    'Return the final report as a single JSON object with keys "issues" and "summary". '
    'Each issue has "column", "issue_type", "severity", "evidence" and "suggested_fix". '
    # gpt-oss on Groq otherwise tries to call a tool named "JSON" for the final answer.
    "Write the JSON as plain text in your reply. Do not call a tool to produce it."
)


@dataclass
class AgentRun:
    report: AuditReport
    llm_calls: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    tool_calls: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


_PROXY = None


def set_proxy(proxy) -> None:
    """Route every framework's Groq traffic through ``proxy`` (or None to clear)."""
    global _PROXY
    _PROXY = proxy


def get_proxy():
    """The active proxy, starting a cache-less one on first use in groq mode."""
    global _PROXY
    if _PROXY is None:
        from ..llm_proxy import GroqProxy

        groq_key()  # fail early and clearly without a key
        _PROXY = GroqProxy().start()
    return _PROXY


def endpoint() -> tuple[str, str]:
    """(OpenAI-compatible base URL, client key) for the active proxy."""
    from ..llm_proxy import DUMMY_KEY

    return get_proxy().openai_base_url, DUMMY_KEY


def groq_key() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY not set. Copy .env.example to .env and add your key.")
    return key


def groq_model_name(model: str | None) -> str:
    return model or os.getenv("ADQ_MODEL") or DEFAULT_GROQ_MODEL


_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(text: str) -> str:
    """Pull the last JSON object out of a model reply (fenced or bare)."""
    fenced = _FENCE.findall(text)
    if fenced:
        return fenced[-1]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in model output")
    return text[start:end + 1]


def parse_report(text: str) -> AuditReport:
    """Validate free text into an AuditReport. Raises on any schema problem."""
    return AuditReport.model_validate_json(extract_json(text))


def dumps_report(report: AuditReport) -> str:
    return json.dumps(report.model_dump(mode="json"))
