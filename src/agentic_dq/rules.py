"""The no-LLM rules baseline.

``plan_checks`` decides which tool calls to make from the schema summary, and
``report_from_results`` turns tool outputs into an :class:`AuditReport` with
fixed thresholds. The baseline runs both directly. The offline scripted models
for the three agent frameworks use the same two functions, but they only see
tool outputs through the framework's own tool-calling loop, so an offline run
checks the plumbing end to end without pretending to measure a model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .domain import BATCH_COLUMN, DATE_PAIRS, ID_COLUMN
from .schema import AuditReport, Issue, IssueType, Severity
from .tools import Toolbox

MAX_CATEGORICAL_LEVELS = 50


@dataclass(frozen=True)
class Thresholds:
    missing_rate: float = 0.05
    missing_batch_gap: float = 0.05
    unit_rate: float = 0.005
    psi: float = 0.10


ToolCall = tuple[str, dict[str, Any]]


def plan_checks(schema: dict[str, Any]) -> list[ToolCall]:
    """Tool calls to make after reading ``schema_summary`` output."""
    cols = {c["name"]: c for c in schema["columns"]}
    calls: list[ToolCall] = [("missingness_report", {}), ("constant_check", {})]
    if ID_COLUMN in cols:
        calls.append(("duplicate_check", {"column": ID_COLUMN}))
    for start, end in DATE_PAIRS:
        if start in cols and end in cols:
            calls.append(("date_logic_check", {"start_column": start, "end_column": end}))
    for c in schema["columns_with_range_rules"]:
        calls.append(("range_check", {"column": c}))
        calls.append(("unit_check", {"column": c}))
    if schema.get("has_batches"):
        for name, info in cols.items():
            is_text = info["dtype"] in ("object", "str", "string", "category")
            if (is_text and name not in (BATCH_COLUMN, ID_COLUMN)
                    and 1 < info["n_unique"] <= MAX_CATEGORICAL_LEVELS):
                calls.append(("drift_check", {"column": name}))
    return calls


def _sev(rate: float) -> Severity:
    if rate < 0.03:
        return Severity.LOW
    if rate < 0.10:
        return Severity.MEDIUM
    return Severity.HIGH


def report_from_results(results: list[tuple[str, dict[str, Any], dict[str, Any]]],
                        th: Thresholds = Thresholds()) -> AuditReport:
    """Apply fixed thresholds to ``(tool_name, args, parsed_output)`` triples."""
    issues: list[Issue] = []
    constant: set[str] = set()
    for name, _args, r in results:
        if name == "constant_check":
            for c in r["constant_columns"]:
                constant.add(c)
                issues.append(Issue(
                    column=c, issue_type=IssueType.CONSTANT_COLUMN, severity=Severity.MEDIUM,
                    evidence=f"Only one distinct value ({r['values'].get(c)}).",
                    suggested_fix="Check the extract logic for this field or drop it."))
        elif name == "missingness_report":
            by_batch = r.get("rate_by_batch") or {}
            for c, rate in r["overall_rate"].items():
                rates = [b.get(c, 0.0) for b in by_batch.values()]
                gap = (max(rates) - min(rates)) if len(rates) >= 2 else 0.0
                if rate > th.missing_rate or gap > th.missing_batch_gap:
                    issues.append(Issue(
                        column=c, issue_type=IssueType.MISSINGNESS, severity=_sev(max(rate, gap)),
                        evidence=f"{rate:.1%} missing overall, batch gap {gap:.1%}.",
                        suggested_fix="Trace the feed for the affected batch and backfill."))
        elif name == "duplicate_check" and r["n_duplicate_rows"] > 0:
            rate = r["n_duplicate_rows"] / max(r["n_rows"], 1)
            issues.append(Issue(
                column=r["column"], issue_type=IssueType.DUPLICATE_ID, severity=_sev(rate),
                evidence=f"{r['n_duplicate_rows']} rows reuse an existing id.",
                suggested_fix="Deduplicate on the id and confirm which record is authoritative."))
        elif name == "date_logic_check" and r["n_end_before_start"] > 0:
            issues.append(Issue(
                column=r["end_column"], issue_type=IssueType.DATE_LOGIC, severity=_sev(r["rate"]),
                evidence=f"{r['n_end_before_start']} rows end before they start.",
                suggested_fix="Check for swapped date fields at the source."))
        elif name == "range_check" and r["has_rule"] and r["n_unexplained"] > 0:
            rate = r["n_unexplained"] / max(r["n_checked"], 1)
            issues.append(Issue(
                column=r["column"], issue_type=IssueType.OUT_OF_RANGE, severity=_sev(rate),
                evidence=f"{r['n_unexplained']} values outside [{r['lo']}, {r['hi']}] "
                         f"that no unit factor explains, e.g. {r['example_violations'][:3]}.",
                suggested_fix="Null the impossible values and flag them for review."))
        elif name == "unit_check" and r["has_rule"] and r["rate"] > th.unit_rate:
            issues.append(Issue(
                column=r["column"], issue_type=IssueType.UNIT_MISMATCH, severity=_sev(r["rate"]),
                evidence=f"{r['rate']:.1%} of values look like {r['suspected_unit']} "
                         f"(factor {r['factor']}).",
                suggested_fix="Convert the affected rows to the documented unit."))
        elif (name == "drift_check" and r["kind"] == "categorical" and r["psi"] > th.psi
              and r["column"] not in constant):
            issues.append(Issue(
                column=r["column"], issue_type=IssueType.CATEGORY_DRIFT,
                severity=Severity.HIGH if r["psi"] > 0.25 else Severity.MEDIUM,
                evidence=f"PSI {r['psi']:.3f} between batches, top shifts {r['top_shifts']}.",
                suggested_fix="Confirm whether the coding scheme changed between loads."))
    n = len(issues)
    summary = ("No issues above the fixed thresholds." if n == 0 else
               f"{n} issue(s) above the fixed thresholds across "
               f"{len({i.column for i in issues})} column(s).")
    return AuditReport(issues=issues, summary=summary).deduplicated()


def run_baseline(df: pd.DataFrame, th: Thresholds = Thresholds()) -> AuditReport:
    tb = Toolbox(df)
    schema = json.loads(tb.schema_summary())
    results = [(name, args, json.loads(tb.call(name, args))) for name, args in plan_checks(schema)]
    return report_from_results(results, th)
