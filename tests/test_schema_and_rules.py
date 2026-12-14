import pytest
from pydantic import ValidationError

from agentic_dq.agents.base import extract_json, parse_report
from agentic_dq.rules import run_baseline
from agentic_dq.schema import AuditReport, Issue, IssueType, Severity


def issue(col="age", typ="missingness"):
    return Issue(column=col, issue_type=typ, severity="low", evidence="e", suggested_fix="f")


def test_issue_type_must_be_allowed():
    with pytest.raises(ValidationError):
        issue(typ="outlier")
    with pytest.raises(ValidationError):
        Issue(column=" ", issue_type="missingness", severity="low", evidence="", suggested_fix="")


def test_dedup_keeps_first():
    r = AuditReport(issues=[issue(), issue(), issue("sex", "category_drift")], summary="s")
    d = r.deduplicated()
    assert len(d.issues) == 2
    assert d.keys() == {("age", "missingness"), ("sex", "category_drift")}


def test_parse_report_from_fenced_text():
    body = AuditReport(issues=[issue()], summary="ok").model_dump_json()
    text = f"Here you go\n```json\n{body}\n```\nAPPROVED"
    assert parse_report(text).issues[0].issue_type is IssueType.MISSINGNESS
    with pytest.raises(ValueError):
        extract_json("no json here")
    with pytest.raises(ValidationError):
        parse_report('{"issues": [{"column": "age"}], "summary": "x"}')


def test_baseline_clean_and_dirty(suite, high_dataset):
    clean = [d for d in suite if d.severity == "none"][0]
    assert run_baseline(clean.df).issues == []
    report = run_baseline(high_dataset.df)
    assert high_dataset.truth_keys() <= report.keys()
    assert all(i.severity in Severity for i in report.issues)


def test_structured_summary_is_flattened_to_text():
    r = AuditReport(issues=[], summary={"total_issues": 2, "note": "two gaps"})
    assert r.summary == "total_issues: 2; note: two gaps"
    assert AuditReport(issues=[], summary=["a", "b"]).summary == "a b"
    with pytest.raises(ValidationError):
        AuditReport(issues=[], summary=3)
