"""Each tool must recover planted issues exactly."""

import numpy as np
import pytest

from agentic_dq import tools
from agentic_dq.datasets import _plant, make_clean
from agentic_dq.schema import IssueType, Severity


@pytest.fixture
def clean():
    return tools.prepare(make_clean(1000, seed=3))


def planted(issue, column, severity=Severity.MEDIUM, seed=0):
    df = make_clean(1000, seed=3)
    n = _plant(df, issue, column, severity, np.random.default_rng(seed))
    return tools.prepare(df), n


def test_clean_table_has_no_violations(clean):
    assert tools.duplicate_check(clean).n_duplicate_rows == 0
    assert tools.date_logic_check(clean).n_end_before_start == 0
    assert tools.constant_check(clean).constant_columns == []
    for col in ("age", "los_days", "glucose_mg_dl", "creatinine_mg_dl", "weight_kg"):
        assert tools.range_check(clean, col).n_violations == 0
    for col in ("glucose_mg_dl", "creatinine_mg_dl", "weight_kg"):
        assert tools.unit_check(clean, col).rate < 0.005
    for col in ("sex", "payer", "dx_code", "facility_id"):
        assert tools.drift_check(clean, col).psi < 0.1


def test_duplicates_exact():
    df, n = planted(IssueType.DUPLICATE_ID, "encounter_id")
    r = tools.duplicate_check(df)
    assert r.n_duplicate_rows == n == 60
    assert r.n_ids_repeated == n


def test_date_logic_exact():
    df, n = planted(IssueType.DATE_LOGIC, "discharge_date")
    assert tools.date_logic_check(df).n_end_before_start == n


@pytest.mark.parametrize("col", ["age", "los_days", "glucose_mg_dl", "weight_kg", "charges_usd"])
def test_out_of_range_exact_and_unexplained(col):
    df, n = planted(IssueType.OUT_OF_RANGE, col)
    r = tools.range_check(df, col)
    assert r.n_violations == n
    assert r.n_unexplained == n


@pytest.mark.parametrize("col", ["glucose_mg_dl", "creatinine_mg_dl", "weight_kg"])
def test_unit_mismatch_detected_and_explains_range_hits(col):
    df, n = planted(IssueType.UNIT_MISMATCH, col)
    u = tools.unit_check(df, col)
    assert u.n_consistent_with_factor <= n
    assert u.rate > 0.02
    assert tools.range_check(df, col).n_unexplained == 0


def test_missingness_spike_lands_in_batch_b():
    df, n = planted(IssueType.MISSINGNESS, "age", Severity.HIGH)
    m = tools.missingness_report(df)
    assert m.overall_rate["age"] == pytest.approx(n / 1000)
    assert m.rate_by_batch["A"]["age"] == 0
    assert m.rate_by_batch["B"]["age"] == pytest.approx(n / 500)


def test_constant_column():
    df, _ = planted(IssueType.CONSTANT_COLUMN, "facility_id")
    assert tools.constant_check(df).constant_columns == ["facility_id"]


def test_category_drift_psi():
    df, _ = planted(IssueType.CATEGORY_DRIFT, "dx_code", Severity.HIGH)
    r = tools.drift_check(df, "dx_code")
    assert r.kind == "categorical"
    assert r.psi > 0.25
    assert "U07.1" in r.top_shifts


def test_toolbox_json_and_bad_args(clean):
    tb = tools.Toolbox(clean)
    assert '"n_rows":1000' in tb.call("schema_summary")
    assert "error" in tb.call("range_check", {"bogus": 1})
    assert "error" in tb.call("no_such_tool")
    assert tb.calls[0][0] == "schema_summary"


def test_no_rule_column(clean):
    assert tools.range_check(clean, "sex").has_rule is False
    assert tools.unit_check(clean, "age").has_rule is False
