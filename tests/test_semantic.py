"""Semantic tier: exact ground truth, invisible to the fixed rules, visible to the new tools."""

import json
import re

import numpy as np
import pytest

from agentic_dq import tools
from agentic_dq.datasets import benchmark_suite
from agentic_dq.rules import run_baseline
from agentic_dq.schema import IssueType, Severity
from agentic_dq.semantic import (
    HGB_MMOL_FACTOR,
    IMPLAUSIBLE_MED,
    PLAUSIBLE_MEDS,
    make_clean_semantic,
    make_semantic_dataset,
    plant_semantic,
    semantic_suite,
)

AGE_IN_NOTE = re.compile(r"(\d+)(?:-year-old| y/o| yo|;)|age (\d+)")


def note_age(note: str) -> int:
    m = AGE_IN_NOTE.search(note)
    return int(m.group(1) or m.group(2))


@pytest.fixture(scope="module")
def clean():
    return make_clean_semantic(1000, seed=5)


def planted(issue, column, severity=Severity.MEDIUM):
    df = make_clean_semantic(1000, seed=5)
    n = plant_semantic(df, issue, column, severity, np.random.default_rng(1))
    return df, n


def test_structural_suite_is_unchanged():
    """The structural generator must plant exactly what it planted before the new tier."""
    # The committed offline results were produced from this same suite.
    committed = json.load(open("docs/results/offline_results.json"))
    truth = {r["dataset"]: sorted(map(tuple, r["truth"]))
             for r in committed["runs"]["rules_baseline"]}
    for d in benchmark_suite():
        assert sorted(d.truth_keys()) == truth[d.name]


def test_clean_semantic_table_is_consistent(clean):
    assert all(note_age(n) == int(a) for n, a in zip(clean["clinical_note"], clean["age"],
                                                       strict=True))
    for dx, med in zip(clean["dx_code"], clean["primary_med"], strict=True):
        assert med in PLAUSIBLE_MEDS[dx]
    assert set(clean.loc[clean["dx_code"] == "O80", "sex"]) == {"F"}
    assert set(clean.loc[clean["dx_code"] == "N40.0", "sex"]) == {"M"}
    expired = clean["discharge_disposition"] == "Expired"
    assert clean.loc[expired, "clinical_note"].str.contains("expired|died").all()
    means = clean.groupby("facility_id")["hemoglobin_g_dl"].mean()
    assert means.max() - means.min() < 0.6


def test_note_contradiction_age_is_exact():
    df, n = planted(IssueType.NOTE_CONTRADICTION, "age")
    mismatched = sum(note_age(t) != int(a) for t, a in zip(df["clinical_note"], df["age"],
                                                           strict=True))
    assert mismatched == n == 60
    assert df["age"].between(18, 100).all()


def test_disposition_contradiction_is_exact(clean):
    df, n = planted(IssueType.NOTE_CONTRADICTION, "discharge_disposition")
    assert (df["discharge_disposition"] != clean["discharge_disposition"]).sum() == n


def test_implausible_pairing_is_exact_and_visible_in_crosstab():
    df, n = planted(IssueType.IMPLAUSIBLE_PAIRING, "primary_med")
    bad = sum(m == IMPLAUSIBLE_MED[d] for d, m in zip(df["dx_code"], df["primary_med"],
                                                      strict=True))
    assert bad == n
    tab = tools.crosstab(df, "dx_code", "primary_med")
    assert any(IMPLAUSIBLE_MED[dx] in row for dx, row in tab.counts.items())


def test_mislabeled_sex_is_exact():
    df, n = planted(IssueType.MISLABELED_CATEGORY, "sex", Severity.HIGH)
    wrong = (((df["dx_code"] == "O80") & (df["sex"] == "M"))
             | ((df["dx_code"] == "N40.0") & (df["sex"] == "F"))).sum()
    assert wrong == n
    pool = df["dx_code"].isin(["O80", "N40.0"]).sum()
    assert n <= 0.35 * pool + 1


def test_hemoglobin_unit_error_stays_in_range_and_shows_by_facility(clean):
    df, n = planted(IssueType.UNIT_MISMATCH, "hemoglobin_g_dl", Severity.HIGH)
    assert tools.range_check(df, "hemoglobin_g_dl").n_violations == 0
    assert not tools.unit_check(df, "hemoglobin_g_dl").has_rule
    changed = ~np.isclose(df["hemoglobin_g_dl"], clean["hemoglobin_g_dl"])
    assert changed.sum() == n and df.loc[changed, "facility_id"].nunique() == 1
    assert np.allclose(df.loc[changed, "hemoglobin_g_dl"],
                       (clean.loc[changed, "hemoglobin_g_dl"] * HGB_MMOL_FACTOR).round(1))
    g = tools.group_summary(df, "hemoglobin_g_dl", "facility_id").groups
    means = sorted(s.mean for s in g.values())
    assert means[-1] - means[0] > 1.5


def test_rules_baseline_finds_no_semantic_issue():
    semantic = {t.value for t in (IssueType.NOTE_CONTRADICTION, IssueType.IMPLAUSIBLE_PAIRING,
                                  IssueType.MISLABELED_CATEGORY)}
    for d in semantic_suite(replicates=1, n_clean=0, n_rows=600):
        found = run_baseline(d.df).keys() & d.truth_keys()
        assert not found, (d.name, found)
        assert not {t for _, t in run_baseline(d.df).keys()} & semantic


def test_semantic_dataset_ground_truth_and_names():
    d = make_semantic_dataset("x", Severity.LOW, seed=3, n_rows=600)
    assert len(d.planted) == 3
    assert len({p.column for p in d.planted}) == 3
    suite = semantic_suite(replicates=1, n_clean=1, n_rows=400)
    assert [s.name for s in suite] == ["sem_low_00", "sem_medium_00", "sem_high_00",
                                       "sem_clean_00"]
    assert suite[-1].planted == []
