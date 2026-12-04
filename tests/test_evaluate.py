import json

from agentic_dq.evaluate import (
    RunRecord,
    bootstrap_prf,
    check_gate,
    evaluate,
    prf,
    score_record,
    write_gate_baseline,
    write_outputs,
)


def rec(pred, truth, severity="low"):
    r = RunRecord("x", "d", severity, True, None, 0.0, 0, 0, 0, 0,
                  [list(p) for p in pred], [list(t) for t in truth])
    return score_record(r)


def test_scoring_matches_column_and_type():
    r = rec([("age", "missingness"), ("sex", "category_drift")],
            [("age", "missingness"), ("age", "out_of_range")])
    assert (r.tp, r.fp, r.fn) == (1, 1, 1)
    assert prf(1, 1, 1) == (0.5, 0.5, 0.5)
    assert prf(0, 0, 0) == (1.0, 1.0, 1.0)


def test_bootstrap_bounds():
    recs = [rec([("a", "missingness")], [("a", "missingness")]) for _ in range(5)]
    ci = bootstrap_prf(recs, n_boot=50)
    assert ci["f1"] == [1.0, 1.0]


def test_evaluate_baseline_writes_outputs_and_gate(tmp_path):
    result = evaluate(frameworks=["rules_baseline"], replicates=1, n_clean=1, n_rows=500,
                      n_boot=50)
    m = result["metrics"]["rules_baseline"]
    assert m["schema_valid_rate"] == 1.0
    assert m["clean_false_alarms_mean"] == 0.0
    paths = write_outputs(result, tmp_path)
    assert all(p.exists() for p in paths.values())
    gate = tmp_path / "gate.json"
    write_gate_baseline(result, gate)
    assert check_gate(result, gate) == []
    spec = json.loads(gate.read_text())
    spec["rules_baseline_f1"] = m["f1"] + 0.1
    gate.write_text(json.dumps(spec))
    assert any("regressed" in p for p in check_gate(result, gate))


def test_invalid_run_counts_against_schema_rate(monkeypatch):
    import agentic_dq.evaluate as ev

    def boom(*a, **k):
        raise ValueError("bad json")

    monkeypatch.setattr(ev, "run_auditor", boom)
    result = ev.evaluate(frameworks=["pydantic_ai"], replicates=1, n_clean=0, n_rows=400,
                         n_boot=20)
    m = result["metrics"]["pydantic_ai"]
    assert m["schema_valid_rate"] == 0.0
    assert m["recall"] == 0.0


def test_quota_refusal_stops_without_scoring_and_cache_resumes(monkeypatch, tmp_path):
    import agentic_dq.evaluate as ev

    real = ev.run_auditor
    calls = {"n": 0}

    def flaky(framework, df, mode="offline", model=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("RateLimitError: Rate limit reached on tokens per day (TPD)")
        return real("rules_baseline", df, mode="offline")

    monkeypatch.setattr(ev, "run_auditor", flaky)
    cache = tmp_path / "runs.jsonl"
    kw = dict(frameworks=["pydantic_ai"], replicates=1, n_clean=0, n_rows=400, n_boot=20,
              cache=cache)
    first = ev.evaluate(**kw)
    assert first["partial"] and "Rate limit" in first["stopped_reason"]
    assert len(first["runs"]["pydantic_ai"]) == 1        # quota failure is not scored
    assert len(cache.read_text().splitlines()) == 1

    second = ev.evaluate(**kw)                            # resumes, skips the cached run
    assert not second["partial"]
    assert len(second["runs"]["pydantic_ai"]) == 3
    assert calls["n"] == 4
    assert second["metrics"]["pydantic_ai"]["schema_valid_rate"] == 1.0


def test_pilot_subset_selects_named_datasets():
    from agentic_dq.evaluate import PILOT_DATASETS

    result = evaluate(frameworks=["rules_baseline"], datasets=PILOT_DATASETS, n_boot=20)
    assert result["suite"]["datasets"] == PILOT_DATASETS


def test_markdown_handles_no_finished_runs():
    from agentic_dq.evaluate import to_markdown

    result = {"mode": "groq", "model": "m", "partial": True, "complete_datasets": [],
              "suite": {"datasets": ["low_00"], "n_planted": 4, "seed": 7}, "metrics": {}}
    assert "No runs finished yet." in to_markdown(result)
