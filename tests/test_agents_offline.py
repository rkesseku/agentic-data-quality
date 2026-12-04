"""Every framework, run with its scripted offline model, returns a valid AuditReport that
matches the rules baseline (same tools, same policy)."""

import pytest

from agentic_dq.agents import run_auditor
from agentic_dq.schema import AuditReport


@pytest.mark.parametrize("framework", ["pydantic_ai", "crewai", "autogen"])
def test_offline_framework_matches_baseline(framework, high_dataset):
    run = run_auditor(framework, high_dataset.df, mode="offline")
    assert isinstance(run.report, AuditReport)
    base = run_auditor("rules_baseline", high_dataset.df)
    assert run.report.keys() == base.report.keys()
    assert high_dataset.truth_keys() <= run.report.keys()
    assert run.tool_calls == base.tool_calls
    assert run.llm_calls and run.llm_calls >= 2


def test_unknown_framework_and_mode(high_dataset):
    with pytest.raises(ValueError):
        run_auditor("langgraph", high_dataset.df)
    with pytest.raises(ValueError):
        run_auditor("rules_baseline", high_dataset.df, mode="cloud")


def test_groq_mode_without_key_fails_cleanly(monkeypatch, high_dataset):
    import agentic_dq.agents.base as base

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        base.groq_key()
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        run_auditor("pydantic_ai", high_dataset.df, mode="groq")


def test_groq_clients_construct_without_network(monkeypatch):
    """Real-mode wiring: each framework builds its Groq client from the env key (no call)."""
    from agentic_dq.agents import autogen_agent, crewai_agent, pydantic_ai_agent

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_not_a_real_key")
    monkeypatch.setenv("ADQ_MODEL", "openai/gpt-oss-120b")
    assert "gpt-oss-120b" in pydantic_ai_agent.make_model("groq", None).model_name
    profiler_llm, _ = crewai_agent.make_llms("groq", None)
    assert profiler_llm.model == "groq/openai/gpt-oss-120b"
    analyst, _ = autogen_agent.make_clients("groq", None)
    assert analyst.model_info["function_calling"] is True
