"""Auditor registry. Framework modules are imported lazily because each is heavy."""

from __future__ import annotations

import importlib
import json

import pandas as pd

from ..rules import plan_checks, run_baseline
from ..tools import Toolbox
from .base import AgentRun

AUDITORS = {
    "rules_baseline": None,
    "pydantic_ai": "agentic_dq.agents.pydantic_ai_agent",
    "crewai": "agentic_dq.agents.crewai_agent",
    "autogen": "agentic_dq.agents.autogen_agent",
}


def run_auditor(name: str, df: pd.DataFrame, mode: str = "offline",
                model: str | None = None) -> AgentRun:
    """Audit ``df`` with one framework. ``mode`` is ``offline`` or ``groq``."""
    if name not in AUDITORS:
        raise ValueError(f"unknown framework {name!r}; choose from {sorted(AUDITORS)}")
    if mode not in ("offline", "groq"):
        raise ValueError("mode must be 'offline' or 'groq'")
    if name == "rules_baseline":
        report = run_baseline(df)
        n_tools = 1 + len(plan_checks(json.loads(Toolbox(df).schema_summary())))
        return AgentRun(report=report, llm_calls=0, input_tokens=0, output_tokens=0,
                        tool_calls=n_tools)
    module = importlib.import_module(AUDITORS[name])
    return module.audit(df, mode=mode, model=model)


__all__ = ["AUDITORS", "AgentRun", "run_auditor"]
