"""CrewAI implementation: a profiler agent with the tools and a reviewer agent without them,
run as a sequential crew.

The reviewer's final answer is validated into an :class:`AuditReport` here. CrewAI's
``output_pydantic`` is not used on purpose, because it can silently spend an extra LLM call
repairing bad JSON, which would hide schema failures from the evaluation.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

for _var, _val in (("CREWAI_DISABLE_TELEMETRY", "true"), ("OTEL_SDK_DISABLED", "true"),
                   ("CREWAI_TRACING_ENABLED", "false")):
    os.environ.setdefault(_var, _val)

import pandas as pd  # noqa: E402
from crewai import LLM, Agent, BaseLLM, Crew, Process, Task  # noqa: E402
from crewai.tools import BaseTool  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from ..schema import AuditReport, IssueType  # noqa: E402
from ..tools import TOOL_DESCRIPTIONS, Toolbox  # noqa: E402
from . import scripted  # noqa: E402
from .base import (  # noqa: E402
    CLIENT_TIMEOUT_S,
    GROQ_MAX_RETRIES,
    REPORT_FORMAT,
    SYSTEM_PROMPT,
    AgentRun,
    endpoint,
    groq_model_name,
    parse_report,
)

PROFILER_ROLE = "Data profiler"
REVIEWER_ROLE = "Quality reviewer"


# ---------------------------------------------------------------- tools
class NoArgs(BaseModel):
    # Groq rejects a tool schema with no properties, so no-argument tools get one
    # optional field that is dropped before the tool runs.
    note: str = Field(default="", description="Optional. Leave empty.")


class ColumnArgs(BaseModel):
    column: str = Field(description="Exact column name, or all.")


class IdArgs(BaseModel):
    column: str = Field(default="encounter_id", description="Identifier column.")


class DateArgs(BaseModel):
    start_column: str = Field(default="admit_date")
    end_column: str = Field(default="discharge_date")


class SampleArgs(BaseModel):
    columns: str = Field(default="", description="Comma-separated column names.")
    n: int = Field(default=20, description="Number of rows, at most 30.")


class CrosstabArgs(BaseModel):
    row_column: str = Field(description="First categorical column.")
    col_column: str = Field(description="Second categorical column.")


class GroupArgs(BaseModel):
    column: str = Field(description="Numeric column.")
    by: str = Field(description="Grouping column.")


ARG_SCHEMAS: dict[str, type[BaseModel]] = {
    "schema_summary": NoArgs, "missingness_report": NoArgs, "constant_check": NoArgs,
    "range_check": ColumnArgs, "unit_check": ColumnArgs, "drift_check": ColumnArgs,
    "duplicate_check": IdArgs, "date_logic_check": DateArgs, "sample_rows": SampleArgs,
    "crosstab": CrosstabArgs, "group_summary": GroupArgs,
}


class ToolboxTool(BaseTool):
    """Wraps one Toolbox method as a CrewAI tool."""

    toolbox: Any = Field(exclude=True)

    def _run(self, **kwargs: Any) -> str:
        kwargs.pop("note", None)
        return self.toolbox.call(self.name, kwargs)


def make_tools(tb: Toolbox) -> list[BaseTool]:
    return [ToolboxTool(name=n, description=TOOL_DESCRIPTIONS[n], args_schema=ARG_SCHEMAS[n],
                        toolbox=tb) for n in TOOL_DESCRIPTIONS]


# ---------------------------------------------------------------- offline LLM
_ACTION = re.compile(r"Action:\s*(\w+)\s*\nAction Input:\s*(\{.*?\})\s*\nObservation:\s*(\{.*\})")


class ScriptedCrewLLM(BaseLLM):
    """Offline LLM speaking CrewAI's ReAct text protocol.

    It reads the Action / Observation pairs CrewAI has appended to the conversation, asks
    for the next tool, and finishes with ``Final Answer: <json>``.
    """

    def __init__(self) -> None:
        super().__init__(model="scripted-crew", temperature=0.0)
        self.n_calls = 0

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 128_000

    def call(self, messages: Any, tools: Any = None, callbacks: Any = None,
             available_functions: Any = None, **kwargs: Any) -> str:
        self.n_calls += 1
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        text = "\n".join(str(m.get("content", "")) for m in messages)
        system = next((str(m["content"]) for m in messages if m.get("role") == "system"), text)
        if REVIEWER_ROLE in system.split("\n")[0] or f"You are {REVIEWER_ROLE}" in system:
            drafts = re.findall(r'\{"issues".*\}', text)
            report = (AuditReport.model_validate_json(drafts[-1]) if drafts
                      else AuditReport(summary="No draft received."))
            return ("Thought: I checked the draft against its evidence.\nFinal Answer: "
                    + json.dumps(report.model_dump(mode="json")))
        obs: list[scripted.Observation] = []
        for name, args, out in _ACTION.findall(text):
            if name in TOOL_DESCRIPTIONS:
                try:
                    obs.append((name, json.loads(args), out))
                except json.JSONDecodeError:
                    continue
        action = scripted.next_action(obs)
        if isinstance(action, AuditReport):
            return ("Thought: I now know the final answer\nFinal Answer: "
                    + json.dumps(action.model_dump(mode="json")))
        name, args = action[0]  # ReAct runs one tool per step
        return f"Thought: I should run {name}.\nAction: {name}\nAction Input: {json.dumps(args)}"


# ---------------------------------------------------------------- crew
def make_llms(mode: str, model: str | None):
    if mode == "offline":
        return ScriptedCrewLLM(), ScriptedCrewLLM()
    name = f"groq/{groq_model_name(model)}"
    base_url, key = endpoint()
    return tuple(LLM(model=name, api_key=key, base_url=base_url, temperature=0.0,
                     num_retries=GROQ_MAX_RETRIES, timeout=CLIENT_TIMEOUT_S) for _ in range(2))


def build_crew(tb: Toolbox, mode: str, model: str | None) -> tuple[Crew, list[Any]]:
    profiler_llm, reviewer_llm = make_llms(mode, model)
    profiler = Agent(role=PROFILER_ROLE, goal="Find every data-quality issue the tools can prove.",
                     backstory=SYSTEM_PROMPT, tools=make_tools(tb), llm=profiler_llm,
                     max_iter=40, allow_delegation=False, verbose=False)
    reviewer = Agent(role=REVIEWER_ROLE,
                     goal="Return a corrected report that only keeps supported issues.",
                     backstory="You review data-quality findings and keep only those backed by "
                               "the quoted evidence. Allowed issue_type values: "
                               + ", ".join(t.value for t in IssueType) + ".",
                     tools=[], llm=reviewer_llm, max_iter=5, allow_delegation=False,
                     verbose=False)
    profile = Task(description="Audit the dataset with the tools. " + REPORT_FORMAT,
                   expected_output="A JSON audit report draft.", agent=profiler)
    review = Task(description="Review the draft report from the profiler. Drop unsupported "
                              "issues and fix issue types. " + REPORT_FORMAT,
                  expected_output="The final JSON audit report and nothing else.",
                  agent=reviewer, context=[profile])
    crew = Crew(agents=[profiler, reviewer], tasks=[profile, review],
                process=Process.sequential, verbose=False)
    return crew, [profiler_llm, reviewer_llm]


def audit(df: pd.DataFrame, mode: str = "offline", model: str | None = None) -> AgentRun:
    tb = Toolbox(df)
    crew, llms = build_crew(tb, mode, model)
    out = crew.kickoff()
    report = parse_report(out.raw)
    if mode == "offline":
        calls, tin, tout = sum(llm.n_calls for llm in llms), None, None
    else:
        u = out.token_usage
        calls, tin, tout = u.successful_requests, u.prompt_tokens, u.completion_tokens
    return AgentRun(report=report.deduplicated(), llm_calls=calls, input_tokens=tin,
                    output_tokens=tout, tool_calls=len(tb.calls))
