"""PydanticAI implementation: one Agent with typed tools and ``output_type=AuditReport``.

PydanticAI validates the final answer against the schema itself and asks the
model to retry when validation fails, so a schema-invalid run here means the
model failed validation on every retry.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

import pandas as pd  # noqa: E402
from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ..schema import AuditReport
from ..tools import TOOL_DESCRIPTIONS, Toolbox
from . import scripted
from .base import (
    CLIENT_TIMEOUT_S,
    GROQ_MAX_RETRIES,
    SYSTEM_PROMPT,
    AgentRun,
    endpoint,
    groq_model_name,
)


# Tools take the Toolbox through RunContext.deps, so one agent can audit any frame.
def schema_summary(ctx: RunContext[Toolbox]) -> str:
    """Columns, dtypes, missing counts, unique counts and examples. Call first."""
    return ctx.deps.schema_summary()


def missingness_report(ctx: RunContext[Toolbox]) -> str:
    """Share of missing values per column, overall and per batch."""
    return ctx.deps.missingness_report()


def range_check(ctx: RunContext[Toolbox], column: str) -> str:
    """Values outside the plausible range for a numeric column, and how many a unit mix-up
    would explain."""
    return ctx.deps.range_check(column)


def unit_check(ctx: RunContext[Toolbox], column: str) -> str:
    """Share of values consistent with a known unit confusion such as mmol/L vs mg/dL."""
    return ctx.deps.unit_check(column)


def duplicate_check(ctx: RunContext[Toolbox], column: str = "encounter_id") -> str:
    """Repeated identifiers in an id column."""
    return ctx.deps.duplicate_check(column)


def date_logic_check(ctx: RunContext[Toolbox], start_column: str = "admit_date",
                     end_column: str = "discharge_date") -> str:
    """Rows where the end date is before the start date."""
    return ctx.deps.date_logic_check(start_column, end_column)


def drift_check(ctx: RunContext[Toolbox], column: str) -> str:
    """Distribution shift between the first and last batch (PSI, plus KS for numeric)."""
    return ctx.deps.drift_check(column)


def constant_check(ctx: RunContext[Toolbox]) -> str:
    """Columns that hold a single value."""
    return ctx.deps.constant_check()


def sample_rows(ctx: RunContext[Toolbox], columns: str = "", n: int = 20) -> str:
    """Read a fixed sample of raw rows (at most 30). columns is a comma-separated list."""
    return ctx.deps.sample_rows(columns, n)


def crosstab(ctx: RunContext[Toolbox], row_column: str, col_column: str) -> str:
    """Counts of each combination of two categorical columns."""
    return ctx.deps.crosstab(row_column, col_column)


def group_summary(ctx: RunContext[Toolbox], column: str, by: str) -> str:
    """Mean and 10th/50th/90th percentiles of a numeric column within each level of by."""
    return ctx.deps.group_summary(column, by)


TOOLS = [schema_summary, missingness_report, range_check, unit_check, duplicate_check,
         date_logic_check, drift_check, constant_check, sample_rows, crosstab, group_summary]


def scripted_model() -> FunctionModel:
    """Offline model: reads tool returns from the message history and replies with the next
    tool calls, or with a call to the output tool carrying the final report."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls: dict[str, ToolCallPart] = {}
        obs: list[scripted.Observation] = []
        for m in messages:
            for part in m.parts:
                if isinstance(m, ModelResponse) and isinstance(part, ToolCallPart):
                    calls[part.tool_call_id] = part
                elif isinstance(m, ModelRequest) and isinstance(part, ToolReturnPart):
                    call = calls.get(part.tool_call_id)
                    args = call.args_as_dict() if call else {}
                    obs.append((part.tool_name, args, str(part.content)))
        action = scripted.next_action(obs)
        if isinstance(action, AuditReport):
            out_tool = info.output_tools[0].name
            return ModelResponse(parts=[ToolCallPart(out_tool, action.model_dump(mode="json"))])
        return ModelResponse(parts=[ToolCallPart(name, args) for name, args in action])

    return FunctionModel(respond, model_name="scripted")


def build_agent(model) -> Agent[Toolbox, AuditReport]:
    # Tool descriptions come from the shared TOOL_DESCRIPTIONS so all frameworks see the same
    # text (the docstrings above are for readers of this file).
    return Agent(
        model,
        deps_type=Toolbox,
        output_type=AuditReport,
        instructions=SYSTEM_PROMPT,
        tools=[Tool(t, takes_ctx=True, description=TOOL_DESCRIPTIONS[t.__name__])
               for t in TOOLS],
        retries=3,
        model_settings={"temperature": 0.0},
    )


def make_model(mode: str, model: str | None):
    if mode == "offline":
        return scripted_model()
    from groq import AsyncGroq
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.providers.groq import GroqProvider

    base_url, key = endpoint()
    # The Groq SDK appends /openai/v1/... itself, so it gets the proxy root.
    client = AsyncGroq(api_key=key, base_url=base_url.removesuffix("/openai/v1"),
                       max_retries=GROQ_MAX_RETRIES, timeout=CLIENT_TIMEOUT_S)
    return GroqModel(groq_model_name(model), provider=GroqProvider(groq_client=client))


def audit(df: pd.DataFrame, mode: str = "offline", model: str | None = None) -> AgentRun:
    tb = Toolbox(df)
    agent = build_agent(make_model(mode, model))
    result = agent.run_sync("Audit this dataset and return the AuditReport.", deps=tb)
    # usage() is a method in PydanticAI 1.x and a property in 2.x.
    is_prop = isinstance(getattr(type(result), "usage", None), property)
    usage = result.usage if is_prop else result.usage()
    report = AuditReport.model_validate(json.loads(result.output.model_dump_json()))
    return AgentRun(
        report=report.deduplicated(),
        llm_calls=usage.requests,
        input_tokens=usage.input_tokens if mode != "offline" else None,
        output_tokens=usage.output_tokens if mode != "offline" else None,
        tool_calls=len(tb.calls),
    )
