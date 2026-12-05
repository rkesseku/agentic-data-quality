"""AutoGen AgentChat implementation: analyst + critic in a RoundRobinGroupChat.

The analyst holds the tools and drafts the report. The critic has no tools. It
checks the draft against the evidence the analyst quoted, fixes or drops
unsupported findings, restates the JSON and says APPROVED, which ends the chat.
The final JSON is validated into an :class:`AuditReport` here, so a malformed
reply counts as a schema failure.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pandas as pd
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core import FunctionCall
from autogen_core.models import (
    AssistantMessage,
    CreateResult,
    FunctionExecutionResultMessage,
    ModelInfo,
    RequestUsage,
)
from autogen_core.tools import FunctionTool
from autogen_ext.models.replay import ReplayChatCompletionClient

from ..schema import AuditReport, IssueType
from ..tools import TOOL_DESCRIPTIONS, Toolbox
from . import scripted
from .base import (
    CLIENT_TIMEOUT_S,
    GROQ_MAX_RETRIES,
    REPORT_FORMAT,
    SYSTEM_PROMPT,
    AgentRun,
    endpoint,
    extract_json,
    groq_model_name,
    parse_report,
)

ALLOWED_TYPES = ", ".join(t.value for t in IssueType)
CRITIC_PROMPT = f"""You review a data-quality report written by an analyst.
Check every issue against the tool evidence the analyst quoted. Drop issues the evidence does
not support, correct issue_type names to the allowed set ({ALLOWED_TYPES}) and keep exact
column names. {REPORT_FORMAT} Write the corrected JSON, then the word APPROVED on its own line."""


class ScriptedReplayClient(ReplayChatCompletionClient):
    """Offline client built on AutoGen's replay client.

    Instead of replaying a fixed list, it derives each reply from the conversation it is
    given (tool results for the analyst, the analyst's draft for the critic), which keeps
    the run deterministic while still exercising real tool execution.
    """

    def __init__(self, role: str) -> None:
        info = ModelInfo(vision=False, function_calling=True, json_output=True,
                         family="unknown", structured_output=True)
        super().__init__(chat_completions=[], model_info=info)
        self.role = role
        self.n_calls = 0

    async def create(self, messages, *args: Any, **kwargs: Any) -> CreateResult:  # type: ignore[override]
        self.n_calls += 1
        if self.role == "critic":
            draft = None
            for m in messages:
                content = getattr(m, "content", None)
                if isinstance(content, str) and '"issues"' in content:
                    draft = content
            report = parse_report(draft) if draft else AuditReport(summary="No draft received.")
            text = json.dumps(report.model_dump(mode="json")) + "\nAPPROVED"
            return CreateResult(finish_reason="stop", content=text,
                                usage=RequestUsage(prompt_tokens=0, completion_tokens=0),
                                cached=False)
        calls: dict[str, FunctionCall] = {}
        obs: list[scripted.Observation] = []
        for m in messages:
            if isinstance(m, AssistantMessage) and isinstance(m.content, list):
                for fc in m.content:
                    calls[fc.id] = fc
            elif isinstance(m, FunctionExecutionResultMessage):
                for res in m.content:
                    fc = calls.get(res.call_id)
                    name = fc.name if fc else getattr(res, "name", "")
                    args = json.loads(fc.arguments) if fc and fc.arguments else {}
                    obs.append((name, args, res.content))
        action = scripted.next_action(obs)
        if isinstance(action, AuditReport):
            return CreateResult(finish_reason="stop",
                                content=json.dumps(action.model_dump(mode="json")),
                                usage=RequestUsage(prompt_tokens=0, completion_tokens=0),
                                cached=False)
        content = [FunctionCall(id=f"call_{self.n_calls}_{i}", name=n, arguments=json.dumps(a))
                   for i, (n, a) in enumerate(action)]
        return CreateResult(finish_reason="function_calls", content=content,
                            usage=RequestUsage(prompt_tokens=0, completion_tokens=0),
                            cached=False)


def make_tools(tb: Toolbox) -> list[FunctionTool]:
    def schema_summary() -> str:
        return tb.schema_summary()

    def missingness_report() -> str:
        return tb.missingness_report()

    def range_check(column: str) -> str:
        return tb.range_check(column)

    def unit_check(column: str) -> str:
        return tb.unit_check(column)

    def duplicate_check(column: str = "encounter_id") -> str:
        return tb.duplicate_check(column)

    def date_logic_check(start_column: str = "admit_date",
                         end_column: str = "discharge_date") -> str:
        return tb.date_logic_check(start_column, end_column)

    def drift_check(column: str) -> str:
        return tb.drift_check(column)

    def constant_check() -> str:
        return tb.constant_check()

    def sample_rows(columns: str = "", n: int = 20) -> str:
        return tb.sample_rows(columns, n)

    def crosstab(row_column: str, col_column: str) -> str:
        return tb.crosstab(row_column, col_column)

    def group_summary(column: str, by: str) -> str:
        return tb.group_summary(column, by)

    fns = [schema_summary, missingness_report, range_check, unit_check, duplicate_check,
           date_logic_check, drift_check, constant_check, sample_rows, crosstab, group_summary]
    return [FunctionTool(f, description=TOOL_DESCRIPTIONS[f.__name__], name=f.__name__)
            for f in fns]


def make_clients(mode: str, model: str | None):
    if mode == "offline":
        return ScriptedReplayClient("analyst"), ScriptedReplayClient("critic")
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    info = ModelInfo(vision=False, function_calling=True, json_output=True, family="unknown",
                     structured_output=True)

    base_url, key = endpoint()

    def client():
        return OpenAIChatCompletionClient(model=groq_model_name(model), base_url=base_url,
                                          api_key=key, model_info=info, temperature=0.0,
                                          max_retries=GROQ_MAX_RETRIES, timeout=CLIENT_TIMEOUT_S)

    return client(), client()


async def _run(df: pd.DataFrame, mode: str, model: str | None) -> tuple[TaskResult, Toolbox,
                                                                        list[Any]]:
    tb = Toolbox(df)
    analyst_client, critic_client = make_clients(mode, model)
    analyst = AssistantAgent(
        "analyst", model_client=analyst_client, tools=make_tools(tb),
        system_message=SYSTEM_PROMPT + "\n" + REPORT_FORMAT,
        reflect_on_tool_use=True, max_tool_iterations=30,
    )
    critic = AssistantAgent("critic", model_client=critic_client, system_message=CRITIC_PROMPT)
    termination = TextMentionTermination("APPROVED", sources=["critic"]) | MaxMessageTermination(30)
    team = RoundRobinGroupChat([analyst, critic], termination_condition=termination)
    try:
        result = await team.run(task="Audit this dataset and return the report as JSON.")
    finally:
        for c in (analyst_client, critic_client):
            await c.close()
    return result, tb, [analyst_client, critic_client]


def final_text(result: TaskResult) -> str:
    """The critic's last JSON reply, falling back to the analyst's last JSON draft."""
    texts = [m for m in result.messages if isinstance(m, TextMessage) and "{" in m.content]
    for source in ("critic", "analyst"):
        for m in reversed(texts):
            if m.source == source:
                try:
                    extract_json(m.content)
                    return m.content
                except ValueError:
                    continue
    raise ValueError("no JSON report in the AutoGen conversation")


def audit(df: pd.DataFrame, mode: str = "offline", model: str | None = None) -> AgentRun:
    result, tb, clients = asyncio.run(_run(df, mode, model))
    report = parse_report(final_text(result))
    if mode == "offline":
        calls, tin, tout = sum(c.n_calls for c in clients), None, None
    else:
        usages = [m.models_usage for m in result.messages if m.models_usage is not None]
        calls = len(usages)
        tin = sum(u.prompt_tokens for u in usages)
        tout = sum(u.completion_tokens for u in usages)
    return AgentRun(report=report.deduplicated(), llm_calls=calls, input_tokens=tin,
                    output_tokens=tout, tool_calls=len(tb.calls),
                    extra={"stop_reason": result.stop_reason})
