"""Output contract shared by every auditor.

All three agent implementations and the rules baseline must return an
:class:`AuditReport`. Scoring matches issues on ``(column, issue_type)``, so
those two fields are tightly constrained, while ``evidence`` and
``suggested_fix`` are free text for the human reader.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class IssueType(StrEnum):
    MISSINGNESS = "missingness"
    OUT_OF_RANGE = "out_of_range"
    DUPLICATE_ID = "duplicate_id"
    DATE_LOGIC = "date_logic"
    UNIT_MISMATCH = "unit_mismatch"
    CATEGORY_DRIFT = "category_drift"
    CONSTANT_COLUMN = "constant_column"
    # Semantic tier: issues that need cross-field reasoning or domain knowledge.
    NOTE_CONTRADICTION = "note_contradiction"
    IMPLAUSIBLE_PAIRING = "implausible_pairing"
    MISLABELED_CATEGORY = "mislabeled_category"


# The seven types of the original structural tier, in their original order. The structural
# generator draws from this list (not from IssueType), so adding types never changes it.
STRUCTURAL_TYPES = [IssueType.MISSINGNESS, IssueType.OUT_OF_RANGE, IssueType.DUPLICATE_ID,
                    IssueType.DATE_LOGIC, IssueType.UNIT_MISMATCH, IssueType.CATEGORY_DRIFT,
                    IssueType.CONSTANT_COLUMN]


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Issue(BaseModel):
    """One data-quality problem found in one column."""

    column: str = Field(description="Exact column name as it appears in the dataset.")
    issue_type: IssueType = Field(description="One of the fixed issue categories.")
    severity: Severity = Field(description="low, medium or high.")
    evidence: str = Field(description="Numbers from the tools that support the finding.")
    suggested_fix: str = Field(description="A concrete remediation step.")

    @field_validator("column")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("column must be non-empty")
        return v

    def key(self) -> tuple[str, str]:
        return (self.column, self.issue_type.value)


class AuditReport(BaseModel):
    """The full audit: a list of issues plus a short narrative summary."""

    issues: list[Issue] = Field(default_factory=list)
    summary: str = Field(description="Two or three sentences on overall data quality.")

    @field_validator("summary", mode="before")
    @classmethod
    def _flatten_summary(cls, v: object) -> object:
        """Accept a structured summary and flatten it to text.

        Real models often return the summary as an object of counts and notes.
        The summary is free text that is never scored, so rejecting the whole
        report over its shape would hide correct issue lists.
        """
        if isinstance(v, dict):
            return "; ".join(f"{k}: {val}" for k, val in v.items())
        if isinstance(v, list):
            return " ".join(str(x) for x in v)
        return v

    def keys(self) -> set[tuple[str, str]]:
        return {i.key() for i in self.issues}

    def deduplicated(self) -> AuditReport:
        """Keep the first issue for each (column, issue_type) pair."""
        seen: set[tuple[str, str]] = set()
        out: list[Issue] = []
        for issue in self.issues:
            if issue.key() not in seen:
                seen.add(issue.key())
                out.append(issue)
        return AuditReport(issues=out, summary=self.summary)
