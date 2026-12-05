"""Deterministic profiling and check tools.

These are the only way any auditor (rules baseline or LLM agent) looks at the
data. Each tool returns a typed Pydantic result, and :class:`Toolbox` exposes
them as plain functions with JSON-friendly arguments so the three agent
frameworks can register exactly the same callables.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy import stats

from .domain import BATCH_COLUMN, ID_COLUMN, RANGE_RULES

PSI_EPS = 1e-4


# ---------------------------------------------------------------- results
class ColumnInfo(BaseModel):
    name: str
    dtype: str
    n_missing: int
    n_unique: int
    examples: list[str]


class SchemaSummary(BaseModel):
    n_rows: int
    n_columns: int
    has_batches: bool
    batches: list[str]
    columns: list[ColumnInfo]
    columns_with_range_rules: list[str]


class MissingnessResult(BaseModel):
    overall_rate: dict[str, float]
    rate_by_batch: dict[str, dict[str, float]]


class RangeResult(BaseModel):
    column: str
    has_rule: bool
    lo: float | None = None
    hi: float | None = None
    unit: str | None = None
    n_checked: int = 0
    n_violations: int = 0
    violation_rate: float = 0.0
    n_explained_by_unit_factor: int = 0
    n_unexplained: int = 0
    example_violations: list[float] = []


class UnitResult(BaseModel):
    column: str
    has_rule: bool
    median: float | None = None
    suspected_unit: str | None = None
    factor: float | None = None
    n_consistent_with_factor: int = 0
    rate: float = 0.0


class DuplicateResult(BaseModel):
    column: str
    n_rows: int
    n_duplicate_rows: int
    n_ids_repeated: int
    example_ids: list[str]


class DateLogicResult(BaseModel):
    start_column: str
    end_column: str
    n_checked: int
    n_end_before_start: int
    rate: float
    n_unparseable: int


class DriftResult(BaseModel):
    column: str
    kind: str  # "categorical" or "numeric"
    psi: float
    ks_statistic: float | None = None
    ks_pvalue: float | None = None
    top_shifts: dict[str, list[float]] = {}  # level -> [share in A, share in B]


class ConstantResult(BaseModel):
    constant_columns: list[str]
    values: dict[str, str]


class SampleResult(BaseModel):
    columns: list[str]
    n_rows_total: int
    rows: list[dict[str, str]]


class CrosstabResult(BaseModel):
    row_column: str
    col_column: str
    # row level -> {column level: count}; only non-zero cells, most frequent levels first.
    counts: dict[str, dict[str, int]]
    n_row_levels: int
    n_col_levels: int
    truncated: bool


class GroupStats(BaseModel):
    n: int
    mean: float | None
    p10: float | None
    median: float | None
    p90: float | None


class GroupSummaryResult(BaseModel):
    column: str
    by: str
    groups: dict[str, GroupStats]


# ---------------------------------------------------------------- helpers
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date columns so every tool sees the same types."""
    out = df.copy()
    for col in out.columns:
        if col.endswith("_date") and not pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = pd.to_datetime(out[col], errors="coerce")
    return out


def psi(a: pd.Series, b: pd.Series) -> tuple[float, dict[str, list[float]]]:
    """Population stability index between two categorical samples."""
    pa = a.astype(str).value_counts(normalize=True)
    pb = b.astype(str).value_counts(normalize=True)
    levels = sorted(set(pa.index) | set(pb.index))
    p = np.array([max(pa.get(x, 0.0), PSI_EPS) for x in levels])
    q = np.array([max(pb.get(x, 0.0), PSI_EPS) for x in levels])
    terms = (q - p) * np.log(q / p)
    order = np.argsort(-np.abs(terms))[:3]
    shifts = {levels[i]: [round(float(pa.get(levels[i], 0.0)), 4),
                          round(float(pb.get(levels[i], 0.0)), 4)] for i in order}
    return float(terms.sum()), shifts


def numeric_psi(a: pd.Series, b: pd.Series, bins: int = 10) -> float:
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    if len(a) < bins or len(b) < bins:
        return 0.0
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(a, edges)[0] / len(a)
    q = np.histogram(b, edges)[0] / len(b)
    p, q = np.maximum(p, PSI_EPS), np.maximum(q, PSI_EPS)
    return float(((q - p) * np.log(q / p)).sum())


# ---------------------------------------------------------------- tools
def schema_summary(df: pd.DataFrame) -> SchemaSummary:
    cols = []
    for c in df.columns:
        s = df[c]
        ex = [str(v)[:40] for v in s.dropna().unique()[:3]]
        cols.append(ColumnInfo(name=c, dtype=str(s.dtype), n_missing=int(s.isna().sum()),
                               n_unique=int(s.nunique(dropna=True)), examples=ex))
    batches = sorted(df[BATCH_COLUMN].dropna().astype(str).unique()) if BATCH_COLUMN in df else []
    return SchemaSummary(n_rows=len(df), n_columns=df.shape[1], has_batches=len(batches) >= 2,
                         batches=batches, columns=cols,
                         columns_with_range_rules=[c for c in RANGE_RULES if c in df.columns])


def missingness_report(df: pd.DataFrame) -> MissingnessResult:
    overall = {c: round(float(df[c].isna().mean()), 4) for c in df.columns}
    by_batch: dict[str, dict[str, float]] = {}
    if BATCH_COLUMN in df:
        for b, g in df.groupby(BATCH_COLUMN):
            by_batch[str(b)] = {c: round(float(g[c].isna().mean()), 4) for c in df.columns}
    return MissingnessResult(overall_rate=overall, rate_by_batch=by_batch)


def range_check(df: pd.DataFrame, column: str) -> RangeResult:
    rule = RANGE_RULES.get(column)
    if rule is None or column not in df:
        return RangeResult(column=column, has_rule=False)
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    bad = s[(s < rule.lo) | (s > rule.hi)]
    explained = 0
    for v in bad:
        if any(v > 0 and rule.lo <= v / f <= rule.hi for f in rule.unit_factors):
            explained += 1
    return RangeResult(
        column=column, has_rule=True, lo=rule.lo, hi=rule.hi, unit=rule.unit, n_checked=len(s),
        n_violations=len(bad), violation_rate=round(len(bad) / max(len(s), 1), 4),
        n_explained_by_unit_factor=explained, n_unexplained=len(bad) - explained,
        example_violations=[float(x) for x in bad.unique()[:5]],
    )


def unit_check(df: pd.DataFrame, column: str, tolerance: float = 1.35) -> UnitResult:
    """Count values whose ratio to the column median matches a known unit factor."""
    rule = RANGE_RULES.get(column)
    if rule is None or not rule.unit_factors or column not in df:
        return UnitResult(column=column, has_rule=False)
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    s = s[s > 0]
    if s.empty:
        return UnitResult(column=column, has_rule=True)
    med = float(s.median())
    best = UnitResult(column=column, has_rule=True, median=round(med, 3))
    for f, label in zip(rule.unit_factors, rule.unit_labels, strict=True):
        ratio = s / med
        n = int(((ratio >= f / tolerance) & (ratio <= f * tolerance)).sum())
        if n >= best.n_consistent_with_factor:
            best = UnitResult(column=column, has_rule=True, median=round(med, 3),
                              suspected_unit=label, factor=round(f, 5),
                              n_consistent_with_factor=n, rate=round(n / len(s), 4))
    return best


def duplicate_check(df: pd.DataFrame, column: str = ID_COLUMN) -> DuplicateResult:
    if column not in df:
        return DuplicateResult(column=column, n_rows=len(df), n_duplicate_rows=0,
                               n_ids_repeated=0, example_ids=[])
    dup = df[column].duplicated(keep="first")
    repeated = df.loc[dup, column].astype(str).unique()
    return DuplicateResult(column=column, n_rows=len(df), n_duplicate_rows=int(dup.sum()),
                           n_ids_repeated=len(repeated), example_ids=list(repeated[:5]))


def date_logic_check(df: pd.DataFrame, start_column: str = "admit_date",
                     end_column: str = "discharge_date") -> DateLogicResult:
    if start_column not in df or end_column not in df:
        return DateLogicResult(start_column=start_column, end_column=end_column, n_checked=0,
                               n_end_before_start=0, rate=0.0, n_unparseable=0)
    a = pd.to_datetime(df[start_column], errors="coerce")
    b = pd.to_datetime(df[end_column], errors="coerce")
    ok = a.notna() & b.notna()
    n_bad = int((b[ok] < a[ok]).sum())
    return DateLogicResult(start_column=start_column, end_column=end_column,
                           n_checked=int(ok.sum()), n_end_before_start=n_bad,
                           rate=round(n_bad / max(int(ok.sum()), 1), 4),
                           n_unparseable=int((~ok).sum()))


def drift_check(df: pd.DataFrame, column: str, batch_column: str = BATCH_COLUMN) -> DriftResult:
    if batch_column not in df or column not in df:
        return DriftResult(column=column, kind="unavailable", psi=0.0)
    batches = sorted(df[batch_column].dropna().astype(str).unique())
    if len(batches) < 2:
        return DriftResult(column=column, kind="unavailable", psi=0.0)
    a = df.loc[df[batch_column].astype(str) == batches[0], column]
    b = df.loc[df[batch_column].astype(str) == batches[-1], column]
    if pd.api.types.is_numeric_dtype(df[column]):
        ks = stats.ks_2samp(a.dropna(), b.dropna()) if a.notna().any() and b.notna().any() else None
        return DriftResult(column=column, kind="numeric", psi=round(numeric_psi(a, b), 4),
                           ks_statistic=round(float(ks.statistic), 4) if ks else None,
                           ks_pvalue=float(ks.pvalue) if ks else None)
    value, shifts = psi(a.dropna(), b.dropna())
    return DriftResult(column=column, kind="categorical", psi=round(value, 4), top_shifts=shifts)


def constant_check(df: pd.DataFrame) -> ConstantResult:
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    vals = {c: str(df[c].dropna().iloc[0]) if df[c].notna().any() else "<all missing>"
            for c in const}
    return ConstantResult(constant_columns=const, values=vals)


MAX_SAMPLE_ROWS = 30
MAX_CROSSTAB_LEVELS = 25
SAMPLE_SEED = 0


def _cell(v: Any) -> str:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return str(v)


def sample_rows(df: pd.DataFrame, columns: list[str], n: int = 20) -> SampleResult:
    """A fixed pseudo-random sample of rows (the same rows on every call)."""
    cols = [c for c in columns if c in df.columns] or list(df.columns)
    n = max(1, min(int(n), MAX_SAMPLE_ROWS, len(df)))
    idx = np.sort(np.random.default_rng(SAMPLE_SEED).permutation(len(df))[:n])
    rows = [{c: _cell(v) for c, v in r.items()}
            for r in df.iloc[idx][cols].to_dict(orient="records")]
    return SampleResult(columns=cols, n_rows_total=len(df), rows=rows)


def crosstab(df: pd.DataFrame, row_column: str, col_column: str) -> CrosstabResult:
    """Co-occurrence counts of two categorical columns (most frequent levels)."""
    if row_column not in df or col_column not in df:
        return CrosstabResult(row_column=row_column, col_column=col_column, counts={},
                              n_row_levels=0, n_col_levels=0, truncated=False)
    a = df[row_column].astype(str)
    b = df[col_column].astype(str)
    ra = a.value_counts().index[:MAX_CROSSTAB_LEVELS]
    rb = b.value_counts().index[:MAX_CROSSTAB_LEVELS]
    tab = pd.crosstab(a, b)
    counts = {str(r): {str(c): int(tab.at[r, c]) for c in rb if tab.at[r, c] > 0} for r in ra}
    return CrosstabResult(row_column=row_column, col_column=col_column, counts=counts,
                          n_row_levels=int(a.nunique()), n_col_levels=int(b.nunique()),
                          truncated=bool(a.nunique() > len(ra) or b.nunique() > len(rb)))


def group_summary(df: pd.DataFrame, column: str, by: str) -> GroupSummaryResult:
    """Mean and percentiles of a numeric column within each level of a grouping column."""
    groups: dict[str, GroupStats] = {}
    if column in df and by in df:
        x = pd.to_numeric(df[column], errors="coerce")
        g = df[by].astype(str)
        for level in g.value_counts().index[:MAX_CROSSTAB_LEVELS]:
            v = x[g == level].dropna()
            if v.empty:
                groups[str(level)] = GroupStats(n=0, mean=None, p10=None, median=None, p90=None)
                continue
            q = v.quantile([0.1, 0.5, 0.9])
            groups[str(level)] = GroupStats(n=len(v), mean=round(float(v.mean()), 3),
                                            p10=round(float(q[0.1]), 3),
                                            median=round(float(q[0.5]), 3),
                                            p90=round(float(q[0.9]), 3))
    return GroupSummaryResult(column=column, by=by, groups=dict(sorted(groups.items())))


# ---------------------------------------------------------------- toolbox
TOOL_DESCRIPTIONS = {
    "schema_summary": "Columns, dtypes, missing counts, unique counts and examples. Call first.",
    "missingness_report": "Share of missing values per column, overall and per batch.",
    "range_check": "Values outside the plausible range for a numeric column, and how many of "
                   "them a unit mix-up would explain. Argument: column, or 'all' for every "
                   "column with a range rule.",
    "unit_check": "Share of values consistent with a known unit confusion (e.g. mmol/L vs "
                  "mg/dL). Argument: column, or 'all'.",
    "duplicate_check": "Repeated identifiers. Argument: column (default encounter_id).",
    "date_logic_check": "Rows where the end date is before the start date. Arguments: "
                        "start_column, end_column.",
    "drift_check": "Distribution shift between the first and last batch (PSI, and KS for "
                   "numeric columns). Argument: column, or 'all' for every categorical column.",
    "constant_check": "Columns that hold a single value.",
    "sample_rows": "Read a fixed sample of raw rows (at most 30), for example to compare a "
                   "free-text note with coded fields. Arguments: columns (comma-separated "
                   "names), n.",
    "crosstab": "Counts of each combination of two categorical columns, to spot pairs of "
                "values that should not occur together. Arguments: row_column, col_column.",
    "group_summary": "Mean and 10th/50th/90th percentiles of a numeric column within each "
                     "level of a grouping column such as facility_id. Arguments: column, by.",
}


class Toolbox:
    """Binds the tools to one dataframe and counts calls.

    Methods take only JSON-friendly arguments and return JSON strings, which is
    the lowest common denominator across PydanticAI, CrewAI and AutoGen.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = prepare(df)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _log(self, name: str, **kwargs: Any) -> None:
        self.calls.append((name, kwargs))

    def schema_summary(self) -> str:
        self._log("schema_summary")
        return schema_summary(self.df).model_dump_json()

    def missingness_report(self) -> str:
        self._log("missingness_report")
        return missingness_report(self.df).model_dump_json()

    def _ranged(self) -> list[str]:
        return [c for c in RANGE_RULES if c in self.df.columns]

    def _categorical(self) -> list[str]:
        return [c for c in self.df.columns
                if c not in (BATCH_COLUMN, ID_COLUMN)
                and not pd.api.types.is_numeric_dtype(self.df[c])
                and not pd.api.types.is_datetime64_any_dtype(self.df[c])
                and 1 < self.df[c].nunique() <= 50]

    def _many(self, fn: Any, column: str, all_columns: list[str]) -> str:
        if str(column).strip().lower() == "all":
            return "[" + ",".join(fn(self.df, c).model_dump_json() for c in all_columns) + "]"
        return fn(self.df, column).model_dump_json()

    def range_check(self, column: str) -> str:
        self._log("range_check", column=column)
        return self._many(range_check, column, self._ranged())

    def unit_check(self, column: str) -> str:
        self._log("unit_check", column=column)
        return self._many(unit_check, column,
                          [c for c in self._ranged() if RANGE_RULES[c].unit_factors])

    def duplicate_check(self, column: str = ID_COLUMN) -> str:
        self._log("duplicate_check", column=column)
        return duplicate_check(self.df, column).model_dump_json()

    def date_logic_check(self, start_column: str = "admit_date",
                         end_column: str = "discharge_date") -> str:
        self._log("date_logic_check", start_column=start_column, end_column=end_column)
        return date_logic_check(self.df, start_column, end_column).model_dump_json()

    def drift_check(self, column: str) -> str:
        self._log("drift_check", column=column)
        return self._many(drift_check, column, self._categorical())

    def constant_check(self) -> str:
        self._log("constant_check")
        return constant_check(self.df).model_dump_json()

    def sample_rows(self, columns: str | list[str] = "", n: int = 20) -> str:
        self._log("sample_rows", columns=columns, n=n)
        cols = columns if isinstance(columns, list) else [
            c.strip() for c in str(columns).split(",") if c.strip()]
        return sample_rows(self.df, cols, n).model_dump_json()

    def crosstab(self, row_column: str, col_column: str) -> str:
        self._log("crosstab", row_column=row_column, col_column=col_column)
        return crosstab(self.df, row_column, col_column).model_dump_json()

    def group_summary(self, column: str, by: str) -> str:
        self._log("group_summary", column=column, by=by)
        return group_summary(self.df, column, by).model_dump_json()

    def call(self, name: str, args: dict[str, Any] | None = None) -> str:
        if name not in TOOL_DESCRIPTIONS:
            return json.dumps({"error": f"unknown tool {name}"})
        try:
            return getattr(self, name)(**(args or {}))
        except (TypeError, ValueError) as exc:  # bad arguments from a model
            return json.dumps({"error": str(exc)})
