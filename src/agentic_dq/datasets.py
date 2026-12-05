"""Synthetic encounter tables with planted data-quality issues.

Every dataset is generated from a seed, and each planted issue records its
column, type and the number of rows it touched, so the ground truth used for
scoring is exact. A dataset has two batches (``A`` then ``B``) so that drift
between loads can be planted and detected.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .domain import BATCH_COLUMN, ID_COLUMN, RANGE_RULES
from .schema import STRUCTURAL_TYPES, IssueType, Severity

# Fraction of rows affected by a planted issue, by severity.
ROW_FRACTION = {Severity.LOW: 0.02, Severity.MEDIUM: 0.06, Severity.HIGH: 0.15}
# Fraction of batch-B rows recoded when category drift is planted.
DRIFT_FRACTION = {Severity.LOW: 0.04, Severity.MEDIUM: 0.10, Severity.HIGH: 0.25}

# Which columns each issue type may be planted in.
ELIGIBLE: dict[IssueType, list[str]] = {
    IssueType.MISSINGNESS: ["age", "glucose_mg_dl", "creatinine_mg_dl", "weight_kg", "payer",
                            "charges_usd"],
    IssueType.OUT_OF_RANGE: ["age", "los_days", "glucose_mg_dl", "creatinine_mg_dl", "weight_kg",
                             "charges_usd"],
    IssueType.UNIT_MISMATCH: ["glucose_mg_dl", "creatinine_mg_dl", "weight_kg"],
    IssueType.DUPLICATE_ID: [ID_COLUMN],
    IssueType.DATE_LOGIC: ["discharge_date"],
    IssueType.CATEGORY_DRIFT: ["payer", "dx_code", "sex"],
    IssueType.CONSTANT_COLUMN: ["facility_id", "payer"],
}

DX_CODES = ["I50.9", "J18.9", "E11.9", "N17.9", "I21.4", "J44.1", "A41.9", "K92.2", "S72.0",
            "I63.9"]
DX_WEIGHTS = [0.16, 0.14, 0.13, 0.09, 0.08, 0.1, 0.1, 0.06, 0.07, 0.07]
PAYERS = ["Medicare", "Medicaid", "Commercial", "SelfPay"]
PAYER_WEIGHTS = [0.48, 0.2, 0.26, 0.06]
FACILITIES = ["FAC01", "FAC02", "FAC03", "FAC04", "FAC05"]

# Values that no unit conversion can explain, used for out-of-range plants.
IMPOSSIBLE = {
    "age": [-1, -5, 150, 212, 999],
    "los_days": [-1, -3, 400, 999],
    "glucose_mg_dl": [0, -1, -99],
    "creatinine_mg_dl": [0, -1, -0.5],
    "weight_kg": [0, -1, 999],
    "charges_usd": [-1, -250, -10000],
}
# Recode targets for category drift (new or rare level appearing in batch B).
DRIFT_TARGET = {"payer": "SelfPay", "dx_code": "U07.1", "sex": "U"}


@dataclass
class PlantedIssue:
    column: str
    issue_type: str
    severity: str
    n_rows: int

    def key(self) -> tuple[str, str]:
        return (self.column, self.issue_type)


@dataclass
class Dataset:
    name: str
    severity: str  # "none" for clean datasets
    seed: int
    df: pd.DataFrame
    planted: list[PlantedIssue] = field(default_factory=list)

    def truth_keys(self) -> set[tuple[str, str]]:
        return {p.key() for p in self.planted}


def make_clean(n_rows: int = 1200, seed: int = 0) -> pd.DataFrame:
    """A plausible encounter table with only natural, in-spec variation."""
    rng = np.random.default_rng(seed)
    n = n_rows
    admit = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    los = np.minimum(rng.geometric(0.22, n), 60).astype(int)
    discharge = admit + pd.to_timedelta(los, unit="D")
    age = np.clip(rng.normal(66, 15, n).round(), 18, 100).astype(int)
    weight = np.clip(rng.normal(80, 14, n), 40, 150).round(1)
    glucose = np.clip(rng.normal(125, 35, n), 50, 400).round(0)
    creat = np.clip(np.exp(rng.normal(0.0, 0.35, n)), 0.3, 6.0).round(2)
    charges = np.round(np.exp(rng.normal(8.6, 0.5, n)) * los, 2)

    df = pd.DataFrame(
        {
            ID_COLUMN: [f"E{i:06d}" for i in range(1, n + 1)],
            "patient_id": [f"P{x:05d}" for x in rng.integers(1, int(n * 0.7), n)],
            BATCH_COLUMN: np.where(np.arange(n) < n // 2, "A", "B"),
            "facility_id": rng.choice(FACILITIES, n),
            "admit_date": admit,
            "discharge_date": discharge,
            "los_days": los,
            "age": age.astype(float),
            "sex": rng.choice(["F", "M"], n, p=[0.53, 0.47]),
            "payer": rng.choice(PAYERS, n, p=PAYER_WEIGHTS),
            "dx_code": rng.choice(DX_CODES, n, p=DX_WEIGHTS),
            "glucose_mg_dl": glucose,
            "creatinine_mg_dl": creat,
            "weight_kg": weight,
            "charges_usd": charges,
        }
    )
    # Natural, below-threshold missingness in lab and vitals columns.
    for col, rate in (("glucose_mg_dl", 0.02), ("creatinine_mg_dl", 0.02), ("weight_kg", 0.01)):
        mask = rng.random(n) < rate
        df.loc[mask, col] = np.nan
    return df


def _plant(df: pd.DataFrame, issue: IssueType, column: str, severity: Severity,
           rng: np.random.Generator) -> int:
    """Mutate ``df`` in place and return how many rows were touched."""
    n = len(df)
    k = max(1, int(round(ROW_FRACTION[severity] * n)))
    if issue is IssueType.MISSINGNESS:
        # A feed problem: the spike is concentrated in batch B.
        b_idx = df.index[(df[BATCH_COLUMN] == "B") & df[column].notna()]
        rows = rng.choice(b_idx, size=min(k, len(b_idx)), replace=False)
        df.loc[rows, column] = np.nan
        return len(rows)
    if issue is IssueType.OUT_OF_RANGE:
        idx = df.index[df[column].notna()]
        rows = rng.choice(idx, size=k, replace=False)
        df.loc[rows, column] = rng.choice(IMPOSSIBLE[column], size=k)
        return k
    if issue is IssueType.UNIT_MISMATCH:
        idx = df.index[df[column].notna()]
        rows = rng.choice(idx, size=k, replace=False)
        factor = RANGE_RULES[column].unit_factors[0]
        df.loc[rows, column] = (df.loc[rows, column] * factor).round(2)
        return k
    if issue is IssueType.DUPLICATE_ID:
        perm = rng.permutation(n)
        targets, sources = perm[:k], perm[k:2 * k]
        df.iloc[targets, df.columns.get_loc(column)] = df.iloc[sources][column].to_numpy()
        return k
    if issue is IssueType.DATE_LOGIC:
        rows = rng.choice(df.index, size=k, replace=False)
        a = df.loc[rows, "admit_date"].copy()
        df.loc[rows, "admit_date"] = df.loc[rows, "discharge_date"] + pd.Timedelta(days=1)
        df.loc[rows, "discharge_date"] = a
        return k
    if issue is IssueType.CATEGORY_DRIFT:
        target = DRIFT_TARGET[column]
        b_idx = df.index[(df[BATCH_COLUMN] == "B") & (df[column] != target)]
        m = max(1, int(round(DRIFT_FRACTION[severity] * (df[BATCH_COLUMN] == "B").sum())))
        rows = rng.choice(b_idx, size=m, replace=False)
        df.loc[rows, column] = target
        return m
    if issue is IssueType.CONSTANT_COLUMN:
        df[column] = df[column].iloc[0]
        return n
    raise ValueError(issue)


def make_dataset(name: str, severity: Severity | None, seed: int, n_rows: int = 1200,
                 n_issues: int = 4) -> Dataset:
    """Generate one dataset. ``severity=None`` gives a clean control."""
    rng = np.random.default_rng(seed + 10_000)
    df = make_clean(n_rows, seed)
    planted: list[PlantedIssue] = []
    if severity is not None:
        types = list(STRUCTURAL_TYPES)
        chosen = [types[i] for i in rng.choice(len(types), size=n_issues, replace=False)]
        used: set[str] = set()
        for issue in chosen:
            options = [c for c in ELIGIBLE[issue] if c not in used]
            if not options:
                continue
            column = str(rng.choice(options))
            used.add(column)
            touched = _plant(df, issue, column, severity, rng)
            planted.append(PlantedIssue(column, issue.value, severity.value, int(touched)))
    return Dataset(name=name, severity=severity.value if severity else "none", seed=seed,
                   df=df, planted=planted)


def benchmark_suite(seed: int = 7, replicates: int = 4, n_clean: int = 3,
                    n_rows: int = 1200) -> list[Dataset]:
    """The evaluation suite: severities x replicates dirty datasets plus clean controls."""
    out: list[Dataset] = []
    s = seed
    for sev in (Severity.LOW, Severity.MEDIUM, Severity.HIGH):
        for r in range(replicates):
            s += 1
            out.append(make_dataset(f"{sev.value}_{r:02d}", sev, s, n_rows))
    for r in range(n_clean):
        s += 1
        out.append(make_dataset(f"clean_{r:02d}", None, s, n_rows))
    return out


def write_suite(datasets: list[Dataset], out_dir: str | Path) -> Path:
    """Write each dataset as CSV plus one ground_truth.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    truth = {}
    for d in datasets:
        d.df.to_csv(out / f"{d.name}.csv", index=False, date_format="%Y-%m-%d")
        truth[d.name] = {"severity": d.severity, "seed": d.seed,
                         "planted": [asdict(p) for p in d.planted]}
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    return out
