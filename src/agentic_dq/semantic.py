"""Semantic tier: planted issues that fixed threshold rules cannot see.

The structural tier (``datasets.py``) plants problems that a range, rate or
distribution check exposes. The issues planted here keep every value valid on its
own. They only show up when a reader compares fields with each other, reads the
free-text note or knows some clinical facts:

* ``note_contradiction``: the clinical note states an age or discharge
  disposition that differs from the coded field (scored on the coded column).
* ``implausible_pairing``: the primary treatment makes no clinical sense for the
  diagnosis, for example alteplase for a GI bleed (scored on ``primary_med``).
* ``mislabeled_category``: sex coded as male on an obstetric delivery or as
  female on benign prostatic hyperplasia (scored on ``sex``).
* ``unit_mismatch``: one facility sends hemoglobin in mmol/L. Every value stays
  inside the plausible g/dL range, so no range or unit-ratio rule fires
  (scored on ``hemoglobin_g_dl``).

Each semantic table extends a structural clean table from :func:`make_clean`
with four extra columns, and the structural generator itself is untouched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .datasets import ROW_FRACTION, Dataset, PlantedIssue, make_clean
from .schema import IssueType, Severity

DX_DESC = {
    "I50.9": "heart failure", "J18.9": "pneumonia", "E11.9": "type 2 diabetes",
    "N17.9": "acute kidney injury", "I21.4": "NSTEMI", "J44.1": "COPD exacerbation",
    "A41.9": "sepsis", "K92.2": "GI bleed", "S72.0": "hip fracture", "I63.9": "ischemic stroke",
    "O80": "term vaginal delivery", "N40.0": "benign prostatic hyperplasia",
}
# Plausible primary inpatient treatments per diagnosis.
PLAUSIBLE_MEDS = {
    "I50.9": ["furosemide", "carvedilol"], "J18.9": ["ceftriaxone", "azithromycin"],
    "E11.9": ["insulin glargine", "metformin"], "N17.9": ["IV normal saline"],
    "I21.4": ["heparin", "aspirin"], "J44.1": ["prednisone", "albuterol"],
    "A41.9": ["piperacillin-tazobactam", "vancomycin"], "K92.2": ["pantoprazole"],
    "S72.0": ["enoxaparin", "oxycodone"], "I63.9": ["alteplase", "aspirin"],
    "O80": ["oxytocin"], "N40.0": ["tamsulosin"],
}
# A treatment that is clearly wrong (or dangerous) as the primary therapy for each diagnosis.
IMPLAUSIBLE_MED = {
    "I50.9": "oxytocin", "J18.9": "tamsulosin", "E11.9": "alteplase", "N17.9": "oxytocin",
    "I21.4": "tamsulosin", "J44.1": "oxytocin", "A41.9": "tamsulosin", "K92.2": "alteplase",
    "S72.0": "oxytocin", "I63.9": "tamsulosin", "O80": "alteplase", "N40.0": "oxytocin",
}
DISPOSITIONS = ["Home", "Home health", "SNF", "Expired"]
DISPOSITION_P = [0.62, 0.18, 0.17, 0.03]
HGB_MMOL_FACTOR = 0.6206  # g/dL -> mmol/L

SEMANTIC_TYPES = [IssueType.NOTE_CONTRADICTION, IssueType.IMPLAUSIBLE_PAIRING,
                  IssueType.MISLABELED_CATEGORY, IssueType.UNIT_MISMATCH]
SEMANTIC_COLUMNS = {
    IssueType.NOTE_CONTRADICTION: ["age", "discharge_disposition"],
    IssueType.IMPLAUSIBLE_PAIRING: ["primary_med"],
    IssueType.MISLABELED_CATEGORY: ["sex"],
    IssueType.UNIT_MISMATCH: ["hemoglobin_g_dl"],
}
# Share of the eligible pool a plant may use at most, so a contradiction stays a minority.
MAX_POOL_SHARE = 0.35

_OPENERS = ["{age}-year-old patient admitted with {dx}.", "Pt is a {age} y/o admitted for {dx}.",
            "Admitted with {dx}; age {age}.", "{age} yo presenting with {dx}."]
_COURSE = ["Started on {med}.", "Treated with {med}.", "Managed with {med}, tolerated well.",
           "{med} given, course uncomplicated."]
_DISPO = {
    "Home": ["Discharged home.", "Discharged to home in stable condition.", "Went home."],
    "Home health": ["Discharged home with home health.", "Home with HH services arranged."],
    "SNF": ["Discharged to SNF for rehab.", "Transferred to skilled nursing facility."],
    "Expired": ["Patient expired on hospital day {los}.", "Pt died during admission."],
}


def _note(rng: np.random.Generator, age: int, dx: str, med: str, dispo: str, los: int) -> str:
    parts = [rng.choice(_OPENERS).format(age=age, dx=DX_DESC[dx]),
             rng.choice(_COURSE).format(med=med),
             rng.choice(_DISPO[dispo]).format(los=los)]
    text = " ".join(parts)
    return text[0].upper() + text[1:]


def make_clean_semantic(n_rows: int = 1200, seed: int = 0) -> pd.DataFrame:
    """A structural clean table plus diagnosis-consistent semantic columns and a note."""
    df = make_clean(n_rows, seed)
    rng = np.random.default_rng(seed + 50_000)
    n = len(df)
    # Sex-specific diagnoses: about 7% obstetric deliveries and 6% BPH.
    u = rng.random(n)
    ob = u < 0.07
    bph = (u >= 0.07) & (u < 0.13)
    df.loc[ob, "dx_code"] = "O80"
    df.loc[ob, "sex"] = "F"
    df.loc[ob, "age"] = rng.integers(18, 43, ob.sum()).astype(float)
    df.loc[bph, "dx_code"] = "N40.0"
    df.loc[bph, "sex"] = "M"
    df.loc[bph, "age"] = np.maximum(df.loc[bph, "age"], 50)
    df["primary_med"] = [str(rng.choice(PLAUSIBLE_MEDS[d])) for d in df["dx_code"]]
    df["discharge_disposition"] = rng.choice(DISPOSITIONS, n, p=DISPOSITION_P)
    df.loc[ob | bph, "discharge_disposition"] = "Home"
    female = (df["sex"] == "F").to_numpy()
    hgb = np.where(female, rng.normal(12.6, 1.4, n), rng.normal(14.1, 1.5, n))
    df["hemoglobin_g_dl"] = np.clip(hgb, 6.0, 19.0).round(1)
    df["clinical_note"] = [
        _note(rng, int(a), d, m, s, int(los))
        for a, d, m, s, los in zip(df["age"], df["dx_code"], df["primary_med"],
                                   df["discharge_disposition"], df["los_days"], strict=True)
    ]
    return df


def _k(severity: Severity, n: int, pool: int) -> int:
    k = max(1, int(round(ROW_FRACTION[severity] * n)))
    return int(min(k, max(1, int(MAX_POOL_SHARE * pool))))


def plant_semantic(df: pd.DataFrame, issue: IssueType, column: str, severity: Severity,
                   rng: np.random.Generator) -> int:
    """Mutate ``df`` in place and return how many rows were touched."""
    n = len(df)
    if issue is IssueType.NOTE_CONTRADICTION and column == "age":
        rows = rng.choice(df.index, size=_k(severity, n, n), replace=False)
        shift = rng.integers(20, 36, len(rows)) * rng.choice([-1, 1], len(rows))
        new = df.loc[rows, "age"].to_numpy() + shift
        # Reflect shifts that leave 18..100 so the coded age stays valid and still differs.
        new = np.where((new < 18) | (new > 100), df.loc[rows, "age"].to_numpy() - shift, new)
        df.loc[rows, "age"] = new.astype(float)
        return len(rows)
    if issue is IssueType.NOTE_CONTRADICTION and column == "discharge_disposition":
        rows = rng.choice(df.index, size=_k(severity, n, n), replace=False)
        for r in rows:
            cur = df.at[r, column]
            df.at[r, column] = str(rng.choice([d for d in DISPOSITIONS[:3] if d != cur]))
        return len(rows)
    if issue is IssueType.IMPLAUSIBLE_PAIRING:
        rows = rng.choice(df.index, size=_k(severity, n, n), replace=False)
        df.loc[rows, column] = [IMPLAUSIBLE_MED[d] for d in df.loc[rows, "dx_code"]]
        return len(rows)
    if issue is IssueType.MISLABELED_CATEGORY:
        pool = df.index[df["dx_code"].isin(["O80", "N40.0"])]
        rows = rng.choice(pool, size=_k(severity, n, len(pool)), replace=False)
        df.loc[rows, column] = np.where(df.loc[rows, "dx_code"] == "O80", "M", "F")
        return len(rows)
    if issue is IssueType.UNIT_MISMATCH:
        facility = str(rng.choice(sorted(df["facility_id"].unique())))
        pool = df.index[df["facility_id"] == facility]
        rows = rng.choice(pool, size=_k(severity, n, len(pool)), replace=False)
        df.loc[rows, column] = (df.loc[rows, column] * HGB_MMOL_FACTOR).round(1)
        return len(rows)
    raise ValueError((issue, column))


def make_semantic_dataset(name: str, severity: Severity | None, seed: int, n_rows: int = 1200,
                          n_issues: int = 3) -> Dataset:
    """One semantic-tier table. ``severity=None`` gives a clean control."""
    rng = np.random.default_rng(seed + 60_000)
    df = make_clean_semantic(n_rows, seed)
    planted: list[PlantedIssue] = []
    if severity is not None:
        idx = rng.choice(len(SEMANTIC_TYPES), size=min(n_issues, len(SEMANTIC_TYPES)),
                         replace=False)
        for issue in (SEMANTIC_TYPES[i] for i in sorted(idx)):
            column = str(rng.choice(SEMANTIC_COLUMNS[issue]))
            touched = plant_semantic(df, issue, column, severity, rng)
            planted.append(PlantedIssue(column, issue.value, severity.value, int(touched)))
    return Dataset(name=name, severity=severity.value if severity else "none", seed=seed,
                   df=df, planted=planted)


def semantic_suite(seed: int = 7, replicates: int = 4, n_clean: int = 3,
                   n_rows: int = 1200) -> list[Dataset]:
    """Severities x replicates semantic tables plus clean controls (names prefixed ``sem_``)."""
    out: list[Dataset] = []
    s = seed + 500
    for sev in (Severity.LOW, Severity.MEDIUM, Severity.HIGH):
        for r in range(replicates):
            s += 1
            out.append(make_semantic_dataset(f"sem_{sev.value}_{r:02d}", sev, s, n_rows))
    for r in range(n_clean):
        s += 1
        out.append(make_semantic_dataset(f"sem_clean_{r:02d}", None, s, n_rows))
    return out
