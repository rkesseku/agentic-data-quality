"""Domain knowledge for the encounter-style tables: plausible ranges and units.

The range rules are deliberately wide. They encode values that are impossible
(negative age, a glucose of zero), not values that are merely unusual. The
``unit_factors`` list the common unit confusions for a column, for example
glucose recorded in mmol/L instead of mg/dL (divide by 18).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RangeRule:
    lo: float
    hi: float
    unit: str
    # Multiplicative factors f such that a value recorded in the wrong unit
    # equals the true value times f (for example kg -> lb is 2.2046).
    unit_factors: tuple[float, ...] = field(default_factory=tuple)
    unit_labels: tuple[str, ...] = field(default_factory=tuple)


RANGE_RULES: dict[str, RangeRule] = {
    "age": RangeRule(0, 110, "years"),
    "los_days": RangeRule(0, 365, "days"),
    "glucose_mg_dl": RangeRule(20, 1000, "mg/dL", (1 / 18.0,), ("mmol/L",)),
    "creatinine_mg_dl": RangeRule(0.1, 20, "mg/dL", (88.4,), ("umol/L",)),
    "weight_kg": RangeRule(20, 300, "kg", (2.2046,), ("lb",)),
    "charges_usd": RangeRule(0, 2_000_000, "USD"),
    # Only present in semantic-tier tables. No unit factor: g/dL and mmol/L values overlap.
    "hemoglobin_g_dl": RangeRule(3, 25, "g/dL"),
}

ID_COLUMN = "encounter_id"
BATCH_COLUMN = "batch"
DATE_PAIRS: list[tuple[str, str]] = [("admit_date", "discharge_date")]
CATEGORICAL_COLUMNS = ["sex", "payer", "dx_code", "facility_id"]
NUMERIC_COLUMNS = list(RANGE_RULES)
