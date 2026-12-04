# Evaluation (offline mode)

Model: scripted (offline). Suite: 15 datasets, 48 planted issues, seed 7.

| Framework | Precision | Recall | F1 (95% CI) | Schema-valid | Clean false alarms (mean) | Median latency (s) | LLM calls (mean) | Tool calls (mean) |
|---|---|---|---|---|---|---|---|---|
| rules_baseline | 1.000 | 0.958 | 0.979 (0.945 to 1.000) | 1.00 | 0.0 | 0.021 | 0.0 | 20.33 |
| pydantic_ai | 1.000 | 0.958 | 0.979 (0.945 to 1.000) | 1.00 | 0.0 | 0.055 | 3.0 | 20.33 |
| crewai | 1.000 | 0.958 | 0.979 (0.945 to 1.000) | 1.00 | 0.0 | 0.085 | 22.33 | 20.33 |
| autogen | 1.000 | 0.958 | 0.979 (0.945 to 1.000) | 1.00 | 0.0 | 0.077 | 4.0 | 20.33 |

Recall by issue type

| Framework | category_drift | constant_column | date_logic | duplicate_id | missingness | out_of_range | unit_mismatch |
|---|---|---|---|---|---|---|---|
| rules_baseline | 1.00 | 1.00 | 1.00 | 1.00 | 0.60 | 1.00 | 1.00 |
| pydantic_ai | 1.00 | 1.00 | 1.00 | 1.00 | 0.60 | 1.00 | 1.00 |
| crewai | 1.00 | 1.00 | 1.00 | 1.00 | 0.60 | 1.00 | 1.00 |
| autogen | 1.00 | 1.00 | 1.00 | 1.00 | 0.60 | 1.00 | 1.00 |

Recall by severity

| Framework | high | low | medium |
|---|---|---|---|
| rules_baseline | 1.00 | 0.88 | 1.00 |
| pydantic_ai | 1.00 | 0.88 | 1.00 |
| crewai | 1.00 | 0.88 | 1.00 |
| autogen | 1.00 | 0.88 | 1.00 |
