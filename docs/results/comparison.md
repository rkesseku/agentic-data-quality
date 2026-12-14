# Rules versus agents, by tier

Suite per tier: 1 table(s) per severity plus 1 clean, 1200 rows each, seed 7, 1 run(s) per table and agent.

## Structural tier (4 tables, 12 planted issues)

| Auditor | Model | Precision | Recall | F1 (95% CI) | Schema failures | Clean-table false alarms | LLM calls | Tokens in / out | Model s | Cost per table (USD) |
|---|---|---|---|---|---|---|---|---|---|---|
| rules_baseline | none | 1.000 | 0.917 | 0.957 (0.857 to 1.000) | 0.00 | 0.0 | 0.0 | 0 / 0 | n/a | 0 |
| pydantic_ai | openai/gpt-oss-120b | 0.786 | 0.917 | 0.846 (0.727 to 1.000) | 0.25 | 0.0 | 9.2 | 23508 / 1368 | 8.7 | 0.0043 |
| crewai | openai/gpt-oss-120b | 0.381 | 0.667 | 0.485 (0.000 to 0.727) | 0.25 | 7.0 | 12.8 | 29723 / 2794 | 14.1 | 0.0061 |
| autogen | openai/gpt-oss-120b | 0.636 | 0.583 | 0.609 (0.000 to 0.889) | 0.25 | 0.0 | 9.0 | 19574 / 1944 | 10.1 | 0.0041 |

Recall by issue type

| Auditor | Model | category_drift | constant_column | date_logic | duplicate_id | missingness | out_of_range |
|---|---|---|---|---|---|---|---|
| rules_baseline | none | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 | 1.00 |
| pydantic_ai | openai/gpt-oss-120b | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| crewai | openai/gpt-oss-120b | 1.00 | 1.00 | 0.50 | 0.67 | 0.50 | 0.50 |
| autogen | openai/gpt-oss-120b | 0.00 | 1.00 | 0.50 | 0.67 | 0.50 | 0.50 |

## Semantic tier (4 tables, 9 planted issues)

| Auditor | Model | Precision | Recall | F1 (95% CI) | Schema failures | Clean-table false alarms | LLM calls | Tokens in / out | Model s | Cost per table (USD) |
|---|---|---|---|---|---|---|---|---|---|---|
| rules_baseline | none | 0.000 | 0.000 | 0.000 (0.000 to 0.000) | 0.00 | 1.0 | 0.0 | 0 / 0 | n/a | 0 |
| pydantic_ai | openai/gpt-oss-120b | 0.111 | 0.111 | 0.111 (0.000 to 0.222) | 0.50 | 0.0 | 10.2 | 30647 / 1697 | 9.7 | 0.0056 |
| crewai | openai/gpt-oss-120b | 0.000 | 0.000 | 0.000 (0.000 to 0.000) | 0.00 | 4.0 | 12.0 | 34357 / 3816 | 14.4 | 0.0074 |
| autogen | openai/gpt-oss-120b | 0.111 | 0.222 | 0.148 (0.000 to 0.222) | 0.00 | 3.0 | 14.2 | 41144 / 3931 | 16.5 | 0.0085 |

Recall by issue type

| Auditor | Model | implausible_pairing | mislabeled_category | note_contradiction | unit_mismatch |
|---|---|---|---|---|---|
| rules_baseline | none | 0.00 | 0.00 | 0.00 | 0.00 |
| pydantic_ai | openai/gpt-oss-120b | 0.50 | 0.00 | 0.00 | 0.00 |
| crewai | openai/gpt-oss-120b | 0.00 | 0.00 | 0.00 | 0.00 |
| autogen | openai/gpt-oss-120b | 1.00 | 0.00 | 0.00 | 0.00 |
