# agentic-data-quality

[![CI](https://github.com/rkesseku/agentic-data-quality/actions/workflows/ci.yml/badge.svg)](https://github.com/rkesseku/agentic-data-quality/actions/workflows/ci.yml)

**Data-quality auditing agents for health encounter tables, built three times (PydanticAI, CrewAI and
AutoGen) on the same deterministic tools and the same Pydantic output schema, then scored head to head
against planted ground truth and a no-LLM rules baseline.** The repo also ships the delivery path that
a team would use for it. A Jenkins pipeline lints, tests, gates and builds it, and an Ansible role
deploys the API container and checks its health.

**Headline.** On a real model (gpt-oss-120b on Groq), a fixed-threshold rules baseline beat all
three agent frameworks at finding structural data problems (F1 0.96 against 0.85 for the best agent,
PydanticAI). Five of 24 agent audits failed outright, four of them on a malformed tool call. On issues that rules
cannot see by design, such as a male patient coded on an obstetric delivery or a note that contradicts
the coded age, every auditor found at most 2 of 9. The practical reading is to run rules first and treat
an agent as a second reader, not a replacement. This is a pilot of 16 tables, so the intervals are wide.

Short brief: [`docs/brief/brief.pdf`](docs/brief/brief.pdf). Technical report:
[`docs/brief/technical_report.pdf`](docs/brief/technical_report.pdf).

## Why this exists

Claims about agent frameworks are usually anecdotes from a single demo. A fair comparison needs three
things held constant. The agents must use the same tools, return the same output contract and face the
same test set with a known answer. This repo holds all three fixed so that the only thing that varies
is the framework (and, in real runs, the model's behaviour inside it).

Data-quality auditing is a good test bed for this. The answer is checkable, since every issue is
planted at a known column with a known type. The work is also genuinely agentic, because the auditor
has to decide which checks to run on which columns and then interpret numbers. And a strong
rules baseline exists, which gives the agents an honest bar to clear.

## What is in the box

| Piece | Code | What it does |
|---|---|---|
| Synthetic data | `src/agentic_dq/datasets.py` | Seeded encounter tables (ids, admit/discharge dates, age, sex, payer, ICD-10 codes, glucose, creatinine, weight, length of stay, charges) in two batches, with planted issues of known type, column and row count |
| Tools | `src/agentic_dq/tools.py` | Eight pandas checks with typed results (schema summary, missingness overall and by batch, range rules, unit-confusion check, duplicate ids, date logic, PSI/KS drift between batches, constant columns) |
| Output contract | `src/agentic_dq/schema.py` | `Issue(column, issue_type, severity, evidence, suggested_fix)` and `AuditReport(issues, summary)` |
| Rules baseline | `src/agentic_dq/rules.py` | Runs every relevant tool and applies fixed thresholds. No model involved |
| PydanticAI agent | `src/agentic_dq/agents/pydantic_ai_agent.py` | One `Agent` with the eight tools and `output_type=AuditReport` |
| CrewAI crew | `src/agentic_dq/agents/crewai_agent.py` | Profiler agent (with tools) and reviewer agent (without), sequential process |
| AutoGen team | `src/agentic_dq/agents/autogen_agent.py` | Analyst (with tools) and critic in a `RoundRobinGroupChat`, ended by `TextMentionTermination("APPROVED")` or a message cap |
| Evaluation | `src/agentic_dq/evaluate.py` | Precision, recall and F1 on `(column, issue_type)`, schema-valid rate, false alarms on clean tables, latency, LLM and tool calls, bootstrap CIs over datasets, the CI gate |
| API | `src/agentic_dq/api.py` | FastAPI. `POST /audit` takes a CSV and a framework and returns the `AuditReport`. `GET /health` |
| CLI | `src/agentic_dq/cli.py` | `adq generate`, `adq audit`, `adq evaluate`, `adq serve` |
| Delivery | `Jenkinsfile`, `jenkins/`, `ansible/`, `Dockerfile`, `.github/workflows/ci.yml` | See [Delivery pipeline](#delivery-pipeline) |

## Architecture

```
                         benchmark_suite(seed)                    ground truth
 datasets.py  ----------------------------------------------->  (column, issue_type)
      |                                                                |
      | DataFrame                                                      |
      v                                                                |
 Toolbox(df)  (tools.py: 8 deterministic checks, JSON results)         |
      |                                                                |
      +--> rules.py           plan_checks + fixed thresholds  ---+     |
      |                                                          |     |
      +--> PydanticAI Agent   tools + output_type=AuditReport ---+     |
      |                                                          |     v
      +--> CrewAI Crew        profiler -> reviewer, sequential --+--> AuditReport --> evaluate.py
      |                                                          |    (schema.py)     P / R / F1, CIs,
      +--> AutoGen team       analyst <-> critic, round robin ---+                    false alarms,
                                                                                      latency, calls
 model behind each agent:  --mode groq     Groq (gpt-oss-120b by default)              |
                           --mode offline  scripted model, same tool loop               v
                                                                        docs/results/{mode}_results.json
                                                                        docs/results/{mode}_summary.md
                                                                        docs/results/{mode}_f1.png

 delivery:  Jenkinsfile: ruff -> pytest -> offline eval gate -> docker build -> ansible-playbook
            ansible/site.yml (role adq_api): Docker present? -> env file (template) -> container -> GET /health
```

## Planted issues

Each dirty table gets four issue types drawn at random from the seven below, each in a different
column, all at the dataset's severity. Severity sets the share of rows touched (2%, 6% or 15%), and for
category drift the share of batch-B rows recoded (4%, 10% or 25%).

| Type | How it is planted | Column scored |
|---|---|---|
| `missingness` | values blanked in batch B only, mimicking a broken feed | the column |
| `out_of_range` | impossible values (negative age, glucose of zero, weight 999 kg) | the column |
| `unit_mismatch` | rows recorded in the wrong unit (glucose in mmol/L, creatinine in umol/L, weight in lb) | the column |
| `duplicate_id` | some rows reuse another row's `encounter_id` | `encounter_id` |
| `date_logic` | admit and discharge dates swapped | `discharge_date` |
| `category_drift` | batch B rows recoded to a new or rare level (`U07.1`, sex `U`, `SelfPay`) | the column |
| `constant_column` | the column is overwritten with one value | the column |

The clean tables carry only natural variation, including about 2% missingness in two lab columns, so a
detector that flags every non-zero missing rate pays for it in false alarms.

## Quick start

```bash
git clone git@github.com:rkesseku/agentic-data-quality.git
cd agentic-data-quality
python -m venv .venv && source .venv/bin/activate     # Python 3.11 or 3.12
pip install -e ".[dev]"                               # or: pip install -r requirements.txt && pip install --no-deps -e .

pytest -q                                             # offline, no key or network needed
adq generate --out data/suite                         # write the 15 CSVs + ground_truth.json
adq audit --csv data/suite/high_00.csv --framework autogen --mode offline
adq evaluate --mode offline --gate ci/eval_baseline.json
adq serve                                             # http://127.0.0.1:8000/docs
curl -F "file=@data/suite/high_00.csv" "http://127.0.0.1:8000/audit?framework=crewai"
```

For real models, copy `.env.example` to `.env` and set `GROQ_API_KEY`. `ADQ_MODEL` picks the Groq model
for all three frameworks. The key is read from the environment only and is never printed or written to
results.

## Results

### What offline mode measures

Offline runs replace the model with a deterministic scripted policy in each framework's own model slot
(PydanticAI `FunctionModel`, a subclass of AutoGen's `ReplayChatCompletionClient`, and a CrewAI
`BaseLLM` subclass that speaks CrewAI's ReAct text protocol). The policy asks for the schema, then for
the same checks the rules baseline runs, then writes the report from the tool results it was handed.
It never touches the DataFrame. Everything it knows arrives through the framework's tool calling,
message passing and output handling.

**So offline mode tests plumbing, not model quality.** By construction an offline agent should match
the rules baseline exactly, and any gap would mean a broken integration. A unit test checks that match on
the committed results. The CI gate itself fails the build when any report is schema-invalid or when
the rules-baseline F1 drops below the stored baseline.

### Offline run and rules baseline (committed, `docs/results/offline_*`)

Suite: 15 tables of 1,200 rows (four per severity plus three clean), 48 planted issues, seed 7.

| Auditor | Precision | Recall | F1 (95% CI) | Schema-valid | False alarms on clean tables | Median latency per table | LLM calls per table | Tool calls per table |
|---|---|---|---|---|---|---|---|---|
| rules baseline | 1.000 | 0.958 | 0.979 (0.945 to 1.000) | 1.00 | 0 of 3 tables | 0.021 s | 0 | 20.3 |
| PydanticAI (offline) | 1.000 | 0.958 | 0.979 (0.945 to 1.000) | 1.00 | 0 of 3 tables | 0.055 s | 3.0 | 20.3 |
| CrewAI (offline) | 1.000 | 0.958 | 0.979 (0.945 to 1.000) | 1.00 | 0 of 3 tables | 0.085 s | 22.3 | 20.3 |
| AutoGen (offline) | 1.000 | 0.958 | 0.979 (0.945 to 1.000) | 1.00 | 0 of 3 tables | 0.077 s | 4.0 | 20.3 |

![Offline F1](docs/results/offline_f1.png)

What these numbers say:

* The rules baseline finds 46 of 48 planted issues with no false positives. Both misses are low-severity
  missingness spikes in `charges_usd`. Blanking 2% of rows in batch B gives an overall rate of 2% and a
  batch gap of 4%, which sit under the fixed 5% thresholds. Missingness recall is 3 of 5, and recall on
  low-severity tables is 0.88. Every other issue type is found every time.
* The three agent integrations reproduce the baseline exactly, table by table. Every run returned a
  schema-valid `AuditReport` and made the same 20.3 tool calls on average.
* The LLM call counts show how each framework drives the loop. PydanticAI and AutoGen accept parallel
  tool calls, so the scripted model asks for every check in one turn (three model calls for PydanticAI,
  four for AutoGen including the critic). CrewAI's ReAct loop runs one tool per model call, which costs
  about 22 calls per table. With a real model that difference turns directly into latency and tokens.
* Latency here is framework overhead around instant model replies. It is not a forecast of real-model
  latency, and it moves a little from run to run.

### Real-model comparison (gpt-oss-120b, committed, `docs/results/comparison.*`)

Each framework audited the same 8 tables with `openai/gpt-oss-120b` on Groq: one table per severity plus
one clean table in each of two tiers. The **structural tier** plants issues that a range, rate or
distribution check exposes. The **semantic tier** keeps every value valid on its own and plants problems
that only show up when fields are read together (`src/agentic_dq/semantic.py`): a note that contradicts
the coded age or discharge disposition, a treatment that makes no sense for the diagnosis, sex coded
against an obstetric or prostate diagnosis, and hemoglobin sent in mmol/L but still inside the g/dL
range. Every model response is cached, so `adq compare --models openai/gpt-oss-120b --replay-only`
rebuilds the tables below without a key or any API calls.

Structural tier (4 tables, 12 planted issues):

| Auditor | Precision | Recall | F1 (95% CI) | Failed runs | False alarms on the clean table | LLM calls per table | Cost per table (USD) |
|---|---|---|---|---|---|---|---|
| rules baseline | 1.000 | 0.917 | 0.957 (0.857 to 1.000) | 0 of 4 | 0 | 0 | 0 |
| PydanticAI | 0.786 | 0.917 | 0.846 (0.727 to 1.000) | 1 of 4 | 0 | 9.2 | 0.0043 |
| AutoGen | 0.636 | 0.583 | 0.609 (0.000 to 0.889) | 1 of 4 | 0 | 9.0 | 0.0041 |
| CrewAI | 0.381 | 0.667 | 0.485 (0.000 to 0.727) | 1 of 4 | 7 | 12.8 | 0.0061 |

Semantic tier (4 tables, 9 planted issues):

| Auditor | Precision | Recall | F1 (95% CI) | Failed runs | False alarms on the clean table | LLM calls per table | Cost per table (USD) |
|---|---|---|---|---|---|---|---|
| rules baseline | 0.000 | 0.000 | 0.000 | 0 of 4 | 1 | 0 | 0 |
| PydanticAI | 0.111 | 0.111 | 0.111 (0.000 to 0.222) | 2 of 4 | 0 | 10.2 | 0.0056 |
| AutoGen | 0.111 | 0.222 | 0.148 (0.000 to 0.222) | 0 of 4 | 3 | 14.2 | 0.0085 |
| CrewAI | 0.000 | 0.000 | 0.000 | 0 of 4 | 4 | 12.0 | 0.0074 |

What these numbers say:

* **Rules win on structural issues.** The baseline found 11 of 12 planted issues with no false alarms.
  PydanticAI matched its recall but added three false alarms, all missingness flags on columns with
  ordinary background gaps. It never flagged category drift, which the rules caught.
* **Tool-calling reliability decides the ranking as much as reasoning does.** Five of the 24 agent runs
  failed outright. In four the model called a tool that does not exist (`json`, or a name with a leaked
  channel token) and Groq rejected the request. In one the provider returned an empty reply. A failed run scores as missing every planted issue.
* **The reviewer roles did not filter noise.** CrewAI's reviewer and AutoGen's critic are meant to drop
  weak findings, yet CrewAI raised 7 false alarms on a clean structural table and both raised 3 to 4 on
  the clean semantic table.
* **Semantic issues stayed out of reach.** Only treatment and diagnosis mismatches were caught, by
  PydanticAI on one table and AutoGen on two. No auditor caught a contradicting note, a sex and diagnosis
  mismatch or the hemoglobin unit change, even with `sample_rows`, `crosstab` and `group_summary` tools
  available.
* **Cost is small, latency is not.** Each agent audit costs under one cent at Groq list prices but takes
  9 to 17 seconds of model time against milliseconds for the rules.
* **Output shape matters.** The model often returned the report summary as an object of counts instead
  of a sentence. `AuditReport` flattens a structured summary to text, because the summary is never scored
  and rejecting the whole report over it would hide correct issue lists.

To run the comparison on other models or more tables:

```bash
export GROQ_API_KEY=...            # or put it in .env
adq compare --models openai/gpt-oss-120b --replicates 3   # resumable from docs/results/cache
```

## Delivery pipeline

### Jenkins

`Jenkinsfile` is a declarative pipeline with six stages.

1. Set up a virtualenv and install the package.
2. Lint with ruff.
3. Run pytest offline, publishing JUnit results.
4. Run the offline evaluation gate. It fails the build if any framework's schema-valid rate is below
   1.0 or the rules baseline F1 drops below the value stored in `ci/eval_baseline.json`. The summary,
   JSON and figure are archived.
5. Build the Docker image.
6. Deploy with `ansible-playbook` (skippable with the `DEPLOY` parameter).

`jenkins/` starts a controller with this pipeline already loaded. Plugins are installed at image build
time from `plugins.txt`, and Configuration as Code (`casc.yaml`) creates the admin user and a Job DSL
`pipelineJob` that reads the `Jenkinsfile` from the repository mounted at `/repo`.

```bash
cd jenkins
JENKINS_ADMIN_PASSWORD=<choose one> docker compose up -d --build
# http://localhost:8080, log in as admin, run "agentic-data-quality"
```

The controller runs as root so it can use the host's Docker socket for the build and deploy stages.
That is acceptable for a local demo and not for a shared controller.

### Ansible

`ansible/site.yml` applies the `adq_api` role to the `adq_api` group (`inventory/local.yml` targets
localhost, and `inventory/remote.example.yml` shows an SSH host). The role checks for Docker and installs
`docker.io` only when it is missing. It renders `adq.env` from a template (mode, default framework, model
and, only if set in the controller's environment, the Groq key with logging suppressed). It then runs the
container with `community.docker.docker_container`, restarts it through a handler when the env file
changes, and polls `GET /health` until it reports `ok`. `.ansible-lint` sets the `production` profile.

### How these are proven to work

Jenkins and Ansible do not run on the Windows machine this was written on, so GitHub Actions does the
proving.

* The `ansible-deploy` job runs `ansible-lint`, builds the image, runs the playbook against the Ubuntu
  runner with a local connection, runs it a second time and fails unless the recap shows `changed=0`
  (idempotence), then curls `/health` and posts a generated CSV to `/audit` on the deployed container.
* The `jenkins-validate` job builds and boots the `jenkins/` controller from its JCasC file, checks that
  the `agentic-data-quality` job was created, and sends the `Jenkinsfile` to Jenkins' declarative linter
  (`/pipeline-model-converter/validate`). That proves the controller setup and the pipeline syntax. It
  does not execute the pipeline stages inside Jenkins, since the same steps already run in the other CI
  jobs.
* Neither job had run at the time of the first commit, because the repository had not been pushed yet.
  Their first green run is the evidence.

## Design notes

* **One toolbox, three registrations.** `Toolbox` methods take JSON-friendly arguments and return JSON
  strings. PydanticAI receives them through `RunContext.deps`, CrewAI as `BaseTool` subclasses with
  argument schemas, and AutoGen as `FunctionTool`s. Tool descriptions come from one dictionary, so no
  framework gets better documentation than another.
* **Validation happens outside the frameworks where it can.** PydanticAI validates `output_type` itself
  and retries. For CrewAI and AutoGen the final text is parsed and validated here. CrewAI's
  `output_pydantic` is deliberately not used, because it can spend a hidden LLM call repairing bad JSON,
  which would hide schema failures from the evaluation.
* **Reviewer roles are part of the design under test.** The CrewAI reviewer and the AutoGen critic have
  no tools. They can only drop or relabel findings using the evidence quoted to them, which is the
  point of a second agent. With gpt-oss-120b they did not remove false alarms.
* **Unit confusion and range violations are kept apart.** `range_check` reports how many violations a
  known unit factor explains, so glucose in mmol/L counts as `unit_mismatch` and not as
  `out_of_range`. Without that split every unit plant would also score a false positive.
* **Scoring is strict and simple.** An issue matches only on exact `(column, issue_type)`. Severity,
  evidence and suggested fixes are reported but not scored. A failed or invalid run gets no credit and
  its planted issues count as misses.

## Limitations

* **The real-model run is a pilot.** One table per severity and tier and one run per table give F1
  intervals as wide as 0 to 0.89, so the agent frameworks are not separated from each other. Only the
  gap between the rules and the weaker agents is clear. More replicates are a quota question, not a
  code change.
* **One model.** All three frameworks used gpt-oss-120b. Its malformed tool calls may be specific to
  this model and provider.
* **Synthetic issues are cleaner than real ones.** Real extracts mix several problems in one column and
  have messy types. The planted issues are deliberately unambiguous so that ground truth is exact.
* **The rules baseline knows the domain.** Its thresholds and range rules were written for this
  schema, so it is a strong bar on this data and would need retuning elsewhere. The agents use the same
  range rules through the tools.
* **CI evidence for Jenkins is a syntax and boot check**, not a full in-Jenkins pipeline execution.

## License

MIT
